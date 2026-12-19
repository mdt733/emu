import csv
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from emu.gen2 import lesson, panel, shadow_positions
from scripts import gen2
from scripts.studio import manifest
from scripts.studio_progress import progress


def test_full_paired_design():
    cells = panel()
    assert len(set(cells)) == len(cells) == 64
    for height in (32, 40, 100):
        for distance in (220, 470):
            for speed in (.25, .45):
                assert {(c.physical_mm, c.visual_mm) for c in cells if
                        c.approach_mm == distance and c.speed == speed and not c.grade
                        and c.lift_mm == 12 and {c.physical_mm, c.visual_mm} <= {0, height}
                        } == {(0, 0), (0, height), (height, 0), (height, height)}


def test_school_distribution():
    draws = np.random.default_rng(735).random((10000, 5))
    yes = np.ones(len(draws), bool)
    active, h, d, speed, lift = lesson(np, draws, yes, ~yes)
    assert active.all()
    assert set(np.rint(h*1000)) >= {8, 28, 32, 40, 64, 80}
    assert d.min() >= .18 and d.max() <= .49
    assert set(np.rint(lift*1000)) == {12, 36, 60}
    assert np.abs(np.corrcoef(h, speed)[0, 1]) < .04
    assert not lesson(np, draws, ~yes, ~yes)[0].any()
    selected, h, d, speed, _ = lesson(np, draws, ~yes, yes)
    assert .18 < selected.mean() < .22
    assert not speed[selected].any() and h.max() <= .08 and d[selected].max() <= .26


def test_shadow_is_separate_and_follows_slot_recycling():
    xp = pytest.importorskip("jax.numpy")
    pos = xp.zeros((2, 5, 3)).at[:, :, 0].set(xp.array([.5, 1.5, 2.5, -.5, 1.5]))
    virtual = shadow_positions(xp, pos, [0, 1, 2, 3], xp.array([.1, -.1]))
    np.testing.assert_allclose(virtual[:, :, 2], [[0,.1,.1,0,0], [0,-.1,-.1,0,0]])
    assert not pos[:, :, 2].any()


def test_real_cli_and_studio(tmp_path):
    m = manifest(Path("launch.json").read_text())
    assert m["module"] == "scripts.gen2" and m["profile"] == "h40-spring-only"
    from emu import paired_school
    assert m["target_step"] == paired_school.FINAL and gen2.STEPS == 916*4096*32
    assert m["students"]==list(paired_school.RUNS) and "--paired" in m["args"]
    out = subprocess.check_output([sys.executable, "-m", "scripts.gen2", "--plan",
                                   "--root", str(tmp_path)], text=True)
    assert '"gen2": true' in out and '"physical_profile": "h40-spring-only"' in out
    assert not list(tmp_path.iterdir())
    assert "--resume" not in gen2.train_args(tmp_path)
    ckpt = tmp_path / "runs/gen2-s735/checkpoints"
    ckpt.mkdir(parents=True)
    (ckpt / "recovery.pkl").touch()
    assert gen2.train_args(tmp_path)[-2:] == ["--resume", "auto"]
    focus = dict(manifest=m, root=str(tmp_path))
    students = [dict(name=m["students"][0])]
    (tmp_path/m["result"]).touch()
    assert progress(focus, students, "", True)["phase"] == "Champion exams"
    (tmp_path/"champion").mkdir()
    (tmp_path/"champion/pulse.json").touch()
    assert progress(focus, students, "", True)["phase"] == "Student exams"
    for name in paired_school.ACTORS:
        (tmp_path/name).mkdir()
        (tmp_path/name/"pulse.json").touch()
    assert progress(focus, students, "", True)["phase"] == "Student training"


def test_evidence_and_resume(tmp_path, monkeypatch):
    calls = []
    def fake_call(root, name, module, *args):
        calls.append(name)
        folder = root/name.split("-")[0]
        if "pulse" in name:
            with zipfile.ZipFile(folder/"pulse.zip","w") as z:
                z.writestr("summary.json", json.dumps({"headlines":[
                    dict(specialty=k,attempted=n,passed=n) for k,n in
                    dict(command=384, control=256, transition=256, slope=384, step=512, resilience=256).items()]}))
                z.writestr("worlds.csv", "kind,physical_mission_pass,best_forward_progress_m,positive_servo_shaft_work_j,specialty,walkaway_supported\n"
                           + "forward_heading,True,1,2,command,0\n"*64
                           + "grade,False,1,2,slope,1\n"*384
                           + "lip,True,1,2,step,0\n"*512)
        elif "challenge" in name:
            for seed in gen2.exam.SEEDS:
                (folder/f"review-{seed}.npz").touch()
            gen2.write_rows(folder/"challenge.csv", [
                dict(**c._asdict(), seed=seed, rep=rep, fell_short=0,
                     physical_pass=1, work_j=2., lateral_peak_m=.1, speed_mae_mps=.08, approach_tail_vx=.23, supported_both=1, safe_cross=0, dynamic_pass=1, survived=1, before_edge=0)
                for seed in gen2.exam.SEEDS for rep in range(2) for c in gen2.exam.trials()])
        else:
            (folder/"first100.npz").touch()
            gen2.write_rows(folder/"worlds.csv", [
                dict(**c._asdict(), seed=seed, rep=rep, early_failure=0, fell_short=0, saturation=.1, lead_foot_top=0,
                     both_feet_top_five=0, safe_cross=0, survived=1, lab_near_traversal=0)
                for seed in gen2.SEEDS for rep in range(2) for c in panel()])
    monkeypatch.setattr(gen2,"call",fake_call)
    for _ in range(2):
        gen2.run_exam(tmp_path,"champion",gen2.BASE)
    assert len(calls)==3
    gen2.run_exam(tmp_path,"student",gen2.BASE)
    gen2.report(tmp_path, ["champion","student"])
    assert "Matched comparison" in (tmp_path/"report.md").read_text()
    decision = json.loads((tmp_path/"decision.json").read_text())
    assert decision["target80"] and decision["decision"]=="Improvement unproven"
    with (tmp_path/"summary.csv").open() as f:
        assert len(list(csv.DictReader(f)))==128
    import shutil
    from emu import paired_school
    labels=["champion",*paired_school.ACTORS,*paired_school.RUNS]
    for name in labels[1:]:
        shutil.copytree(tmp_path/"student",tmp_path/name)
    from emu import trails
    (tmp_path/"paired-school.json").write_text("{}")
    for name in labels:
        gen2.write_rows(tmp_path/name/"trails.csv",[
            dict(r,survived=1,final_x=4.,final_offset=.3,tail_speed=.25,support=.7,
                 bad=0,turned=0,finish=1,grade_x=1,grade_y=2) for r in trails.trials()])
    gen2.report(tmp_path,labels[:-1])
    assert "advance_trails" not in json.loads((tmp_path/"decision.json").read_text())
    assert "stair_checks_passed" not in json.loads((tmp_path/"decision.json").read_text())
    gen2.report(tmp_path,labels)
    cohort=json.loads((tmp_path/"decision.json").read_text())
    assert cohort["demo-735"]["audit"]["slope"]["walking_only"]==384
    assert cohort["demo-736"]["audit"]["step"]["strict_only"]==512
    assert not cohort["advance_trails"] and len(cohort["trail_pairs"])==2
    assert not cohort["stair_checks_passed"]
    assert cohort["transfer_pairs"]["735"]["tall_delta"]==0
    (tmp_path/"checkpoints").mkdir()
    (tmp_path/"checkpoints/final.pkl").touch()
    gen2.pack(tmp_path)
    with zipfile.ZipFile(tmp_path/"results-emu-gen2.zip") as z:
        assert "champion/worlds.csv" in z.namelist()
        assert not any(n.endswith(".pkl") for n in z.namelist())
    (tmp_path/"champion/worlds.csv").write_text("bad data")
    with pytest.raises(ValueError,match="Changed"):
        gen2.run_exam(tmp_path,"champion",gen2.BASE)


def test_walk_away_requires_balance_forward_motion_and_both_feet():
    n = 120
    tr = {k:np.ones((n,1)) for k in ("live_before","gravity_z","support_proxy")}
    tr.update(heading_rad=np.zeros((n,1)),bad_contact=np.zeros((n,1)),
              target_contact=np.zeros((n,1,2)),root_xyz=np.zeros((n,1,3)))
    tr["root_xyz"][:,0,0] = np.linspace(.9,2.2,n)
    tr["root_xyz"][:,0,1] = .5
    tr["target_contact"][[20,22],0,0] = 1
    tr["target_contact"][[30,32],0,1] = 1
    assert gen2.exam.score(tr,0,True)["dynamic_pass"]
    tr["root_xyz"][:,0,1] = .98
    drift=gen2.exam.score(tr,0,True)
    assert drift["physical_pass"] and not drift["dynamic_pass"]
    assert not gen2.exam.score(tr,0,False)["physical_pass"]
    tr["root_xyz"][:,0,1] = .5
    assert not gen2.exam.score(tr,0,False)["dynamic_pass"]
    for key,value in (("target_contact",0),("heading_rad",np.pi),("support_proxy",0)):
        assert not gen2.exam.score({**tr,key:np.full_like(tr[key],value)},0,True)["dynamic_pass"]
    tr["root_xyz"][55:,0,0] = 1.5
    assert not gen2.exam.score(tr,0,True)["dynamic_pass"]


def test_crossing_retreat_and_contact_cannot_farm_points():
    from emu.gen2 import crossing
    z = np.zeros(1)
    def move(a,b,count=0,streak=0):
        return crossing(np,x0=z+a,x1=z+b,old_feet=np.full((1,2),a),feet=np.full((1,2),b),
                        edge=z+1,y_error=z,heading=z,up=z+1,bad=z,contacts=np.ones((1,2),bool),
                        counts=np.full((1,2),count),streak=z+streak,speed=z+.3,failed=z>0)
    assert move(.98,.99)[0]+move(.99,.98)[0]<0
    assert move(1.1,1.1,2)[0]>9 and move(1.1,1.1,3)[0]<0
    assert not move(1.35,1.36,3,8)[3]
    assert move(1.35,1.36,3,9)[3]


def test_sequence_sampling_uses_contact_boundaries():
    from emu.gen2 import lesson_sample
    windows=np.loadtxt("research/gen2/contacts.csv",delimiter=",",skiprows=1,
                       usecols=(6,7,8,9),dtype=np.int32)
    assert windows.shape==(64,4) and windows[-1,-1]==7944
    np.testing.assert_array_equal(windows[1:,0],windows[:-1,-1])
    ids=np.arange(4096*32)
    start,lead,both,end=windows[ids%64].T
    for age,minimum in ((28,both),(41,lead),(62,start)):
        idx,weights=lesson_sample(np,ids,windows,age)
        assert np.all((minimum<=idx)&(idx<end)) and weights.min()>0
    assert len(np.unique(idx))==7944
    for age in (0,20,100,120):
        assert not lesson_sample(np,ids,windows,age)[1].any()


def test_assistance_has_physical_limits_and_release():
    from emu.gen2 import support_force
    def force(age,frame=50,x=.96):
        ones=np.ones(2)
        return support_force(np,np.array([True,False]),age,ones*frame,ones*x,
                             ones*0,ones*.3,5.)
    np.testing.assert_allclose(force(40),[[1.,0.,2.5],[0.,0.,0.]])
    np.testing.assert_allclose(force(62.5),force(40)/2)
    assert not any(f.any() for f in (force(80),force(40,200),force(40,x=1.19),force(40,x=.6)))


def test_lesson_report_checks_retirement(tmp_path):
    path=tmp_path/"lessons.csv"
    rows=[dict(step=step,imitation_loss=0,force_frames=0,coached_attempts=0,coached_finishes=0,
               solo_attempts=1,solo_finishes=1) for step in range(4096*32,gen2.STEPS+1,4096*32)]
    gen2.write_rows(path,rows)
    assert "100–120M" in "".join(gen2.lesson_report(path))
    rows[-1]["force_frames"]=1
    gen2.write_rows(path,rows)
    with pytest.raises(ValueError,match="persisted"):
        gen2.lesson_report(path)


def test_piped_launcher_protects_script_and_propagates_failure(tmp_path):
    import os
    def executable(path, body):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text("#!/bin/bash\n"+body+"\n")
        path.chmod(0o755)
    executable(tmp_path/"git",'''case "$*" in
        *get-url*) echo https://github.com/mdt733/emu ;;
        *rev-parse*) echo 123456789012 ;;
    esac''')
    executable(tmp_path/"cmd.exe",'cat > "$HOME/consumed"; echo C:/User')
    executable(tmp_path/"wslpath","echo /mnt/c/User")
    executable(tmp_path/"emu/.venv/bin/python",'echo "python $*"; exit 23')
    (tmp_path/".local/share/emu-gen2/checkouts/123456789012").mkdir(parents=True)
    env=dict(os.environ,HOME=str(tmp_path),EMU_REPO=str(tmp_path/"emu"),
             PATH=f"{tmp_path}:{os.environ['PATH']}")
    proc=subprocess.run(["bash","-s"],input=Path("scripts/run_gen2.sh").read_text(),
                        text=True,env=env,capture_output=True)
    assert proc.returncode==23 and "python -u -m scripts.gen2" in proc.stdout
    assert not (tmp_path/"consumed").read_bytes()


def test_verify_requires_current_revision_and_completed_training(tmp_path):
    def archive(step):
        with zipfile.ZipFile(tmp_path/"results-emu-gen2.zip","w") as z:
            z.writestr("experiment.json",json.dumps(dict(source="current")))
            z.writestr("status.json",json.dumps(dict(complete=True,baseline_only=False)))
            z.writestr("runs/gen2-s735/metrics.csv",f"step\n{step}\n")
            for file in ("runs/gen2-s735/lessons.csv","gen2.emupolicy","student/challenge.csv",
                         "student/pulse.zip","report.md"):
                z.writestr(file,"data")
    archive(22282240)
    with pytest.raises(RuntimeError,match="metrics"):
        gen2.verify_archive(tmp_path,"current",False)
    archive(gen2.STEPS)
    with pytest.raises(RuntimeError,match="match"):
        gen2.verify_archive(tmp_path,"wrong",False)
    gen2.verify_archive(tmp_path,"current",False)
