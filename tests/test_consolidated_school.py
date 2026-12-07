"""Fast, CPU-only qualification contracts; real physics is local GPU preflight."""
import json
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pytest
from emu import school as s
from emu.movement_memory import contact_frames,targeted_indices
from scripts.school_progress import school_progress

def test_budget_and_new_seeds():
    assert s.STAGES==(20054016,120061952,180092928,260046848)
    assert s.STUDENTS==("school-s9701",) and s.TARGET==260046848
    assert s.SEED==9701

def test_contact_memory():
    c=np.zeros((350,2),bool);c[5:9,0]=True;c[100:105,0]=True;c[120:125,1]=True
    assert contact_frames(c)==(104,124)
    np.testing.assert_array_equal(targeted_indices(c),np.arange(54,155))

def test_cold_memory_and_resume_guard(tmp_path):
    name=s.STUDENT;run=tmp_path/"runs"/name;run.mkdir(parents=True)
    spec=dict(schema=s.SCHEMA,source_commit="a"*40,model_sha256=s.MODEL,stages=list(s.STAGES),students=list(s.STUDENTS),recipe=list(s.RECIPE),education=s.EDUCATION,practice_heights_mm=[list(h) for h in s.PRACTICE_HEIGHTS_MM])
    (tmp_path/"study.json").write_text(json.dumps(spec))
    cfg=SimpleNamespace(run_dir=str(run),seed=9701,steps=s.STAGES[0],resume="")
    folder=s.library_folder(tmp_path,name,cfg.steps);folder.mkdir(parents=True)
    np.savez_compressed(folder/"demo.npz",obs=np.empty((0,360),np.float32),action=np.empty((0,6),np.float32))
    seal=dict(schema=s.SCHEMA,source_commit="a"*40,student=name,start=0,target=cfg.steps,kind=s.EDUCATION,external=False,sha256=s.sha(folder/"demo.npz"),rows=0)
    (folder/"library.json").write_text(json.dumps(seal))
    settings,replay=s.options(cfg,0,{})
    assert settings["replay_rows"]=={"demo":0} and replay is None
    cfg.resume=str(tmp_path/"foreign"/"checkpoints"/"final.pkl")
    with pytest.raises(RuntimeError,match="external learner"):s.options(cfg,1,dict(movement_lab=settings))
    cfg.resume=""
    seal["external"]=True;(folder/"library.json").write_text(json.dumps(seal))
    with pytest.raises(RuntimeError,match="foundation replay"):s.options(cfg,0,{})

def test_qualification_requires_each_exam_80():
    cells={("pulse",family+"/a","mission"):(100,100) for family in ("resilience","slope","control","step","command","transition")}
    cells.update({("signed_stairs",f"step_up/{float(h)}mm","safe_traversal"):(10,10) for h in (48,60,80)})
    d={seed:dict(cells) for seed in s.EXAM_SEEDS}
    assert s.qualification(d)["pass_all"]
    d[s.EXAM_SEEDS[0]][("signed_stairs","step_up/80.0mm","safe_traversal")]=(0,10)
    assert not s.qualification(d)["pass_all"]

def test_intermediate_checkpoint_is_not_graduation(tmp_path):
    name=s.STUDENTS[0]
    p=s.stage_folder(tmp_path,name,s.STAGES[0]);p.mkdir(parents=True);(p/"training.json").write_text("{}")
    rows=[dict(name=n,last={},final_checkpoint=(n==name),endpoint=False) for n in s.STUDENTS]
    status=school_progress(dict(root=str(tmp_path)),rows,"",True)
    assert status["student_steps"][name]==s.STAGES[0]
    assert status["training_done"]==s.STAGES[0] and status["sealed"]==0

def test_refresh_cannot_discard_original_faculty(tmp_path,monkeypatch):
    name=s.STUDENT;run=tmp_path/"runs"/name;run.mkdir(parents=True)
    spec=dict(schema=s.SCHEMA,source_commit="a"*40,model_sha256=s.MODEL,stages=list(s.STAGES),students=list(s.STUDENTS),recipe=list(s.RECIPE),education=s.EDUCATION,practice_heights_mm=[list(h) for h in s.PRACTICE_HEIGHTS_MM])
    (tmp_path/"study.json").write_text(json.dumps(spec))
    prior=s.library_folder(tmp_path,name,s.STAGES[1]);prior.mkdir(parents=True)
    obs=np.zeros((2,360),np.float32);act=np.zeros((2,6),np.float32)
    np.savez_compressed(prior/"demo.npz",obs=obs,action=act)
    monkeypatch.setattr(s,"HISTORICAL_ROWS",2)
    monkeypatch.setattr(s,"HISTORICAL_DEMO",s.sha(prior/"demo.npz"))
    folder=s.library_folder(tmp_path,name,s.TARGET);folder.mkdir(parents=True)
    np.savez_compressed(folder/"demo.npz",obs=obs+1,action=act)
    seal=dict(schema=s.SCHEMA,source_commit="a"*40,student=name,start=s.STAGES[-2],target=s.TARGET,kind=s.EDUCATION,external=True,sha256=s.sha(folder/"demo.npz"),rows=2)
    (folder/"library.json").write_text(json.dumps(seal))
    cfg=SimpleNamespace(run_dir=str(run),seed=s.SEED,steps=s.TARGET,resume="")
    with pytest.raises(RuntimeError,match="retain the entire original faculty"):s.options(cfg,0,{})


def test_progressive_classroom_physical_identity():
    from emu.adaptive_scaffold import AdaptiveScaffold
    assert s.practice_for(s.STAGES[1])==(.028,.030,.032,.034,.038,.048)
    assert s.practice_at(s.STAGES[1])==(.028,.032,.040,.048,.060,.080)
    assert s.practice_at(s.STAGES[2])==(.032,.048,.060,.072,.080,.100)
    teacher=AdaptiveScaffold()
    teacher.table[2]=[1,2,3]
    teacher.history[2]=[[4,4],[2,2]]
    teacher.pending[2]={"7":[20,14]}
    old=list(s.PRACTICE_HEIGHTS_MM[1]);new=list(s.PRACTICE_HEIGHTS_MM[2])
    result=s.move_teacher(teacher,old,new)
    assert result.table[1]==[1,2,3] and result.pending[1]=={"7":[20,14]}
    assert result.history[1]==[[4,4],[2,2]]
    assert result.table[4]==[4,4,0] and not result.pending[4]
    assert result.table[5]==[4,4,0]
    result.table[1][0]=0
    assert teacher.table[2][0]==1

def test_final_classroom_preserves_real_height_assignment():
    from emu.live_skill_uphill import assigned_height,uphill_heights
    ids=np.arange(-1,12,dtype=np.int32)
    heights=assigned_height(np,ids,uphill_heights("scaffold-transfer"),s.practice_for(s.TARGET))
    np.testing.assert_allclose(heights[:7],[0,.020,.028,.029,.030,.031,.032])
    np.testing.assert_allclose(heights[7:],[.032,.048,.060,.072,.080,.100])


def test_replay_metrics_schema_is_stable_across_school_stages(tmp_path):
    from emu.results import make_metrics_row,append_metrics_csv,read_csv_rows
    kwargs=dict(step=1,elapsed=1.,wall_fps=100.,train_fps=100.,reward=0.,
        row={},report={},nan_grad_skips=0,num_envs=4096,jax_backend="gpu",
        perf_row={},rollout_steps=32,base_lr=.0002)
    empty=make_metrics_row(**kwargs,aux={},school_replay_metrics=True)
    learned=make_metrics_row(**{**kwargs,"step":2},aux={"lab_replay_loss":.125},school_replay_metrics=True)
    assert list(empty)==list(learned)
    assert empty["lab_replay_loss"]==0. and learned["lab_replay_loss"]==.125
    path=tmp_path/"metrics.csv"
    append_metrics_csv(path,empty)
    append_metrics_csv(path,learned)
    assert [float(r["lab_replay_loss"]) for r in read_csv_rows(path)]==[0.,.125]
    # Do not silently modify the schema of historical, non-school runs.
    legacy=make_metrics_row(**kwargs,aux={})
    assert "lab_replay_loss" not in legacy
    with pytest.raises(RuntimeError,match="metrics schema changed"):
        append_metrics_csv(path,legacy)
