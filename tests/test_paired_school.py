import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from emu import paired_school as school
from scripts import gen2
from scripts.studio_progress import progress


def test_matched_forks_resume_own_checkpoint(tmp_path):
    assert school.TOTAL == 83886080
    for seed in school.SEEDS:

        a,b=[school.args_for(tmp_path,f"{arm}-{seed}") for arm in ("steady","pace")]
        assert a[-1]==b[-1]==str(school.parent_path(tmp_path,seed))
        assert school.SOURCE in a and school.CHECKPOINTS[seed] in b
        assert [i for i,(x,y) in enumerate(zip(a,b)) if x!=y]==[a.index("--run-dir")+1]
    p=tmp_path/"runs/pace-735/checkpoints"
    p.mkdir(parents=True)
    (p/"recovery.pkl").touch()
    assert school.args_for(tmp_path,"pace-735")[-1]=="auto"
    cfg=SimpleNamespace(run_dir=str(p.parent),seed=735)
    with pytest.raises(ValueError,match="Wrong paired"):
        school.options(cfg,school.BASE,dict(run_name="demo-736"))


def test_paired_progress_counts_foundation_once(tmp_path):
    manifest=json.loads(Path("launch.json").read_text())
    for n in ("champion",*school.ACTORS,"steady-735"):
        (tmp_path/n).mkdir()
        (tmp_path/n/"pulse.json").touch()
    students=[dict(name=n,final_checkpoint=n=="steady-735") for n in school.RUNS]
    q=progress(dict(manifest=manifest,root=str(tmp_path)),students,
               f"STUDIO TRAIN pace-735 {school.BASE+school.BATCH}",True)
    assert q["student"]=="pace-735"
    assert q["training_done"]==school.FINAL-school.BASE+school.BATCH and q["training_total"]==school.TOTAL


def test_archive_rejects_demo_without_learning(tmp_path):
    import hashlib
    import zipfile
    path=tmp_path/"results.zip"
    with zipfile.ZipFile(path,"w") as z:
        z.writestr("decision.json",json.dumps(dict(speed_pairs={"735":{},"736":{}})))
        for name,step in school.RUNS.items():
            z.writestr(f"runs/{name}/metrics.csv",f"step,lab_replay_loss\n{step},0\n")
            z.writestr(name+".json",json.dumps({"actor":hashlib.sha256(b"x").hexdigest()}))
            z.writestr(name+".emupolicy","x")
            for item in ("pulse.zip","challenge.csv","worlds.csv"):
                z.writestr(name+"/"+item,"x")
    with zipfile.ZipFile(path) as z,pytest.raises(ValueError,match="Missing replay"):
        gen2.verify_cohort(z)


def test_practice_commands_reach_only_practice_worlds(tmp_path):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from emu.live_skill_uphill import assigned_speed
    ids=jnp.arange(4096)%12
    keys=jax.random.split(jax.random.PRNGKey(735),len(ids))
    for arm,grid in school.SPEEDS.items():
        speed=assigned_speed(jax,jnp,keys,ids,"scaffold-transfer",grid)
        np.testing.assert_allclose(speed[ids<6],.16)
        np.testing.assert_allclose(np.unique(speed[ids>=6]),grid)
        school.record_practice(tmp_path,school.BASE+school.BATCH,
                               dict(target_cmd_vx=speed,skill_uphill_id=ids))
        counts=list(map(int,(tmp_path/"practice.csv").read_text().splitlines()[-1].split(",")[1:]))
        assert sum(counts)==int((ids>=6).sum())
        assert (min(counts[-2:])>0)==(arm=="pace")


def test_missing_parent_fails_before_exams(tmp_path, monkeypatch):
    monkeypatch.setattr(gen2,"call",lambda *a:pytest.fail("started job"))
    with pytest.raises(FileNotFoundError,match="demo-735/checkpoints/final.pkl"):
        gen2.paired_batch(tmp_path,"version",False)
