import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from emu import paired_school as school
from scripts import gen2
from scripts.studio_progress import progress


def test_matched_forks_resume_own_checkpoint(tmp_path):
    assert school.TOTAL == 407896064
    for seed in school.SEEDS:
        assert "--resume" not in school.args_for(tmp_path, f"base-{seed}")
        a,b=[school.args_for(tmp_path,f"{arm}-{seed}") for arm in ("solo","demo")]
        assert a[-1]==b[-1]==str(tmp_path/f"runs/base-{seed}/checkpoints/final.pkl")
        assert [i for i,(x,y) in enumerate(zip(a,b)) if x!=y]==[a.index("--run-dir")+1]
    p=tmp_path/"runs/demo-735/checkpoints"
    p.mkdir(parents=True)
    (p/"recovery.pkl").touch()
    assert school.args_for(tmp_path,"demo-735")[-1]=="auto"
    cfg=SimpleNamespace(run_dir=str(p.parent),seed=735)
    with pytest.raises(ValueError,match="Wrong paired"):
        school.options(cfg,school.BASE,dict(run_name="base-736"))


def test_paired_progress_counts_foundation_once(tmp_path):
    manifest=json.loads(Path("launch.json").read_text())
    for n in ("champion","base-735"):
        (tmp_path/n).mkdir()
        (tmp_path/n/"pulse.json").touch()
    students=[dict(name=n,final_checkpoint=n=="base-735") for n in school.RUNS]
    q=progress(dict(manifest=manifest,root=str(tmp_path)),students,
               f"STUDIO TRAIN solo-735 {school.BASE+school.BATCH}",True)
    assert q["student"]=="solo-735"
    assert q["training_done"]==school.BASE+school.BATCH and q["training_total"]==school.TOTAL


def test_archive_rejects_demo_without_learning(tmp_path):
    import hashlib
    import zipfile
    path=tmp_path/"results.zip"
    with zipfile.ZipFile(path,"w") as z:
        z.writestr("decision.json",json.dumps(dict(replay_pairs={"735":{},"736":{}})))
        for name,step in school.RUNS.items():
            z.writestr(f"runs/{name}/metrics.csv",f"step,lab_replay_loss\n{step},0\n")
            z.writestr(name+".json",json.dumps({"actor":hashlib.sha256(b"x").hexdigest()}))
            z.writestr(name+".emupolicy","x")
            for item in ("pulse.zip","challenge.csv","worlds.csv"):
                z.writestr(name+"/"+item,"x")
    with zipfile.ZipFile(path) as z,pytest.raises(ValueError,match="Missing replay"):
        gen2.verify_cohort(z)
