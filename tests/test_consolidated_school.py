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
    assert s.STAGES==(20054016,120061952,160038912)
    assert s.STUDENTS==("school-s9701",) and s.TARGET==160038912
    assert s.SEED==9701

def test_contact_memory():
    c=np.zeros((350,2),bool);c[5:9,0]=True;c[100:105,0]=True;c[120:125,1]=True
    assert contact_frames(c)==(104,124)
    np.testing.assert_array_equal(targeted_indices(c),np.arange(54,155))

def test_cold_memory_and_resume_guard(tmp_path):
    name=s.STUDENT;run=tmp_path/"runs"/name;run.mkdir(parents=True)
    spec=dict(schema=s.SCHEMA,source_commit="a"*40,model_sha256=s.MODEL,stages=list(s.STAGES),students=list(s.STUDENTS),recipe=list(s.RECIPE),education=s.EDUCATION)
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
    spec=dict(schema=s.SCHEMA,source_commit="a"*40,model_sha256=s.MODEL,stages=list(s.STAGES),students=list(s.STUDENTS),recipe=list(s.RECIPE),education=s.EDUCATION)
    (tmp_path/"study.json").write_text(json.dumps(spec))
    prior=s.library_folder(tmp_path,name,s.STAGES[1]);prior.mkdir(parents=True)
    obs=np.zeros((2,360),np.float32);act=np.zeros((2,6),np.float32)
    np.savez_compressed(prior/"demo.npz",obs=obs,action=act)
    monkeypatch.setattr(s,"HISTORICAL_ROWS",2)
    monkeypatch.setattr(s,"HISTORICAL_DEMO",s.sha(prior/"demo.npz"))
    folder=s.library_folder(tmp_path,name,s.TARGET);folder.mkdir(parents=True)
    np.savez_compressed(folder/"demo.npz",obs=obs+1,action=act)
    seal=dict(schema=s.SCHEMA,source_commit="a"*40,student=name,start=s.STAGES[1],target=s.TARGET,kind=s.EDUCATION,external=True,sha256=s.sha(folder/"demo.npz"),rows=2)
    (folder/"library.json").write_text(json.dumps(seal))
    cfg=SimpleNamespace(run_dir=str(run),seed=s.SEED,steps=s.TARGET,resume="")
    with pytest.raises(RuntimeError,match="retain the entire original faculty"):s.options(cfg,0,{})
