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
    assert s.STAGES==(40108032,120061952,200015872,240123904)
    assert len(s.STUDENTS)==6 and s.TARGET*len(s.STUDENTS)==1440743424
    assert set(s.SEEDS)=={9701,9702}

def test_contact_memory():
    c=np.zeros((350,2),bool);c[5:9,0]=True;c[100:105,0]=True;c[120:125,1]=True
    assert contact_frames(c)==(104,124)
    np.testing.assert_array_equal(targeted_indices(c),np.arange(54,155))

def test_cold_memory_and_resume_guard(tmp_path):
    name="C-s9701";run=tmp_path/"runs"/name;run.mkdir(parents=True)
    spec=dict(schema=s.SCHEMA,source_commit="a"*40,model_sha256=s.MODEL,stages=list(s.STAGES),students=list(s.STUDENTS),recipe=list(s.RECIPE),arms=s.ARMS)
    (tmp_path/"study.json").write_text(json.dumps(spec))
    cfg=SimpleNamespace(run_dir=str(run),seed=9701,steps=s.STAGES[0],resume="")
    folder=s.library_folder(tmp_path,name,cfg.steps);folder.mkdir(parents=True)
    np.savez_compressed(folder/"demo.npz",obs=np.empty((0,360),np.float32),action=np.empty((0,6),np.float32))
    seal=dict(schema=s.SCHEMA,source_commit="a"*40,student=name,start=0,target=cfg.steps,kind=s.ARMS["C"],external=False,sha256=s.sha(folder/"demo.npz"),rows=0)
    (folder/"library.json").write_text(json.dumps(seal))
    settings,replay=s.options(cfg,0,{})
    assert settings["replay_rows"]=={"demo":0} and replay is None
    cfg.resume=str(tmp_path/"foreign"/"checkpoints"/"final.pkl")
    with pytest.raises(RuntimeError,match="external learner"):s.options(cfg,1,dict(movement_lab=settings))
    cfg.resume=""
    seal["external"]=True;(folder/"library.json").write_text(json.dumps(seal))
    with pytest.raises(RuntimeError,match="historical knowledge"):s.options(cfg,0,{})

def test_qualification_requires_each_exam_80():
    cells={("pulse",family+"/a","mission"):(100,100) for family in ("resilience","slope","control","step","command","transition")}
    cells.update({("signed_stairs",f"step_up/{float(h)}mm","traversed_5frame"):(10,10) for h in (48,60,80)})
    d={seed:dict(cells) for seed in s.EXAM_SEEDS}
    assert s.qualification(d)["pass_all"]
    d[s.EXAM_SEEDS[0]][("signed_stairs","step_up/80.0mm","traversed_5frame")]=(0,10)
    assert not s.qualification(d)["pass_all"]

def test_intermediate_checkpoint_is_not_graduation(tmp_path):
    name=s.STUDENTS[0]
    p=s.stage_folder(tmp_path,name,s.STAGES[0]);p.mkdir(parents=True);(p/"training.json").write_text("{}")
    rows=[dict(name=n,last={},final_checkpoint=(n==name),endpoint=False) for n in s.STUDENTS]
    status=school_progress(dict(root=str(tmp_path)),rows,"",True)
    assert status["student_steps"][name]==s.STAGES[0]
    assert status["training_done"]==s.STAGES[0] and status["sealed"]==0
