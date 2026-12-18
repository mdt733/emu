import json
from types import SimpleNamespace
import numpy as np
from emu.cold_learning import *
from emu.skill_retention import protection_loss
from scripts.studio import manifest
from scripts.cold_learning_progress import school_progress

def test_cold_manifest_and_registration():
    from pathlib import Path
    m=manifest((Path(__file__).resolve().parent/"fixtures"/"cold-learning.json").read_text())
    assert m["parent_step"]==0 and m["args"]==["--root","{study_root}"]
    assert m["target_step"]==TARGET and len(m["students"])==3
    assert registration("a"*40)["external_assets"] is False
    assert TOTAL_STEPS==560201728
    assert REVIEW_STEPS==200015872
    assert discovery_heights({"uphill":{"up28":6}})==(28,32,40,48)
    assert len(set(DEV_SEEDS))==1 and not set(DEV_SEEDS)&set(EXAM_SEEDS)

def test_masked_protection():
    p=np.ones((6,32,6),np.float32)*.2
    a=np.zeros_like(p);mask=np.asarray([1,0,0,0,0,0],np.float32)
    v,m,e=protection_loss(np,p,a,.3,2.,mask)
    np.testing.assert_allclose(m,[.04,0,0,0,0,0],atol=1e-6)
    np.testing.assert_allclose(v,.072,atol=1e-6)
    assert protection_loss(np,p,a,.3,2.,np.zeros(6,np.float32))[0]==0

def test_progress_and_no_parent(tmp_path):
    focus={"root":str(tmp_path)}
    (tmp_path/"acceptance").mkdir();(tmp_path/"acceptance"/"retention.json").touch()
    (tmp_path/"campaign-status.json").write_text(json.dumps({"current":STUDENTS[0]+"-at-"+str(STAGES[0]),"stages":{}}))
    students=[dict(name=n,last={"step":BATCH if n==STUDENTS[0] else 0}) for n in STUDENTS]
    p=school_progress(focus,students,"",True)
    assert p["training_done"]==BATCH and p["training_total"]==REVIEW_STEPS
