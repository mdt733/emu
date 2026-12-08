"""Host contracts: true training manifest, speed sampling and geometry."""
import json
from pathlib import Path
import numpy as np
from emu.momentum_school import ARMS, STUDENTS, TARGET, PARENT_STEP, WORLDS, ROLLOUT, UPDATES
from emu.live_skill_uphill import assigned_speed
from emu.scaffold_transfer import variant_geometry
from scripts.studio import manifest
from scripts.momentum_school_progress import campaign_progress,campaign_eta

def test_registered_training_manifest():
    m=manifest(json.dumps(dict(schema="emu.launch.v1",id="momentum-school-d-retry-v1",title="D retry",description="Training",module="scripts.momentum_school",args=["--root","{study_root}","--parent-root","{parent_root}","--only-d"],parent_study="parent",result="results-momentum-school-d-retry-v1.zip",worlds=WORLDS,students=[STUDENTS[-1]],parent_step=PARENT_STEP,target_step=TARGET,profile="h40-spring-only")))
    assert m["module"]=="scripts.momentum_school"
    assert m["students"]==[STUDENTS[-1]] and "--only-d" in m["args"]
    assert m["parent_step"]==PARENT_STEP and m["target_step"]==TARGET
    assert TARGET-PARENT_STEP==WORLDS*ROLLOUT*UPDATES==60030976
    assert ARMS["A"]["speeds"]==[.1,.16,.25]
    assert min(ARMS["B"]["speeds"])==.25
    assert max(ARMS["C"]["speeds"])==.65
    assert ARMS["D"]["speeds"]==ARMS["C"]["speeds"] and ARMS["D"]["fresh"]

def test_practice_speed_is_sampled_and_reference_unchanged():
    import jax
    import jax.numpy as jnp
    keys=jax.random.split(jax.random.PRNGKey(43),1024)
    ids=jnp.tile(jnp.arange(12),86)[:1024]
    speeds=np.asarray(assigned_speed(jax,jnp,keys,ids,"scaffold-transfer",tuple(ARMS["C"]["speeds"])))
    assert np.allclose(speeds[np.asarray(ids)<6],.16)
    assert set(np.round(speeds[np.asarray(ids)>=6].astype(float),2))==set(ARMS["C"]["speeds"])
    d,y,yaw=variant_geometry(np,np.arange(27),tuple(ARMS["C"]["approaches"]))
    assert np.isclose(d[0],.38)
    assert np.allclose(np.unique(d),[.28,.38,.48])
    assert np.allclose(np.unique(y),[-.08,0,.08])

def test_studio_progress_is_real_ppo_steps(tmp_path):
    m=dict(students=[STUDENTS[-1]],result="results-momentum-school-d-retry-v1.zip")
    focus={"root":str(tmp_path),"manifest":m}
    (tmp_path/"acceptance").mkdir();(tmp_path/"acceptance"/"combined.json").touch()
    (tmp_path/"campaign-status.json").write_text(json.dumps({"current":STUDENTS[-1],"stages":{}}))
    students=[dict(name=n,last={},history=[],final_checkpoint=False) for n in m["students"]]
    p=campaign_progress(focus,students,f"STUDIO TRAIN {STUDENTS[-1]} {PARENT_STEP+WORLDS*ROLLOUT}",True)
    assert p["phase"]=="Student training"
    assert p["training_done"]==WORLDS*ROLLOUT
    assert p["training_total"]==60030976
    assert campaign_eta(focus,students,p,100)["remaining_seconds"]>0

def test_refine_variable_cell_count():
    from emu.movement_search import refine
    for groups in (16,18):
        a=np.broadcast_to(np.arange(32,dtype=np.float32)[None,:,None,None],(groups,32,9,6)).copy()
        s=np.tile(np.arange(32),(groups,1))
        mean,std,elite=refine(a,s)
        assert mean.shape==(groups,9,6)
        assert elite.shape==(groups,4,9,6)
        assert np.all(elite[:,0]==31)
        assert np.all(mean==27.5)

def test_analysis_archive_keeps_receipts_and_arrays_locally(tmp_path):
    import hashlib,zipfile
    from scripts.research_archive import AnalysisArchive
    binary=tmp_path/"demo.npz";binary.write_bytes(b"memory")
    csv=tmp_path/"worlds.csv";csv.write_text("x,y\n1,2\n")
    result=tmp_path/"results.zip"
    with zipfile.ZipFile(result,"w") as z:
        a=AnalysisArchive(tmp_path,z);a.add(binary);a.add(csv);a.finish()
    with zipfile.ZipFile(result) as z:
        assert "worlds.csv" in z.namelist() and "demo.npz" not in z.namelist()
        row=json.loads(z.read("archive-scope.json"))["omitted"][0]
        assert row["sha256"]==hashlib.sha256(binary.read_bytes()).hexdigest()
    assert binary.read_bytes()==b"memory"
