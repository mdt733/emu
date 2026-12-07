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
    m=manifest((Path(__file__).resolve().parents[1]/"launch.json").read_text())
    assert m["module"]=="scripts.momentum_school"
    assert m["students"]==list(STUDENTS)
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
    m=json.loads((Path(__file__).resolve().parents[1]/"launch.json").read_text())
    focus={"root":str(tmp_path),"manifest":m}
    (tmp_path/"acceptance").mkdir();(tmp_path/"acceptance"/"combined.json").touch()
    (tmp_path/"campaign-status.json").write_text(json.dumps({"current":STUDENTS[0],"stages":{}}))
    students=[dict(name=n,last={},history=[],final_checkpoint=False) for n in STUDENTS]
    p=campaign_progress(focus,students,f"STUDIO TRAIN {STUDENTS[0]} {PARENT_STEP+WORLDS*ROLLOUT}",True)
    assert p["phase"]=="Student training"
    assert p["training_done"]==WORLDS*ROLLOUT
    assert p["training_total"]==240123904
    assert campaign_eta(focus,students,p,100)["remaining_seconds"]>0
