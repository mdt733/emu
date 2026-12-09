import json
import numpy as np
from scripts.replay_gallery import load_clips

def test_momentum_trace_gallery(tmp_path):
    folder=tmp_path/"climbing-momentum-v1-test"/"school-180M"
    folder.mkdir(parents=True)
    (folder/"trajectories.json").write_text(json.dumps([
        dict(batch=0,seed=70601,world=0,height_mm=80,vx_mps=.4,
             success=True,held_out=True,slot=0,kind="autonomous momentum diagnostic"),
        dict(batch=1,seed=70601,world=0,height_mm=100,vx_mps=.5,
             success=False,held_out=True,slot=0,kind="autonomous momentum diagnostic")]))
    for batch in (0,1):
        q=np.zeros((2,1,15));q[:,:,3]=1
        np.savez_compressed(folder/f"traces-{batch}-70601.npz",
            world=np.array([0]),valid=np.ones((2,1),bool),post_qpos=q,
            foot_xyz=np.zeros((2,1,2,3)),target_contact=np.zeros((2,1,2),bool),
            torque_nm=np.zeros((2,1,6)),root_vx=np.full((2,1),.4+batch*.1),
            gravity_z=np.ones((2,1)),actual_wrench=np.zeros((2,1,6)))
    clips=load_clips(tmp_path)
    assert len(clips)==2
    assert {c["height"] for c in clips}=={80,100}
    assert all(c["held"] and c["frames"][0]["residual"]==0 for c in clips)
    assert {c["speed"] for c in clips}=={.4,.5}

    filtered=load_clips(tmp_path,study_name=folder.parent.name,actor=folder.name,height=100,speed=.5)
    assert len(filtered)==1 and filtered[0]["height"]==100
    assert not load_clips(tmp_path,study_name=folder.parent.name,actor="B-s9502")
