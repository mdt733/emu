"""Host-side regression tests for the momentum diagnostic."""
import numpy as np
from scripts.climbing_momentum import HEIGHTS, SPEEDS, SEEDS, REPS, plan, packet, approach_metrics

def test_matrix_is_complete_and_matched():
    cells=[c for batch in plan() for c in batch]
    assert len(cells)==len(set(cells))==56
    assert set(cells)=={(v,h) for v in SPEEDS for h in HEIGHTS}
    assert len(cells)*REPS*len(SEEDS)*4==3136
    for batch in plan():
        heights,cmd,groups=packet(batch)
        assert heights.shape==(98,) and cmd.shape==(98,3)
        assert np.all(cmd[:,1:]==0)
        np.testing.assert_array_equal(groups.reshape(-1,REPS),
            np.tile(np.arange(REPS),(len(batch),1)))
        np.testing.assert_allclose(heights[::REPS],[h/1000 for v,h in batch])
        np.testing.assert_allclose(cmd[::REPS,0],[v for v,h in batch])

def test_measured_approach_excludes_contact_and_invalid_frames():
    tr=dict(valid=np.array([[1],[1],[1],[1],[0]],bool),
        target_contact=np.zeros((5,1,2),bool),
        root_xyz=np.zeros((5,1,3),np.float32),
        root_vx=np.array([[.1],[.2],[.9],[.8],[3.]]))
    tr["target_contact"][2,0,0]=True
    a=approach_metrics(tr,0)
    assert a["approach_frames"]==2 and a["first_contact_frame"]==2
    np.testing.assert_allclose([a["approach_peak_vx"],a["approach_tail_vx"]],[.2,.15])
    tr["valid"][:]=False
    a=approach_metrics(tr,0)
    assert a["approach_frames"]==0 and a["approach_tail_vx"]=="" and a["first_contact_frame"]==-1
