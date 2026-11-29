import numpy as np
import pytest
from scripts.physical_lab_kinematics import planar_foot,grid_for,nearest
from scripts.physical_lab_trace import reduce_mechanics,select_representatives
from scripts.physical_lab_contract import ACTORS,CASES

def test_planar_reach():
    a=(-.191,-.191); b=(.191,-.191)
    np.testing.assert_allclose(planar_foot(0.,0.,a,b,.4,.018),(0.,0.),atol=1e-12)
    grid=grid_for(((-.48,.48),(-.58,.58)),a,b,.4,.018)
    assert .188<grid[2].max()<.190
    assert nearest(grid,(.18,.08))[2]<.002
    assert nearest(grid,(.24,.08))[2]>.05

def test_first_life_and_motor_reduction():
    tr={k:np.zeros((5,1,6)) for k in ('joint_rad','torque_nm','delivered_rad')}
    tr.update(valid=np.array([[1],[1],[1],[0],[0]],bool),torque_limit_nm=np.ones((5,1,6)),
        root_xyz=np.zeros((5,1,3)),foot_xyz=np.zeros((5,1,2,3)),
        foot_bottom_m=np.zeros((5,1,2)),foot_surface_m=np.zeros((5,1,2)),
        tof_valid=np.ones((5,1,16),bool))
    tr['torque_nm'][:2,0,1]=.96
    tr['torque_nm'][3:,0,1]=999.
    tr['foot_xyz'][:2,0,0,0]=.95
    tr['foot_bottom_m'][1,0,0]=.081
    d=dict(world=0,kind='step_up',exact_step_m=.08,vx=.25,survived=False,
        lead_foot_top=False,both_feet_top_five=False,traversed_5frame=False,fall_frame=4)
    rows=reduce_mechanics(tr,[d],np.array([.08])); r=rows[0]
    assert r['valid_frames']==3 and r['any_saturated_frames']==2
    assert r['r_hip_pitch_longest_sat_frames']==2 and r['r_knee_sat_frames']==0
    assert r['near_lip_foot_frames']==2 and r['near_lip_clear_foot_frames']==1
    assert select_representatives(rows)==[0]
    tr['valid'][4,0]=True
    with pytest.raises(ValueError): reduce_mechanics(tr,[d],np.array([.08]))
    tr['valid'][4,0]=False; tr['torque_nm'][0,0,0]=1.1
    with pytest.raises(ValueError): reduce_mechanics(tr,[d],np.array([.08]))

def test_registration():
    assert len(ACTORS)==6 and len(CASES)==19
    assert sum(k=="exam" for _,k in CASES)==18
