import numpy as np
from emu.nn_scaffold import *
from scripts.nn_scaffold_trace import streak_event,reduce_scaffold

def test_force_caps():
    v=np.array([-.2,0.,.125,.25,.6])
    live=np.array([True,True,True,True,False])
    for i in range(350):
        for mode in MODES:
            f=scaffold_force(np,i,v,live,5.,mode)
            assert f.shape==(5,3) and np.all(f>=0)
            assert np.all(f[:,1]==0) and np.all(f[~live]==0)
            assert np.all(f[:,0]<=.75+1e-10) and np.all(f[:,2]<=1.25+1e-10)
            if i>=RELEASE_FRAME or mode=="control":assert not f.any()
            if mode!="engage":assert not f[:,0].any()
    np.testing.assert_allclose(scaffold_force(np,50,v,live,5.,"engage")[:,0],[.75,.75,.375,0,0])

def test_release_evidence():
    n=128;t=350
    valid=np.ones((t,n),bool)
    tr=dict(valid=valid,live_before=valid.copy(),root_xyz=np.zeros((t,n,3)),
        target_contact=np.ones((t,n,2),bool),gravity_z=np.ones((t,n)),support_proxy=np.ones((t,n)),
        bad_contact=np.zeros((t,n)),heading_rad=np.zeros((t,n)),
        aid_force_n=np.zeros((t,n,3)),actual_wrench=np.zeros((t,n,6)))
    tr["root_xyz"][:,:,1]=.5
    tr["root_xyz"][:,:,0]=1.0
    tr["root_xyz"][200:,:,0]=1.2
    d=dict(world=0,kind="step_up",exact_step_m=.08,survived=True,lead_foot_top=True,both_feet_top_five=True,traversed_5frame=False)
    row=reduce_scaffold(tr,[d],"control",5.)[0]
    assert row["post_release_mission"] and row["both_reconfirmed_after_release"]
    tr["root_xyz"][:,:,0]=1.2
    assert not reduce_scaffold(tr,[d],"control",5.)[0]["post_release_mission"]
    import pytest
    tr["actual_wrench"][200,0,0]=.1
    with pytest.raises(ValueError):reduce_scaffold(tr,[d],"control",5.)


def test_jax_force_schedule():
    import pytest
    jax=pytest.importorskip("jax")
    import jax.numpy as jnp
    vx=np.linspace(-.5,.6,128,dtype=np.float32);live=np.arange(128)%4!=0
    for mode in MODES:
        got=jax.jit(jax.vmap(lambda i:scaffold_force(jnp,i,jnp.asarray(vx),jnp.asarray(live),4.96366,mode)))(jnp.arange(350))
        expected=np.stack([scaffold_force(np,i,vx,live,4.96366,mode) for i in range(350)])
        np.testing.assert_allclose(got,expected,atol=2e-7,rtol=1e-6)
        assert not np.asarray(got)[150:].any()
