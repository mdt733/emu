import numpy as np
from emu.scaffold_school import *

def test_registered_schedule():
    assert FINAL_STEP==162004992 and ZERO_STEP==151519232 and HOLD_END==135790592
    assert FINAL_STEP-ZERO_STEP==80*UPDATE_STEPS
    for t,g in ((PARENT_STEP,1.),(HOLD_END,1.),((HOLD_END+ZERO_STEP)//2,.5),(ZERO_STEP,0.),(FINAL_STEP,0.)):
        assert school_gain(t,"scaffold-train")==g
        assert school_gain(t,"scaffold-control")==0.

def test_assistance_scope():
    ids=np.arange(-1,12)
    vx=np.zeros(13);cmd=np.full(13,.16)
    for g in (0.,.5,1.):
        for age in range(350):
            force=lesson_force(np,ids,np.full(13,age),vx,cmd,g,5.)
            assert not force[ids<6].any()
            assert not force[:,1].any()
            assert np.all(force[:,0]>=0.) and np.all(force[:,0]<=g)
            assert np.all(force[:,2]>=0.) and np.all(force[:,2]<=2.5*g)
            if age>=RELEASE_AGE or g==0:assert not force.any()
    force=lesson_force(np,ids,np.full(13,50),cmd,cmd,1.,5.)
    assert not force[:,0].any()
    np.testing.assert_allclose(force[ids>=6,2],2.5)

def test_jax_matches_numpy():
    import pytest
    jax=pytest.importorskip("jax")
    import jax.numpy as jnp
    ids=np.tile(np.arange(-1,12),316)[:4096]
    age=np.arange(4096)%350
    vx=np.linspace(-.4,.5,4096,dtype=np.float32)
    cmd=np.full(4096,.25,dtype=np.float32)
    expected=lesson_force(np,ids,age,vx,cmd,.73,4.96366)
    actual=jax.jit(lambda i,a,v,c,g:lesson_force(jnp,i,a,v,c,g,4.96366))(ids,age,vx,cmd,.73)
    np.testing.assert_allclose(actual,expected,atol=3e-7,rtol=1e-6)
