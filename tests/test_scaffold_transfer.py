import numpy as np
import pytest
from emu import scaffold_transfer as t


def test_all_poses_and_assignment():
    ids=np.arange(27,dtype=np.int32)
    d,y,a=t.variant_geometry(np,ids)
    assert len(set(zip(d,y,a)))==27
    np.testing.assert_allclose([d[0],y[0],a[0]],[.22,0.,0.])
    np.testing.assert_array_equal(t.assign_variant(np,np.array([-1,0,5,6,7,11]),np.array([.8,.8,.8,.49,.5,.9]),np.array([1,2,3,4,5,26])),[-1,-1,-1,0,5,26])


def test_compiled_assignment():
    jax=pytest.importorskip("jax")
    import jax.numpy as jnp
    rng=np.random.default_rng(615)
    ids=rng.integers(-1,12,4096,dtype=np.int32)
    draw=rng.random(4096,dtype=np.float32)
    choice=rng.integers(1,27,4096,dtype=np.int32)
    f=jax.jit(lambda i,d,c:t.assign_variant(jnp,i,d,c))
    np.testing.assert_array_equal(f(ids,draw,choice),t.assign_variant(np,ids,draw,choice))
    for a,b in zip(jax.jit(lambda v:t.variant_geometry(jnp,v))(np.arange(27)),t.variant_geometry(np,np.arange(27))):
        np.testing.assert_array_equal(a,b)


def test_birth_audit_and_corruption():
    ids=np.full((2,27),6);done=np.zeros_like(ids,dtype=bool)
    age=np.broadcast_to(np.arange(2)[:,None],ids.shape)
    v=np.broadcast_to(np.arange(27),ids.shape)
    d,y,yaw=t.variant_geometry(np,v)
    m=dict(skill_transfer_birth_variant=v,skill_scaffold_pre_x=1-d,skill_transfer_pre_y=.5+y,
        skill_transfer_pre_qw=np.cos(np.deg2rad(yaw)/2),skill_transfer_pre_qz=np.sin(np.deg2rad(yaw)/2))
    np.testing.assert_array_equal(t.audit_variant(m,ids,done,age,None),v)
    for key in ('skill_scaffold_pre_x','skill_transfer_pre_y','skill_transfer_pre_qz','skill_transfer_birth_variant'):
        bad={**m,key:m[key].copy()}
        bad[key][0,0]+=1 if key=='skill_transfer_birth_variant' else .1
        with pytest.raises(ValueError):t.audit_variant(bad,ids,done,age,None)
