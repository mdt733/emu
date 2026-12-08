from emu.cold_retention_school import *
def test_cold_budget_and_stages():
    assert TARGET==260046848
    assert len(STUDENTS)==2 and TARGET*len(STUDENTS)==520093696
    assert STAGES[0]==20054016
def test_ledger_monotonic_and_partial():
    old={f:None for f in FAMILIES}
    q=select_ledger(old,{"control":{"score":.8,"successful_seeds":2},"slope":{"score":.9,"successful_seeds":1}},STAGES[1],"a"*64)
    assert q["control"]["step"]==STAGES[1] and q["slope"] is None
    q2=select_ledger(q,{"control":{"score":.79,"successful_seeds":3}},STAGES[2],"b"*64)
    assert q2==q
    q3=select_ledger(q,{"control":{"score":.85,"successful_seeds":3}},STAGES[2],"b"*64)
    assert q3["control"]["step"]==STAGES[2]

def test_inactive_families_do_not_pay_or_update():
    import numpy as np
    import jax,jax.numpy as jnp
    from emu.skill_retention import protection_loss
    p=np.full((6,32,6),.2,np.float32);target=np.zeros_like(p)
    mask=np.array([1,0,1,0,1,0],np.float32)
    a,m,e=protection_loss(np,p,target,.3,2.,mask)
    np.testing.assert_allclose(a,.072,atol=1e-6)
    assert np.all(m[mask==0]==0)
    g=jax.jit(jax.grad(lambda x:protection_loss(jnp,x,jnp.asarray(target),.3,2.,jnp.asarray(mask))[0]))(jnp.asarray(p))
    assert np.all(np.asarray(g)[mask==0]==0)
    assert np.all(np.asarray(g)[mask==1]>0)
    assert protection_loss(np,p,target,.3,2.,np.zeros(6,np.float32))[0]==0
