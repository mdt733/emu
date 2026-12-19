import numpy as np
from emu.live_skill_uphill import (uphill_heights,practice_heights,assigned_height,
    assigned_speed,uphill_assignment,UP_DISCOVERY_HEIGHTS_M,UP_DISCOVERY_SPEEDS,UP_VX)

def test_discovery_heights_preserve_sentinels():
    ids=np.arange(-1,12)
    old=assigned_height(np,ids,uphill_heights('engagement'))
    wide=assigned_height(np,ids,uphill_heights('discovery'),practice_heights('discovery'))
    np.testing.assert_array_equal(old[:7],wide[:7])
    np.testing.assert_allclose(wide[7:],UP_DISCOVERY_HEIGHTS_M)
    assert wide[0]==0

def test_discovery_jit_birth_distribution():
    import jax
    import jax.numpy as jnp
    keys=jax.random.split(jax.random.PRNGKey(1234),4096)
    @jax.jit
    def birth(keys):
        ids=uphill_assignment(jax,jnp,keys,jnp.ones((4096,),bool),1.,.25,.25)
        h=assigned_height(jnp,ids,uphill_heights('discovery'),practice_heights('discovery'))
        v=assigned_speed(jax,jnp,keys,ids,'discovery')
        old=assigned_height(jnp,ids,uphill_heights('engagement'))
        return ids,h,v,old
    ids,h,v,old=map(np.asarray,birth(keys))
    np.testing.assert_array_equal(h[ids<6],old[ids<6])
    np.testing.assert_allclose(v[ids<6],UP_VX)
    for i in range(6,12):
        for s in UP_DISCOVERY_SPEEDS:
            mask=(ids==i)&np.isclose(v,s)
            assert mask.any()
            np.testing.assert_allclose(h[mask],UP_DISCOVERY_HEIGHTS_M[i-6])
