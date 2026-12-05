import numpy as np
from emu.live_skill_uphill import assigned_lift,assigned_speed,assigned_height,uphill_heights,practice_heights
from emu.rewards import remove_discovery_style_payments

def test_style_removal_scope():
    ids=np.array([-1,0,5,6,11])
    reward=np.ones(5)
    terms={"weighted_clearance":np.full(5,.16),"weighted_smoothness":np.full(5,.12),"weighted_alive":np.full(5,.58)}
    out,paid,removed=remove_discovery_style_payments(np,reward,terms,ids)
    np.testing.assert_array_equal(out[:3],reward[:3])
    np.testing.assert_allclose(out[3:],.72)
    np.testing.assert_allclose(removed,[0,0,0,.28,.28])
    np.testing.assert_array_equal(paid["weighted_alive"],terms["weighted_alive"])
    np.testing.assert_allclose(paid["weighted_clearance"],[.16,.16,.16,0,0])
    np.testing.assert_allclose(terms["weighted_smoothness"],.12)

def test_lift_commands_are_practice_only():
    import jax
    import jax.numpy as jnp
    ids=jnp.tile(jnp.arange(-1,12),315)[:4095]
    keys=jax.random.split(jax.random.PRNGKey(50615),len(ids))
    def sample(profile):
        return np.asarray(jax.jit(lambda k:assigned_lift(jax,jnp,k,ids,profile))(keys))
    wide=sample("discovery")
    lift=sample("lift-discovery")
    style=sample("style-discovery")
    np.testing.assert_array_equal(wide,style)
    np.testing.assert_array_equal(lift[np.asarray(ids)<6],wide[np.asarray(ids)<6])
    for i in range(6,12):
        for target in (.012,.036,.060):
            assert np.any(np.isclose(lift[np.asarray(ids)==i],target))
    for profile in ("lift-discovery","style-discovery"):
        np.testing.assert_array_equal(assigned_height(np,np.asarray(ids),uphill_heights(profile),practice_heights(profile)),assigned_height(np,np.asarray(ids),uphill_heights("discovery"),practice_heights("discovery")))
