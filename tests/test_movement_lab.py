import numpy as np
import pytest
from emu import movement_search as m
from scripts import movement_lab_contract as c

def test_budget_and_pairing():
    assert c.TARGET==304611328
    assert len(c.STUDENTS)==12
    assert len(c.STUDENTS)*c.UPDATES*c.WORLDS*c.ROLLOUT==704643072
    assert len(m.GROUPS)*m.CANDIDATES*m.SEARCH_ROUNDS*2==27648
    for s in c.SEEDS:assert {n.split('-')[0] for n in c.STUDENTS if n.endswith(str(s))}==set(c.ARMS)

def test_population_and_refinement():
    rng=np.random.default_rng(9)
    mean=np.zeros((len(m.GROUPS),9,6));std=np.full_like(mean,.24)
    a=m.population(rng,mean,std)
    assert a.shape==(18,64,9,6)
    assert not a[:,0].any() and not a[:,:,0].any() and not a[:,:,-1].any()
    assert np.max(np.abs(a))<=m.BOUND+1e-6
    ranks=np.broadcast_to(np.arange(64),(18,64))
    mu,sd,elite=m.refine(a,ranks)
    np.testing.assert_array_equal(elite,a[:,[63,62,61,60]])
    b=m.population(rng,mu,sd,elite)
    np.testing.assert_array_equal(b[:,1:5],elite)
    assert np.min(sd)>=.075-1e-6

def test_movement_score_prioritizes_healthy_crossing():
    d=dict(survived=np.array([1,1,0,1]),lab_near_traversal=np.array([0,1,1,1]),
        both_feet_top_five=np.array([0,1,1,1]),lead_foot_top=np.array([0,1,1,1]),
        traversed_5frame=np.array([0,0,1,1]),best_forward_progress_m=np.array([0.,.5,.9,.9]))
    s=m.score(d,np.zeros((4,9,6)))
    assert s[3]>s[1]>s[2]>s[0]

def test_compiled_residual_and_replay_grad():
    jax=pytest.importorskip("jax")
    import jax.numpy as jnp
    a=np.zeros((2,9,6),np.float32);a[:,1]=.4
    f=jax.jit(lambda k,i:m.residual_at(jnp,k,i))
    for i,want in [(0,0),(10,.2),(20,.4),(30,.2),(40,0),(160,0),(349,0)]:
        np.testing.assert_allclose(f(a,i),want,atol=1e-6)
    p=jnp.zeros((2,6));t=jnp.ones((2,6));w=jnp.array([.3,0.])
    loss,grad=jax.value_and_grad(lambda v:m.weighted_replay_loss(jnp,v,t,w))(p)
    np.testing.assert_allclose(loss,.15)
    np.testing.assert_allclose(grad[0],-.05)
    np.testing.assert_allclose(grad[1],0.)

def test_library_contract(tmp_path):
    import json
    from types import SimpleNamespace
    root=tmp_path;folder=root/'discovery'/'B-s9501';folder.mkdir(parents=True)
    run=root/'runs'/'X-s9501'
    spec=dict(schema=c.SCHEMA,arms=c.ARMS,target=c.TARGET,parent_source=c.SOURCE,students=list(c.STUDENTS))
    (root/'study.json').write_text(json.dumps(spec))
    np.savez_compressed(folder/'demo.npz',obs=np.ones((3,360),np.float32),action=np.zeros((3,6),np.float32))
    np.savez_compressed(folder/'anchor.npz',obs=np.zeros((2,360),np.float32),action=np.ones((2,6),np.float32))
    (folder/'library.json').write_text(json.dumps(dict(actor_sha256=c.PARENTS[9501]['actor'],
        demo_rows=3,anchor_rows=2,files={k:c.sha(folder/k) for k in ('demo.npz','anchor.npz')})))
    cfg=SimpleNamespace(steps=c.TARGET,run_dir=str(run),seed=9501)
    settings,data=c.training_options(cfg)
    assert settings['replay_rows']==dict(demo=3,anchor=2) and data[0].shape==(5,360)
    assert settings['exploration_floor']==.22 and settings['vary_lift']
    (folder/'demo.npz').write_bytes(b'bad')
    with pytest.raises(RuntimeError,match='changed'):c.training_options(cfg)
