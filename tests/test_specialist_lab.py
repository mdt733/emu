import numpy as np
import pytest
from scripts import specialist_lab_contract as c
from scripts.reverse_specialist import contact_frames,phase_frames,targeted_indices,choose_bank

def test_campaign_budget():
    assert c.TARGET==346554368
    assert len(c.STUDENTS)==8 and set(c.ARMS)==set('ABCD')
    assert len(c.STUDENTS)*(c.TARGET-c.PARENT_STEP)==335544320
    assert all(x['vary_lift'] and x['exploration_floor']==.1 for x in c.ARMS.values())
    assert 2*len(c.TEACHERS)*len(c.REVERSE_STAGES)*c.REVERSE_UPDATES*c.REVERSE_WORLDS*c.ROLLOUT==6291456

def test_sustained_contacts_and_targeted_interval():
    contacts=np.zeros((350,2),bool)
    contacts[10:14,0]=True # insufficient transient contact
    contacts[150:155,0]=True
    contacts[172:177,1]=True
    assert contact_frames(contacts)==(154,176)
    np.testing.assert_array_equal(phase_frames(contacts),[177,155,134,0])
    np.testing.assert_array_equal(targeted_indices(contacts),np.arange(104,207))
    contacts[176,1]=False
    with pytest.raises(ValueError,match='bilateral'):phase_frames(contacts)

def test_compiled_nested_bank_replacement():
    jax=pytest.importorskip('jax')
    import jax.numpy as jnp
    bank={'q':jnp.arange(128*13).reshape(128,13),'sensor':{'hist':jnp.ones((128,5,72))},'static':jnp.array(3)}
    step=jax.tree.map(lambda v:v*0,bank);mask=jnp.arange(128)%3==0
    got=jax.jit(lambda b,s,m:choose_bank(jax,jnp,b,s,m))(bank,step,mask)
    np.testing.assert_array_equal(got['q'][mask],bank['q'][mask])
    np.testing.assert_array_equal(got['sensor']['hist'][mask],bank['sensor']['hist'][mask])
    assert not np.asarray(got['q'][~mask]).any() and int(got['static'])==0

def test_balanced_library_and_hash_guard(tmp_path):
    import json
    from types import SimpleNamespace
    root=tmp_path
    folder=root/'discovery'/'faculty';folder.mkdir(parents=True)
    spec=dict(schema=c.SCHEMA,arms=c.ARMS,target=c.TARGET,parent_source=c.SOURCE,students=list(c.STUDENTS))
    (root/'study.json').write_text(json.dumps(spec))
    np.savez_compressed(folder/'demo.npz',obs=np.ones((3,360)),action=np.zeros((3,6)))
    np.savez_compressed(folder/'reverse.npz',obs=np.zeros((2,360)),action=np.ones((2,6)))
    seal=dict(parent_source=c.SOURCE,model_sha256=c.MODEL,teachers=c.TEACHERS,demo_rows=3,reverse_rows=2,
        files={n:c.sha(folder/n) for n in ('demo.npz','reverse.npz')})
    (folder/'library.json').write_text(json.dumps(seal))
    cfg=SimpleNamespace(steps=c.TARGET,run_dir=str(root/'runs'/'D-s9501'),seed=9501)
    settings,data=c.training_options(cfg)
    assert settings['replay_rows']==dict(demo=3,reverse=2) and data[0].shape==(6,360)
    np.testing.assert_array_equal(data[0][:3],1.)
    np.testing.assert_array_equal(data[0][3:],0.)
    (folder/'reverse.npz').write_bytes(b'corrupt')
    with pytest.raises(RuntimeError,match='changed'):c.training_options(cfg)


def test_historical_sha256_pin_lengths():
    import re
    for library in c.HISTORICAL.values():
        assert len(library['files'])==6
        for digest in [library['actor'],*library['files'].values()]:
            assert re.fullmatch(r'[0-9a-f]{64}',digest)
