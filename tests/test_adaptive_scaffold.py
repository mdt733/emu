import numpy as np
import pytest
from emu.adaptive_scaffold import *


def test_birth_doses_and_generations():
    table = [[4, 3, 7]]*6
    ids = np.array([-1, 0, 5, 6, 7, 8, 9, 10, 11])
    draws = np.array([.1,.1,.1,.1,.49,.5,.65,.79,.80])
    got = birth_code(np, ids, draws, pack_table(table))
    assert got.tolist() == [-1,-1,-1,198,198,193,197,197,175]
    u, f = decode(np, got)
    np.testing.assert_array_equal(u,[0,0,0,1,1,.75,1,1,0])
    np.testing.assert_array_equal(f,[0,0,0,.75,.75,.75,.5,.5,0])
    with pytest.raises(ValueError): pack_table([[5, 0, 0]]*6)


def block(case, generation, rates):
    return {(case, generation*25+d):[30,0,0,0,0,0,k,0] for d,k in rates.items()}


def test_independent_axes_and_freshness():
    t = AdaptiveScaffold()
    b = block(2,0,{24:27,19:25,23:3,0:0})
    assert t.observe(b)[0]['old']==[4,4]
    assert t.table[2]==[4,4,0]
    assert t.observe(b)[0]['new']==[3,4]
    assert t.table[2]==[3,4,1] and t.table[1]==[4,4,0]
    assert t.observe(b)==[]  # no vote from old generation
    state=t.state_dict(123)
    restored=AdaptiveScaffold.from_state_dict(state,123)
    assert restored.state_dict(123)==state
    with pytest.raises(ValueError): AdaptiveScaffold.from_state_dict(state,124)
    b=block(2,1,{19:27,14:25,18:26,0:25})
    restored.observe(b)
    assert restored.observe(b)[0]['new']==[0,0]
    assert restored.table[2]==[0,0,2]


def test_terminal_mission_not_traversal_or_survival_alone():
    metrics={'episode_done':np.array([[1,1,1,0]]), 'skill_uphill_id':np.array([[6,6,7,6]]),
             'skill_scaffold_birth_code':np.array([[24,24,0,24]]), 'episode_fell':np.array([[1,0,0,0]])}
    for k in GATES[:5]: metrics['skill_stair_'+k]=np.array([[1,0,1,1]])
    out=terminal_counts(metrics)
    assert out[(0,24)]==[2,1,1,1,1,1,0,1]
    assert out[(1,0)]==[1,1,1,1,1,1,1,1]


def test_jax_birth_equivalence():
    jax=pytest.importorskip('jax')
    import jax.numpy as jnp
    rng=np.random.default_rng(22)
    ids=rng.integers(-1,12,4096,dtype=np.int32)
    draws=rng.random(4096,dtype=np.float32)
    table=pack_table([[4,3,0],[1,0,1],[0,1,2],[0,0,3],[3,2,4],[4,4,5]])
    f=jax.jit(lambda i,d,t:birth_code(jnp,i,d,t))
    np.testing.assert_array_equal(f(ids,draws,table),birth_code(np,ids,draws,table))


def test_repair_after_fresh_zero_dose_regression():
    t=AdaptiveScaffold()
    b=block(0,0,{24:27,19:25,23:25,0:25})
    t.observe(b); t.observe(b)
    assert t.table[0]==[0,0,1]
    b=block(0,1,{0:1})
    assert not t.observe(b)[0]['repair']
    assert t.observe(b)[0]['repair']
    assert t.table[0]==[4,4,2]
