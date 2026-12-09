from emu.live_state_classroom import *
from scripts.live_state_classroom_contract import *
def test_bank_diversity_and_budget():
    records=[dict(seed=1,world=i,height_mm=28+4*(i//4),vx_mps=.3+.1*(i%4)) for i in range(8)]
    p=balanced_pool(records,96)
    assert len({r["world"] for r in p[:8]})==8
    assert all(sum(r["world"]==i for r in p)==12 for i in range(8))
    assert [int(fresh_mask(96,i).sum()) for i in range(4)]==[24,24,24,96]
    assert TARGET==18874368 and len(STUDENTS)*TARGET==37748736
    assert teacher_gate((5,100),(10,100),(15,100))["qualified"]
    assert not teacher_gate((5,100),(10,100),(14,100))["qualified"]
