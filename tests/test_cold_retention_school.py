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
