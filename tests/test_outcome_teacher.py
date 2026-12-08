from emu.outcome_teacher import *
from scripts.outcome_school import self_test

def test_controller_and_checkpoint():
    self_test()

def test_sparse_evidence_and_no_reuse():
    r=OutcomeTeacher("feedback")
    assert r.observe([(1,0)]*6,2_000_000) is None
    assert r.boost==BASE_BOOST and r.reviews==0
    assert r.observe([(19,3)]*6,131072)["reason"]=="await_confirmation"
    assert r.boost==BASE_BOOST
    assert r.observe([(0,0)]*6,2_000_000) is None
    assert r.boost==BASE_BOOST and r.reviews==1
