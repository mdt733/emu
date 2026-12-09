from emu.outcome_teacher import *
from scripts.outcome_school import self_test
def test_stage_controller():self_test()
def test_no_single_block_response():
    assert decision("feedback",.04,[220,220],[100,220])["boost"]==.04
    assert decision("feedback",.10,[220,220],[100,100])["boost"]==.10
    assert decision("feedback",.02,[220,220],[250,250])["boost"]==.02
