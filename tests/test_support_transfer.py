import numpy as np
from scripts.support_transfer_contract import *

def test_trajectory_contract():
    for h in HEIGHTS:
        for lead in LEADS:
            for shift in SHIFTS:
                k=knots(h/1000,lead,shift,.018)
                assert len(k)==len(STAGES)+1==len(FRAMES)+1
                assert k[2][0][1]*(-1 if lead==1 else 1)>0
                assert k[3][1][lead,2]>h/1000+.018
                assert k[4][1][lead,0]>.018
                np.testing.assert_allclose(k[-1][1][:,2],h/1000+.017)
                np.testing.assert_array_equal(k[-2][0],k[-1][0])
                np.testing.assert_array_equal(k[-2][1],k[-1][1])

def test_assistance_contract():
    for a in AIDS:
        assert aid_at(a,"settle",.5)==a
        assert aid_at(a,"release",.5)==0
        assert aid_at(a,"release",1.)==0
        for t in np.linspace(0,1,20):
            q=aid_at(a,"release",t)
            assert 0<=q<=a
            assert np.linalg.norm(capped([10.,-20.,30.],q))<=q+1e-12
    assert len(CASES)*len(AIDS)*len(SHIFTS)*len(LEADS)==112


def test_streak_and_budget():
    assert sum(FRAMES)==640
    assert update_streak(24,True)==25
    assert update_streak(24,False)==0
    assert np.all(capped([10.,-20.,30.],0.)==0.)
