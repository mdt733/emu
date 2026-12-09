import numpy as np
from emu.frontier_school import *

def test_frontier():
    rows=[dict(kind="step_up",exact_step_m=h/1000,survived="True",lead_foot_top=str(h<=32),both_feet_top_five=str(h<=28),traversed_5frame=str(h<=24)) for h in range(4,81,4) for _ in range(10)]
    d=frontier_lesson(rows)
    assert d["heights_mm"]==[16,20,24,28,32,36]
    assert d["search_mm"]==[24,28,32,36]
    assert d["counts"]["32"]==[10,10,0,0]
    assert TARGET-PARENT_STEP==20971520

def test_anchor_refresh_is_conservative():
    old=(np.zeros((6,256,360),np.float32),np.zeros((6,256,6),np.float32),np.array([1,1,1,1,0,1],np.float32))
    new=(np.ones_like(old[0]),np.ones_like(old[1]),np.ones(6,np.float32))
    before={"control":{"stand":1},"recovery":{"kick":1}}
    after={"control":{"stand":1},"recovery":{"kick":1},"uphill":{"up20":1}}
    (o,a,m),d=merge_anchors(old,new,before,after,{"stand":30,"kick":32},{"stand":34,"kick":20})
    assert d["control"]=="refresh_half" and d["recovery"]=="retain" and d["uphill"]=="acquire"
    assert o[0].mean()==.5 and o[3].mean()==0 and o[4].mean()==1 and m.all()
