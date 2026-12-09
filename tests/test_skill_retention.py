import json
import numpy as np
from emu.skill_retention import *
from scripts.retention_progress import progress,eta

def test_budget():
    assert TARGET-PARENT_STEP==41943040
    assert (TARGET-PARENT_STEP)*len(STUDENTS)==251658240
    assert MIDPOINT-PARENT_STEP==20971520
    assert len(STUDENTS)==6
    assert ARMS["C"]["anchor_weight"]==ARMS["B"]["anchor_weight"]

def test_protection_loss_and_gradient():
    import jax,jax.numpy as jnp
    t=np.zeros((6,32,6),np.float32)
    p=t.copy();p[0]=.2
    b,m,x=protection_loss(np,p,t,.3,0.)
    c,m2,x2=protection_loss(np,p,t,.3,2.)
    np.testing.assert_allclose(m,[.04,0,0,0,0,0],atol=1e-6)
    np.testing.assert_allclose(b,.002,atol=1e-6)
    np.testing.assert_allclose(c,.012,atol=1e-6)
    grad=jax.jit(jax.grad(lambda z:protection_loss(jnp,z,jnp.asarray(t),.3,2.)[0]))(jnp.asarray(p))
    assert np.all(np.asarray(grad)[0]>0) and np.all(np.asarray(grad)[1:]==0)
    assert protection_loss(np,t,t,.3,2.)[0]==0

def test_studio_counts(tmp_path):
    focus={"root":str(tmp_path),"manifest":{"students":list(STUDENTS)}}
    (tmp_path/"campaign-status.json").write_text(json.dumps({"current":STUDENTS[0],"stages":{"acceptance":"complete"}}))
    p=progress(focus,[],f"STUDIO TRAIN {STUDENTS[0]} {MIDPOINT}",True)
    assert p["phase"]=="Student training" and p["training_total"]==251658240
    assert eta(focus,[],p,100)["remaining_seconds"]>0
