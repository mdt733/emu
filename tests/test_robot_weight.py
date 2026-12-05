from types import SimpleNamespace
import numpy as np
import pytest
from emu.robot_weight import robot_weight_audit,check_audit
from emu.scaffold_guard import catastrophic_lesson_failure

def test_excludes_terrain_and_includes_attached_components():
    m=SimpleNamespace(body_mass=np.array([0.,.46,.02,.026,325.,325.]),
        body_parentid=np.array([0,0,1,2,0,0]),body_mocapid=np.array([-1,-1,-1,-1,0,1]),
        body_subtreemass=np.array([650.506,.506,.046,.026,325.,325.]),
        opt=SimpleNamespace(gravity=[0,0,-9.81]))
    a=robot_weight_audit(m,1)
    assert a["robot_mass_kg"]==pytest.approx(.506)
    assert a["nominal_robot_weight_n"]==pytest.approx(4.96386)
    assert a["legacy_overestimate_factor"]>1000
    assert check_audit(a)==pytest.approx(4.96386)
    m.body_subtreemass[1]+=10
    with pytest.raises(ValueError):robot_weight_audit(m,1)

def test_guard():
    c={"practice_uphill/approach/0":(40,0),"practice_uphill/survived/0":(40,0)}
    assert catastrophic_lesson_failure(c,True)
    assert not catastrophic_lesson_failure(c,False)
    c["practice_uphill/approach/0"]=(40,8)
    assert not catastrophic_lesson_failure(c,True)
    c["reference_uphill/survived/0"]=(100,19)
    assert catastrophic_lesson_failure(c,False)
