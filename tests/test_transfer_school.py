import csv
import numpy as np
import pytest
from emu.transfer_school import TransferTeacher, advance, verify_lessons, save_examples


def test_one_off_credit_and_no_reversal():
    z=np.zeros(9,dtype=int)
    state=(np.zeros((9,2),int),z,z,z.astype(bool))
    ids=np.array([6,7,8,9,10,11,11,0,-1])
    target=np.array([1,2,3,4,5,1,1,1,1])
    paid=z.copy()
    for t in range(24):
        heading=np.zeros(9)
        if t==0:
            heading[5]=np.pi
        top=np.tile([t in (1,3),t in (4,6)],(9,1))
        xy=np.tile([.96 if t<3 else 1.4,.5],(9,1))
        state,reward=advance(np,state,ids,target,z+2,top,xy,z+.3,heading,
                             z+1,(z+t)%2,z,np.arange(9)==6)
        paid=paid+reward
    assert paid.tolist()==[2,2,2,2,2,0,0,0,0]
    assert state[1][:5].tolist()==[5]*5


def sample():
    ids=np.tile(np.arange(6,12),(64,1))
    ones=np.ones_like(ids)
    return dict(skill_uphill_id=ids,episode_done=ones,episode_fell=1-ones,
                skill_scaffold_birth_code=np.where(np.arange(64)[:,None]<32,ones*24,ones*0),
                transfer_phase=np.where(np.arange(64)[:,None]<32,5,ids-6),
                transfer_turn=ones*0,transfer_paid=ones*0,skill_uphill_birth_stage=ones*0)


def test_unaided_failures_choose_the_next_gate_and_resume(tmp_path):
    teacher=TransferTeacher()
    m=sample()
    teacher.lessons(m,1,tmp_path,True)
    assert teacher.stage.tolist()==[1,2,3,4,5,0]
    packet={}
    weights=teacher.packet_into(packet)
    assert weights.min()>=1/12 and np.isclose(weights.sum(),1) and weights[0]>weights[-1]
    restored=TransferTeacher.from_state_dict(teacher.state_dict(1),1)
    assert restored.state_dict(1)==teacher.state_dict(1)
    m["skill_uphill_birth_stage"][:]=teacher.stage
    restored.lessons(m,2,tmp_path,True)
    rows=list(csv.DictReader((tmp_path/"transfer.csv").read_text().splitlines()))
    verify_lessons(rows,[1,2],True)
    with pytest.raises(ValueError):
        verify_lessons(rows,[1,2],False)
    with pytest.raises(ValueError):
        verify_lessons(rows[:-1],[1,2],True)


def test_fixed_teacher_and_retained_snippets(tmp_path):
    m=sample()
    teacher=TransferTeacher()
    teacher.lessons(m,1,tmp_path,False)
    verify_lessons(list(csv.DictReader((tmp_path/"transfer.csv").read_text().splitlines())),[1],False)
    m["transfer_action"]=np.ones((64,6,6))
    m["transfer_new"]=m["transfer_phase"]==5
    m["episode_done"][60:]=0
    save_examples(tmp_path,1,m,np.ones((384,360)))
    with np.load(tmp_path/"recovery-80mm.npz") as data:
        assert data["obs"].shape==(4,360)
        assert data["action"].shape==(4,6)
    assert not (tmp_path/"recovery-64mm.npz").exists()
