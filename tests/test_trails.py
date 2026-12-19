import csv
import numpy as np
import pytest
from emu import trails
from emu.transfer_school import (assign_stage,missing_stage,mixed_worlds,varied_envelope,
                                 verify_exposure,GATES)


def test_routes_are_paired_and_push_is_bounded():
    rows=trails.trials()
    t=trails.fixture(np,rows)
    assert len(rows)==384
    for r,v in zip(rows,t['profile']):
        np.testing.assert_allclose(np.diff(v[128:132])*1000,[r[k] for k in ('first','second','third')],atol=.001)
    live=np.ones(len(rows),bool)
    impulse=sum(trails.force(np,t,i,live)[:,1] for i in range(320))*.02
    np.testing.assert_allclose(impulse,.096*t["push"],atol=1e-6)
    assert not trails.force(np,t,45,~live).any()


def test_finish_cannot_be_earned_by_stalling_or_turning():
    rows=[dict(r,survived=1,final_x=4.,final_offset=.3,tail_speed=.25,support=.7,
               bad=0,turned=0,finish=1,grade_x=1,grade_y=2) for r in trails.trials(2)]
    for field,value in (("survived",0),("turned",1),("final_x",2),("tail_speed",0),("final_offset",1.)):
        assert not trails.finish(dict(rows[0],**{field:value}))
    assert trails.summarize(rows,2)["robust"]==8
    rows[2].update(finish=0,turned=1)
    assert trails.summarize(rows,2)["robust"]==7
    rows[2]["grade_x"]=2
    with pytest.raises(ValueError,match="Unmatched"):
        trails.summarize(rows,2)


def test_all_gates_have_protected_births_and_conditional_focus():
    assert missing_stage(np.array([18,0,0,0,14,0]))==5
    ids=np.full(1000,6)
    stage,_=assign_stage(np,ids,np.ones_like(ids),(np.arange(1000)+.5)/1000)
    assert np.bincount(stage).tolist()==[0,600,100,100,100,100]
    assert not assign_stage(np,ids-1,ids*0,ids*0.)[0].any()
    row=dict(step=1,mixed_frames=10,mixed_episodes=1,**dict.fromkeys(GATES,1))
    verify_exposure([row],[1],True)
    with pytest.raises(ValueError):
        verify_exposure([dict(row,place=0)],[1],True)


def test_ordinary_mixture_excludes_reserved_worlds():
    seed=np.arange(4096)
    no=seed<0
    selected=mixed_worlds(np,seed,no,seed*0-1,no,no)
    assert .20<selected.mean()<.30
    assert not mixed_worlds(np,seed,seed%4==0,seed%4-3,seed%4==1,seed%4==2).any()
    grade,up,down=varied_envelope(np,seed,selected,no*0.,no*0.,no*0.)
    for col in (up,down):
        assert not col[~selected].any() and .005<col[selected].min()<col.max()<=.0241
    assert 2<=grade[selected].min() and grade.max()<=8


def test_archived_controls_can_be_loaded_directly_or_from_zip(tmp_path, monkeypatch):
    import hashlib
    import zipfile
    from scripts import gen2
    previous=tmp_path/"emu-gen2-74cca6208e46"
    previous.mkdir()
    folder=tmp_path/"new"
    folder.mkdir()
    (folder/"paired-school.json").write_text("{}")
    (previous/"fixed-735.emupolicy").write_bytes(b"735")
    with zipfile.ZipFile(previous/"results-emu-gen2.zip","w") as z:
        z.writestr("fixed-736.emupolicy",b"736")
    calls=[]
    def capture(root,name,module,actor,target):
        assert module=="emu.trails"
        calls.append(name)
        (target/"trails.csv").write_text("test")
    monkeypatch.setattr(gen2,"call",capture)
    monkeypatch.setattr(gen2,"PRIOR",{i:hashlib.sha256(str(i).encode()).hexdigest() for i in (735,736)})
    gen2.prior_exams(folder)
    gen2.prior_exams(folder)
    assert calls==["prior-735-trails","prior-736-trails"]
