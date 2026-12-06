"""Exact continuation contract tests, synthetic checkpoint bytes."""
from dataclasses import replace
from pathlib import Path
import pytest
from emu import scaffold_continuation as c
from emu.adaptive_scaffold import AdaptiveScaffold
from emu.training_config import TrainingConfig


def test_exact_parent_teacher_and_recipe(tmp_path,monkeypatch):
    name="A-s9501"
    parent=tmp_path/"old"/name
    ck=parent/"checkpoints"/"parent.pkl"
    ck.parent.mkdir(parents=True)
    ck.write_bytes(b"synthetic checkpoint bytes")
    old=replace(TrainingConfig(),steps=c.PARENT_STEP,run_dir=str(parent),seed=9501,envs=4096,
                skill_uphill_profile="scaffold-adaptive",live_skill_observer=True)
    old.save(parent/"training_config.json")
    new=replace(old,steps=c.TARGET,run_dir=str(tmp_path/"new"/name),resume=str(ck))
    teacher=AdaptiveScaffold()
    teacher.table[0]=[3,2,1]
    teacher.history[0]=[[4,4]]
    teacher.pending[0]={"17":[9,8]}
    teacher.confirm[0]={"17":1}
    state=teacher.state_dict(c.PARENT_STEP)
    meta=dict(run_name=name,step=c.PARENT_STEP,source_provenance=dict(git_commit=c.SOURCE),
              robot_model_sha256=c.MODEL,adaptive_scaffold_teacher=state)
    monkeypatch.setitem(c.PARENTS,name,dict(checkpoint=c.digest(ck),config=c.digest(parent/"training_config.json")))
    assert c.is_registered_extension(new,meta)
    assert c.validate_parent(new,ck,meta).state_dict(c.PARENT_STEP)==state
    with pytest.raises(ValueError,match="learning recipe"):
        c.validate_parent(replace(new,skill_uphill_practice_share=.2),ck,meta)
    with pytest.raises(ValueError,match="teacher checkpoint"):
        c.validate_parent(new,ck,{**meta,"adaptive_scaffold_teacher":None})
    with pytest.raises(ValueError,match="identity"):
        c.validate_parent(new,ck,{**meta,"run_name":"A-s9502"})
    ck.write_bytes(b"changed")
    with pytest.raises(ValueError,match="identity"):c.validate_parent(new,ck,meta)


def test_transfer_migration_preserves_doses_and_resets_evidence():
    from emu.scaffold_transfer import migrate_teacher
    t=AdaptiveScaffold();t.table[0]=[3,2,1];t.history[0]=[[4,4]];t.pending[0]={"17":[9,8]};t.confirm[0]={"17":1}
    migrate_teacher(t)
    assert t.table[0]==[3,2,2] and t.history[0]==[[4,4]]
    assert all(not p for p in t.pending+t.confirm) and t.regressions==[0]*6
