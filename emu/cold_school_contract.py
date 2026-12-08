"""Immutable continuous cold-school observation milestones.

These snapshots are not recovery checkpoints and must never be selected
as a resume source or used to adjust training. The runner independently
validates and examines them once the final learner is frozen.
"""
BATCH=4096*32
MILESTONES=tuple(((n+BATCH-1)//BATCH)*BATCH for n in (40_000_000,80_000_000,120_000_000))
FINAL_STEP=((160_000_000+BATCH-1)//BATCH)*BATCH

def requested_milestones(value,worlds,target,live_observer):
    if not value: return ()
    from .skill_retention import MIDPOINT as retention_mid,TARGET as retention_target
    if value==str(retention_mid) and worlds==4096 and target==retention_target and live_observer:return (retention_mid,)
    from .scaffold_continuation import MILESTONES as bridge, TARGET as bridge_target
    if value==",".join(map(str,bridge)) and worlds==4096 and target==bridge_target and live_observer:
        return bridge
    expected=",".join(map(str,MILESTONES))
    if value!=expected or worlds!=4096 or target!=FINAL_STEP or not live_observer:
        raise ValueError("Invalid registered cold-school milestones")
    return MILESTONES

def milestone_exam_names(name,parent_step,target):
    from .scaffold_continuation import MILESTONES as bridge, PARENT_STEP as bridge_parent, TARGET as bridge_target
    if parent_step==bridge_parent and target==bridge_target:return (*(f"{name}-at-{step}" for step in bridge),name)
    if parent_step!=0 or target!=FINAL_STEP: return (name,)
    return (*(f"{name}-at-{step}" for step in MILESTONES),name)
