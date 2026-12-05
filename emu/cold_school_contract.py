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
    expected=",".join(map(str,MILESTONES))
    if value!=expected or worlds!=4096 or target!=FINAL_STEP or not live_observer:
        raise ValueError("Invalid registered cold-school milestones")
    return MILESTONES

def milestone_exam_names(name,parent_step,target):
    if parent_step!=0 or target!=FINAL_STEP: return (name,)
    return (*(f"{name}-at-{step}" for step in MILESTONES),name)
