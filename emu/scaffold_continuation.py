"""Registered exact V4 -> V5 continuation, not a generic warm-start bypass.

All four checkpoint, actor and config hashes come from the sealed V4
results archive. No checkpoint or original study is changed.
"""
from dataclasses import asdict
from pathlib import Path
import hashlib

SOURCE="80ea7595b9d8cff5f92152bc45857262c58e2443"
STUDY="ks150-live-skill-scaffold-v4-80ea7595b9d8"
MODEL="21b5856b7a248e5d5b988e2735255d57ec79bae1a7cab0bcb72f481bfc36f470"
PARENT_STEP=162004992
BATCH=4096*32
MIDPOINT=PARENT_STEP+160*BATCH
TARGET=PARENT_STEP+320*BATCH
MILESTONES=(MIDPOINT,)
RESULT="results-live-skill-scaffold-v5.zip"
PARENTS={
    "W-s9501":dict(checkpoint="fc089fa122f847653e679b795bf5aad0d32ef24e82f657d9f2bdc833c5da80a1",actor="b305715735d3819356607c5207813c3210353dd8974eb11341ab4b40f59c389c",config="6088074ba4f323f18255155bf4e88bf5c6270dd02f50d4373e2655704539b26e"),
    "A-s9501":dict(checkpoint="ebf537972ea8fb967eafb87970a059b28e6b28b2aed97b2864837cc7839eb351",actor="26f9da37cf245a896c2b81f3968c50892554c018bb3c3c2e5b3d2f3bcbeaee59ac",config="057a008e054d59dd3bab1b46a6e761e5258371b0f542fcd0777fa778dc8ad7f3"),
    "A-s9502":dict(checkpoint="124d8c8145a68fe26626a245bff7893c9780c4ce42499bad833a557204559c35",actor="a66a70c8e9339e14758033fdc1ff01a78d06628dffedb48d96009fb48b2b5eb7",config="2f49672f5a84deefea37fd8a92ad7cb52bd58d7fc16a818bfcc51e892c146885"),
    "W-s9502":dict(checkpoint="0b0152db9a6bfe037adaced212b4ee55b4e63e6f9dfe5d6280d167aa47b2d141",actor="beb072b46dffd5a503185c13f8f2e765b1c4bcec61184236ae2febf92d665ce2",config="390a072e028bf8fad22c0d58981977edf120dbc8b783eb40c26bcd3f6b328623"),
}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()


def matching_recipe(parent,child):
    old,new=asdict(parent),asdict(child)
    if old['steps']!=PARENT_STEP or new['steps']!=TARGET:
        raise ValueError("V5 parent/target age mismatch")
    for k in ('steps','run_dir','device','resume'):
        old.pop(k);new.pop(k)
    if old!=new:
        raise ValueError("V5 may not change the learning recipe: "+str({k:(old[k],new[k]) for k in old if old[k]!=new[k]}))


def validate_parent(config,path,meta):
    """Return restored scaffold teacher (or None for W); reject mismatch."""
    from .training_config import TrainingConfig
    from .adaptive_scaffold import AdaptiveScaffold
    path=Path(path).resolve()
    name=Path(config.run_dir).name
    expected=PARENTS.get(name)
    if (expected is None or config.envs!=4096 or config.seed!=int(name.rsplit('s',1)[-1])
        or config.skill_uphill_profile!=('scaffold-adaptive' if name.startswith('A-') else 'scaffold-control')
        or meta.get('run_name')!=name or meta.get('step')!=PARENT_STEP
        or (meta.get('source_provenance') or {}).get('git_commit')!=SOURCE
        or meta.get('robot_model_sha256')!=MODEL
        or path.parent.name!='checkpoints' or digest(path)!=expected['checkpoint']):
        raise ValueError("V5 exact parent identity mismatch")
    parent_cfg=path.parent.parent/'training_config.json'
    if digest(parent_cfg)!=expected['config']:
        raise ValueError("V5 exact parent config hash mismatch")
    matching_recipe(TrainingConfig.load(parent_cfg),config)
    state=meta.get('adaptive_scaffold_teacher')
    if name.startswith('A-'):
        return AdaptiveScaffold.from_state_dict(state,PARENT_STEP)
    if state is not None:
        raise ValueError("V5 ordinary control unexpectedly has scaffold teacher")
    return None


def is_registered_extension(config,meta):
    return (config.steps==TARGET and
            (meta.get('source_provenance') or {}).get('git_commit')==SOURCE and
            config.skill_uphill_profile in ('scaffold-control','scaffold-adaptive'))


def parent_exam_names(manifest):
    if manifest.get('id')=='ks150-live-skill-scaffold-v5':
        return tuple('parent-'+s for s in manifest['students'])
    return tuple('parent-s'+s for s in sorted({n.rsplit('-s',1)[-1] for n in manifest['students']})) if manifest['parent_step'] else ()
