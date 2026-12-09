"""Registered V5 -> V6 paired adaptive continuation. Parent bytes immutable."""
from dataclasses import asdict
from pathlib import Path
import hashlib

SOURCE="95a8c91a5a8c0f8421438e41a489579e4644eaba"
STUDY="ks150-live-skill-scaffold-v5-95a8c91a5a8c"
PARENT_RESULT="results-live-skill-scaffold-v5.zip"
MODEL="21b5856b7a248e5d5b988e2735255d57ec79bae1a7cab0bcb72f481bfc36f470"
PARENT_STEP=203948032
BATCH=4096*32
MIDPOINT=PARENT_STEP+160*BATCH
TARGET=PARENT_STEP+320*BATCH
MILESTONES=(MIDPOINT,)
RESULT="results-live-skill-scaffold-v6.zip"
ANCESTORS={
    "A-s9501":dict(checkpoint="721862314a4d78109a52ef34a09d85651402046ad17894fa89869b6ee9a88aef",actor="8b002a185e49efeed3921dc365daecf78417527d6cebf6199965d6548dfd7470",config="09622aa61435ce49e3c92d2db063643a27c0e777f1e2ceea1011b20e156ccda4"),
    "A-s9502":dict(checkpoint="9c89e760172105499bc38596b2344051526b79582b34bc33ba3119b5d44178a6",actor="e808cd6291ffcf8100e9262cb0b798d25e116bde4af7596909069b696d6de46e",config="12f7e2f06d7d7062aa063516454eb635da68b8c9911cea4095c2d6dafedde738"),
}

def parent_name(name):
    if name not in ("A-s9501","B-s9501","A-s9502","B-s9502"):
        raise ValueError("Unknown V6 student")
    return "A"+name[1:]

PARENTS={a+"-s"+s:dict(ANCESTORS["A-s"+s]) for s in ("9501","9502") for a in ("A","B")}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()


def matching_recipe(parent,child):
    old,new=asdict(parent),asdict(child)
    if old['steps']!=PARENT_STEP or new['steps']!=TARGET:
        raise ValueError("V6 parent/target age mismatch")
    name=Path(child.run_dir).name
    parent_name(name)
    if old['skill_uphill_profile']!='scaffold-adaptive' or new['skill_uphill_profile']!=('scaffold-transfer' if name.startswith('B-') else 'scaffold-adaptive'):
        raise ValueError("V6 profile mismatch")
    for k in ('steps','run_dir','device','resume','skill_uphill_profile'):
        old.pop(k);new.pop(k)
    if old!=new:
        raise ValueError("V6 may not change other learning recipe fields: "+str({k:(old[k],new[k]) for k in old if old[k]!=new[k]}))


def validate_parent(config,path,meta):
    from .outcome_school import is_parent as is_outcome,validate_parent as validate_outcome
    if is_outcome(config,meta):return validate_outcome(config,path,meta)
    from .frontier_school import is_parent as is_frontier,validate_parent as validate_frontier
    if is_frontier(config,meta):return validate_frontier(config,path,meta)
    from .cold_learning import is_shared_parent,validate_shared_parent
    if is_shared_parent(config,meta):return validate_shared_parent(config,path,meta)
    from .skill_retention import is_parent as is_retention,validate_parent as validate_retention
    if is_retention(config,meta):return validate_retention(config,path,meta)
    from .momentum_school import is_parent as is_momentum,validate_parent as validate_momentum
    if is_momentum(config,meta):return validate_momentum(config,path,meta)
    from scripts.specialist_lab_contract import is_lab_parent as is_specialist,validate_lab_parent as validate_specialist
    if is_specialist(config,meta):return validate_specialist(config,path,meta)
    from scripts.movement_lab_contract import is_lab_parent,validate_lab_parent
    if is_lab_parent(config,meta):return validate_lab_parent(config,path,meta)
    from .training_config import TrainingConfig
    from .adaptive_scaffold import AdaptiveScaffold
    from .scaffold_transfer import migrate_teacher
    path=Path(path).resolve()
    name=Path(config.run_dir).name
    expected=PARENTS.get(name)
    if (expected is None or config.envs!=4096 or config.seed!=int(name.rsplit('s',1)[-1])
        or config.skill_uphill_profile!=('scaffold-transfer' if name.startswith('B-') else 'scaffold-adaptive')
        or meta.get('run_name')!=parent_name(name) or meta.get('step')!=PARENT_STEP
        or (meta.get('source_provenance') or {}).get('git_commit')!=SOURCE
        or meta.get('robot_model_sha256')!=MODEL
        or path.parent.name!='checkpoints' or digest(path)!=expected['checkpoint']):
        raise ValueError("V6 exact parent identity mismatch")
    parent_cfg=path.parent.parent/'training_config.json'
    if digest(parent_cfg)!=expected['config']:
        raise ValueError("V6 exact parent config hash mismatch")
    matching_recipe(TrainingConfig.load(parent_cfg),config)
    teacher=AdaptiveScaffold.from_state_dict(meta.get('adaptive_scaffold_teacher'),PARENT_STEP)
    return migrate_teacher(teacher) if name.startswith('B-') else teacher


def is_registered_extension(config,meta):
    from .outcome_school import is_parent as is_outcome
    if is_outcome(config,meta):return True
    from .frontier_school import is_parent as is_frontier
    if is_frontier(config,meta):return True
    from .cold_learning import is_shared_parent
    if is_shared_parent(config,meta):return True
    from .skill_retention import is_parent as is_retention
    if is_retention(config,meta):return True
    from .momentum_school import is_parent as is_momentum
    if is_momentum(config,meta):return True
    from scripts.specialist_lab_contract import is_lab_parent as is_specialist
    from scripts.movement_lab_contract import is_lab_parent
    if is_specialist(config,meta) or is_lab_parent(config,meta):return True
    return (config.steps==TARGET and
            (meta.get('source_provenance') or {}).get('git_commit')==SOURCE and
            config.skill_uphill_profile in ('scaffold-adaptive','scaffold-transfer'))


def parent_exam_names(manifest):
    if manifest.get('id') in ('ks150-live-skill-scaffold-v5','ks150-live-skill-scaffold-v6'):
        return tuple('parent-'+s for s in manifest['students'])
    return tuple('parent-s'+s for s in sorted({n.rsplit('-s',1)[-1] for n in manifest['students']})) if manifest['parent_step'] else ()
