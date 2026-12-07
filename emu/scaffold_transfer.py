"""V6 transfer classroom: exact lip, mixed nominal/varied birth poses."""
import numpy as np

CONTRACT=dict(nominal_share=.5,approach_m=[.18,.22,.28],
              lateral_offset_m=[-.08,0.,.08],heading_deg=[-6.,0.,6.],
              nonnominal_variants=26,phase="existing uniform phase",
              speed="existing .10/.16/.25 m/s")


def assign_variant(xp,ids,draw,choice):
    return xp.where((ids>=6)&(ids<12),xp.where(draw<.5,0,choice),-1).astype(xp.int32)


def variant_geometry(xp,variant,approaches=tuple(CONTRACT['approach_m'])):
    v=xp.maximum(variant,0)
    index=xp.where(v==0,13,xp.where(v<=13,v-1,v))
    distance=xp.asarray(approaches,dtype=xp.float32)[index//9]
    offset=xp.asarray(CONTRACT['lateral_offset_m'],dtype=xp.float32)[index//3%3]
    yaw=xp.asarray(CONTRACT['heading_deg'],dtype=xp.float32)[index%3]
    return distance,offset,yaw


def audit_variant(metrics,ids,done,age,previous,approaches=tuple(CONTRACT['approach_m'])):
    v=np.asarray(metrics['skill_transfer_birth_variant'])
    practice=(ids>=6)&(ids<12)
    if (v.shape!=done.shape or not np.isfinite(v).all() or np.any(v!=np.floor(v))
            or np.any(v[~practice]!=-1) or np.any((v[practice]<0)|(v[practice]>26))):
        raise ValueError('Invalid transfer birth identity')
    if np.any(v[1:][~done[:-1]]!=v[:-1][~done[:-1]]):
        raise ValueError('Transfer variant changed during life')
    if previous is not None and np.any(v[0][~previous[1]]!=previous[0][~previous[1]]):
        raise ValueError('Transfer variant changed across rollouts')
    birth=practice&(age==0)
    d,y,yaw=variant_geometry(np,v[birth].astype(int),approaches)
    x=np.asarray(metrics['skill_scaffold_pre_x'])[birth]
    actual_y=np.asarray(metrics['skill_transfer_pre_y'])[birth]
    qw=np.asarray(metrics['skill_transfer_pre_qw'])[birth]
    qz=np.asarray(metrics['skill_transfer_pre_qz'])[birth]
    # Uphill task has zero resilience tilt; world yaw is exact at birth.
    actual_yaw=np.rad2deg(2*np.arctan2(qz,qw))
    if (not np.allclose(x,1-d,atol=1e-5,rtol=0)
            or not np.allclose(actual_y,.5+y,atol=1e-5,rtol=0)
            or not np.allclose(actual_yaw,yaw,atol=.01,rtol=0)):
        raise ValueError('Transfer birth geometry differs from assignment')
    return v.astype(np.int32)


def migrate_teacher(teacher):
    """Preserve learned doses and repair history, but require fresh mixed-distribution evidence."""
    for row in teacher.table:row[2]+=1
    teacher.pending=[{} for _ in range(6)]
    teacher.confirm=[{} for _ in range(6)]
    teacher.regressions=[0]*6
    return teacher


def audit_reset_geometry(ids, variant, qpos):
    """Audit actual reset state for reference and transfer-practice worlds."""
    ids, variant, qpos = map(np.asarray, (ids, variant, qpos))
    if ids.ndim != 1 or variant.shape != ids.shape or qpos.ndim != 2 or qpos.shape[0] != ids.size or qpos.shape[1] < 7:
        raise ValueError('Invalid transfer reset shapes')
    reference=(ids>=0)&(ids<6)
    practice=(ids>=6)&(ids<12)
    if not reference.any() or not practice.any():
        raise ValueError('Missing transfer reset cohorts')
    metrics=dict(skill_transfer_birth_variant=variant[None,:],
                 skill_scaffold_pre_x=qpos[None,:,0],
                 skill_transfer_pre_y=qpos[None,:,1],
                 skill_transfer_pre_qw=qpos[None,:,3],
                 skill_transfer_pre_qz=qpos[None,:,6])
    audit_variant(metrics,ids[None,:],np.zeros((1,ids.size),dtype=bool),
                  np.zeros((1,ids.size)),None)
    if not np.allclose(qpos[reference,:2],[.78,.5],atol=1e-6,rtol=0):
        raise ValueError('Fixed reference birth geometry changed')
    seen=set(variant[practice].astype(int).tolist())
    if 0 not in seen or len(seen)<2:
        raise ValueError('Missing nominal or varied transfer reset births')
    return sorted(seen)
