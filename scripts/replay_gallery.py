"""Read-only recording gallery. No GPU, browser physics or actor loading."""
import hashlib,json
from pathlib import Path
import numpy as np

def load_clips(base,*,study_name=None,actor=None,height=None,speed=None):
    base=Path(base).resolve();clips=[];seen=set()
    if not base.is_dir():return clips
    # Restrict scanning to known study layout and retained recordings.
    for study in sorted(base.glob('*'),key=lambda p:(p.name.startswith('climbing-momentum-v1-'),p.stat().st_mtime_ns),reverse=True):
        if not study.is_dir() or study.is_symlink() or (study_name is not None and study.name!=study_name):continue
        paths=list((study/'transfer-replays').glob('*/trajectories.json'))+list((study/'transfer-development').glob('*/*/trajectories.json'))+list((study/'discovery').glob('*/trajectories.json'))+list((study/'discovery').glob('historical/*/trajectories.json'))+list((study/'speeds').glob('*/replays/trajectories.json'))+list((study/'speeds').glob('*/replays/batch-*/trajectories.json'))
        if study.name.startswith('climbing-momentum-v1-'):
            paths=[p for n in ('school-180M','school-260M','B-s9501','B-s9502')
                   if (p:=study/n/'trajectories.json').is_file()]+paths
        for mf in paths:
            if any('.interrupted-' in part for part in mf.relative_to(study).parts):continue
            source_actor=mf.parent.parent.parent.name if mf.parent.name.startswith('batch-') and mf.parent.parent.name=='replays' else mf.parent.parent.name if mf.parent.parent.parent.name=='transfer-development' else mf.parent.name
            if actor is not None and source_actor!=actor:continue
            if not mf.resolve().is_relative_to(base) or mf.stat().st_size>200000:continue
            try:manifest=json.loads(mf.read_text())
            except (OSError,ValueError):continue
            momentum=study.name.startswith('climbing-momentum-v1-') and mf.parent.parent==study
            manifest=[x for x in manifest if (height is None or x['height_mm']==height) and (speed is None or x['vx_mps']==speed)]
            groups=sorted({(int(x['seed']),int(x.get('batch',-1))) for x in manifest})
            for seed,batch in groups:
                p=mf.parent/(f'traces-{batch}-{seed}.npz' if momentum else f'trajectories-{seed}.npz')
                if not p.is_file() or not p.resolve().is_relative_to(base) or p.stat().st_size>32*1024*1024:continue
                digest=hashlib.sha256(p.read_bytes()).hexdigest()
                if digest in seen:continue
                seen.add(digest)
                try:
                    with np.load(p,allow_pickle=False) as z:
                        keys=('world','valid','foot_xyz','target_contact','torque_nm','root_vx','gravity_z','actual_wrench')
                        a={k:z[k] for k in keys}
                        if 'post_qpos' in z:a['post_qpos']=z['post_qpos']
                        elif momentum:
                            # Earlier momentum revision omitted full pose but retained measured torso, joints and shins.
                            j=z['joint_rad'];s=z['shin_rad']
                            a['post_qpos']=np.concatenate((z['root_xyz'],z['root_quat'],j[...,:3],s[...,:1],j[...,3:],s[...,1:2]),axis=-1)
                        else:continue
                        a['knots']=np.zeros((len(a['world']),9,6),np.float32) if momentum else z['knots']
                    for row in (x for x in manifest if int(x['seed'])==seed and int(x.get('batch',-1))==batch):
                        i=int(np.flatnonzero(a['world']==row['world']).item())
                        valid=a['valid'][:,i].astype(bool)
                        n=int(np.flatnonzero(~valid)[0]) if not valid.all() else len(valid)
                        if not 0<n<=350:continue
                        knots=a['knots'][i];frames=[]
                        for j in range(n):
                            k=min(j//20,7);frac=min(1,(j-20*k)/20)
                            res=float(np.max(np.abs((1-frac)*knots[k]+frac*knots[k+1]))) if j<160 else 0.
                            def arr(key):return np.round(a[key][j,i].astype(float),5).tolist()
                            frames.append(dict(q=arr('post_qpos'),feet=arr('foot_xyz'),contact=a['target_contact'][j,i].astype(int).tolist(),
                                torque=arr('torque_nm'),vx=round(float(a['root_vx'][j,i]),5),gz=round(float(a['gravity_z'][j,i]),5),
                                force=round(float(np.linalg.norm(a['actual_wrench'][j,i,:3])),5),residual=round(res,5)))
                        c=dict(id=str(len(clips)),source=study.name+'/'+str(mf.parent.relative_to(study)),height=int(row['height_mm']),
                            speed=float(row['vx_mps']),seed=seed,world=int(row['world']),held=bool(row.get('held_out',momentum)),
                            mode=row.get('kind','optimised command' if row.get('slot',0)>=2 else 'autonomous')+(' · success' if row.get('success') is True else ' · unsuccessful' if row.get('success') is False else ''),
                            path=str(p.relative_to(base)),sha=digest,frames=frames)
                        json.dumps(c,allow_nan=False);clips.append(c)
                        if len(clips)>=(512 if momentum else 256):return clips
                except (OSError,ValueError,KeyError,IndexError,TypeError):continue
    return clips

def render_gallery(base,**filters):
    data=json.dumps(dict(clips=load_clips(base,**filters)),separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    html=Path(__file__).with_name('replay_gallery.html').read_text()
    return html.replace('__REPLAY_DATA__',data).encode()
