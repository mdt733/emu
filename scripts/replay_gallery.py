"""Read-only recording gallery. No GPU, browser physics or actor loading."""
import hashlib,json
from pathlib import Path
import numpy as np

def load_clips(base):
    base=Path(base).resolve();clips=[];seen=set()
    # Restrict scanning to known study layout and retained recordings.
    for study in sorted(base.glob('*'),key=lambda p:p.stat().st_mtime_ns,reverse=True):
        if not study.is_dir() or study.is_symlink():continue
        paths=list((study/'discovery').glob('*/trajectories.json'))+list((study/'discovery').glob('historical/*/trajectories.json'))+list((study/'speeds').glob('*/replays/trajectories.json'))
        for mf in paths:
            if not mf.resolve().is_relative_to(base) or mf.stat().st_size>200000:continue
            try:manifest=json.loads(mf.read_text())
            except (OSError,ValueError):continue
            for seed in sorted({int(x['seed']) for x in manifest}):
                p=mf.parent/f'trajectories-{seed}.npz'
                if not p.is_file() or not p.resolve().is_relative_to(base) or p.stat().st_size>32*1024*1024:continue
                digest=hashlib.sha256(p.read_bytes()).hexdigest()
                if digest in seen:continue
                seen.add(digest)
                try:
                    with np.load(p,allow_pickle=False) as z:
                        keys=('world','knots','valid','post_qpos','foot_xyz','target_contact','torque_nm','root_vx','gravity_z','actual_wrench')
                        a={k:z[k] for k in keys}
                    for row in (x for x in manifest if int(x['seed'])==seed):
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
                            speed=float(row['vx_mps']),seed=seed,world=int(row['world']),held=bool(row['held_out']),
                            mode=row.get('kind','optimised command' if row['slot']>=2 else 'autonomous')+(' · success' if row.get('success') is True else ' · unsuccessful' if row.get('success') is False else ''),
                            path=str(p.relative_to(base)),sha=digest,frames=frames)
                        json.dumps(c,allow_nan=False);clips.append(c)
                        if len(clips)>=256:return clips
                except (OSError,ValueError,KeyError,IndexError,TypeError):continue
    return clips

def render_gallery(base):
    data=json.dumps(dict(clips=load_clips(base)),separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    html=Path(__file__).with_name('replay_gallery.html').read_text()
    return html.replace('__REPLAY_DATA__',data).encode()
