"""Array-only, stage-boundary specialist restart; reconstruct MJX banks separately."""
import json,os,time
from pathlib import Path

def preserve_partial(path):
    path=Path(path)
    if path.exists():
        os.replace(path,path.with_name(path.name+f".interrupted-{time.time_ns()}"))

def save_stage(folder,state,identity,completed):
    import jax,numpy as np
    if not 1<=completed<=len(identity["stages"]):raise ValueError("Invalid stage checkpoint index")
    leaves,tree=jax.tree_util.tree_flatten((state.params,state.opt_state,state.key))
    arrays=[np.asarray(x) for x in jax.device_get(leaves)]
    if not all(np.issubdtype(x.dtype,np.number) and np.isfinite(x).all() for x in arrays):raise RuntimeError("Nonfinite checkpoint")
    path=Path(folder)/f"stage-{completed}.npz";tmp=path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f,meta=np.asarray(json.dumps(dict(identity=identity,completed=completed))),**{f"a{i}":a for i,a in enumerate(arrays)})
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def restore_stage(folder,initial,identity):
    import jax,numpy as np
    paths=sorted(Path(folder).glob("stage-*.npz"),key=lambda p:int(p.stem.split("-")[-1]))
    if not paths:return initial,0
    if [int(p.stem.split("-")[-1]) for p in paths]!=list(range(1,len(paths)+1)) or len(paths)>len(identity["stages"]):
        raise RuntimeError("Missing or unexpected stage checkpoint")
    path=paths[-1];completed=len(paths)
    template,tree=jax.tree_util.tree_flatten((initial.params,initial.opt_state,initial.key))
    with np.load(path,allow_pickle=False) as z:
        if json.loads(z["meta"].item())!=dict(identity=identity,completed=completed):raise RuntimeError("Stage checkpoint identity mismatch")
        if set(z.files)!={"meta",*(f"a{i}" for i in range(len(template)))}:raise RuntimeError("Checkpoint tree differs")
        leaves=[]
        for i,t in enumerate(template):
            a=z[f"a{i}"]
            if a.shape!=t.shape or a.dtype!=t.dtype or not np.isfinite(a).all():raise RuntimeError("Checkpoint array differs")
            leaves.append(jax.device_put(a))
    params,opt,key=jax.tree_util.tree_unflatten(tree,leaves)
    return initial._replace(params=params,opt_state=opt,key=key),completed
