"""Canonical array digest, ignoring checkpoint timestamps and file paths."""
import hashlib
import numpy as np

def tree_digest(jax,tree):
    leaves,structure=jax.tree_util.tree_flatten(tree)
    h=hashlib.sha256()
    h.update(str(structure).encode())
    for leaf in jax.device_get(leaves):
        a=np.ascontiguousarray(np.asarray(leaf))
        h.update(str((a.shape,a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()
