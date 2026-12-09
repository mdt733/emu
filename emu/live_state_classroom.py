"""Selection, mixing and qualification of live-state teaching examples."""
from collections import defaultdict
import numpy as np

def balanced_pool(records,worlds):
    if worlds<1:raise ValueError("Invalid classroom size")
    cells=defaultdict(list);seen=set()
    for r in records:
        k=(int(r["seed"]),int(r["world"]))
        if k in seen:raise ValueError("Duplicate capture source")
        seen.add(k);cells[(int(r["height_mm"]),float(r["vx_mps"]))].append(r)
    if len(records)<8 or len(cells)<4 or len({h for h,v in cells})<2:
        raise ValueError("Too little diverse validated material for useful live-state teaching")
    for values in cells.values():values.sort(key=lambda r:(-int(r.get("strict",0)),r["seed"],r["world"]))
    ordered=[]
    for i in range(max(map(len,cells.values()))):
        for k in sorted(cells):
            if i<len(cells[k]):ordered.append(cells[k][i])
    return [ordered[i%len(ordered)] for i in range(worlds)]

def fresh_mask(worlds,stage):
    if worlds%4 or not 0<=stage<4:raise ValueError("Invalid lesson")
    mask=np.ones(worlds,bool) if stage==3 else np.zeros(worlds,bool)
    if stage<3:mask[np.random.default_rng(71601+stage).permutation(worlds)[:worlds//4]]=True
    return mask

def teacher_gate(parent,fresh,reverse):
    if any(len(v)!=2 or not 0<=v[0]<=v[1] for v in (parent,fresh,reverse)) or len({v[1] for v in (parent,fresh,reverse)})!=1 or not parent[1]:
        raise ValueError("Unmatched autonomous exam")
    n=parent[1];gain=100*(reverse[0]-max(parent[0],fresh[0]))/n
    return dict(gain_over_best_control_pp=gain,qualified=gain>=5.,note="Five-point practical screen on matched fresh starts; repeat across training seeds before general-school integration.")
