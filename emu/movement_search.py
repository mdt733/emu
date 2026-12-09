"""Pure movement-search math, independent of actor and physics."""
import numpy as np
HEIGHTS_MM=(32,40,48,60,80,100)
SPEEDS=(.10,.16,.25)
GROUPS=tuple((h,v) for h in HEIGHTS_MM for v in SPEEDS)
KNOTS=9
KNOT_INTERVAL=20
BOUND=.45
SEARCH_ROUNDS=12
CANDIDATES=64
VALIDATION_SEEDS=(70131,70132,70133,70134)
DISCOVERY_SEED=70101

def residual_at(xp,knots,i):
    k=xp.minimum(i//KNOT_INTERVAL,KNOTS-2)
    frac=xp.clip((i-k*KNOT_INTERVAL)/KNOT_INTERVAL,0.,1.)
    return xp.where(i<(KNOTS-1)*KNOT_INTERVAL,
                    (1-frac)*knots[:,k,:]+frac*knots[:,k+1,:],0.)

def score(result,knots):
    alive=np.asarray(result['survived'],float)
    near=np.asarray(result['lab_near_traversal'],float)
    bilateral=np.asarray(result['both_feet_top_five'],float)
    lead=np.asarray(result['lead_foot_top'],float)
    traversed=np.asarray(result['traversed_5frame'],float)
    return (100*alive*near+30*alive*traversed+12*bilateral+4*lead+
            2*alive+np.clip(result['best_forward_progress_m'],0.,1.5)
            -.2*np.mean(np.square(knots),axis=(1,2)))

def population(rng,mean,std,elite=None):
    shape=(mean.shape[0],CANDIDATES,KNOTS,6)
    a=np.clip(mean[:,None]+std[:,None]*rng.standard_normal(shape),-BOUND,BOUND).astype(np.float32)
    a[:,:,0]=0.;a[:,:,-1]=0.
    a[:,0]=0.
    if elite is not None:a[:,1:1+elite.shape[1]]=elite
    return a

def refine(a,s):
    idx=np.argsort(s,axis=1)[:,-8:][:,::-1]
    if a.ndim!=4 or s.shape!=a.shape[:2] or a.shape[1]<8:
        raise ValueError('Invalid movement search population/score dimensions')
    elite=a[np.arange(a.shape[0])[:,None],idx]
    return elite.mean(1),np.maximum(elite.std(1),.075),elite[:,:4].copy()


def weighted_replay_loss(xp,pred,target,weight):
    return xp.mean(weight*xp.mean(xp.square(pred-target),axis=-1))
