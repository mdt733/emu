"""Gen2 lessons and paired physical/visual interventions. No trainer imports."""
from itertools import product
from typing import NamedTuple


class Cell(NamedTuple):
    physical_mm: int
    visual_mm: int
    approach_mm: int
    speed: float
    lift_mm: int
    grade: int = 0
    kick: float = 0.


def panel():
    """64 conditions. Two paired replicates in every 128-world launch."""
    cells = [Cell(h, v, d, s, 12)
             for d, s in product((220, 470), (.25, .45))
             for h, v in ([(0, 0)] + [(a, b) for k in (32, 40, 100)
                                      for a, b in ((k, k), (0, k), (k, 0))])]
    cells += [Cell(h, h, 470, .45, lift)
              for h, lift in product((24, 28, 32, 40, 48, 60, 80, 100), (36, 60))]
    cells += [Cell(0, 0, 220, .25, 12, grade=g) for g in (-10, -5, 5, 10)]
    cells += [Cell(0, 0, 220, 0., 12, kick=k) for k in (-.4, -.2, .2, .4)]
    return cells


def lesson(xp, draws, academy, control):
    """Independent draws avoid teaching the student that lift or speed encodes height.

    Every Academy episode has a single physical destination.
    The remaining lessons span easy, transfer, and stretch examples concurrently.
    """
    # Separately learn to balance with a strong depth discontinuity in view.
    # These are CONTROL births, never credited as Academy ascents.
    balance = control & (draws[:, 0] < .20)
    active = academy | balance

    def pick(i, values):
        return xp.asarray(values, dtype=xp.float32)[(draws[:, i]*len(values)).astype(xp.int32)]

    height = pick(1, (8, 16, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80)) / 1000
    distance = .18 + .31 * draws[:, 2]
    speed = pick(3, (.25, .30, .35, .40, .45, .50))
    lift = pick(4, (.012, .036, .060))
    height = xp.where(balance, .032 + .048*draws[:, 1], height)
    distance = xp.where(balance, .18 + .08*draws[:, 2], distance)
    return active, height, distance, xp.where(balance, 0., speed), lift


def draw_lesson(jax, xp, keys, academy, control, ceiling, age):
    draws = jax.vmap(lambda k: jax.random.uniform(jax.random.fold_in(k, 62001), (5,)))(keys)
    active, height, distance, speed, lift = lesson(xp, draws, academy, control)
    # Scale the whole distribution as the school matures. Keep 1/8 of
    # ascents at full difficulty so the learner sees tall edges throughout.
    scaled = height * xp.clip(ceiling/.080, .35, 1.)
    height = xp.where(academy & (draws[:, 0] >= .125), scaled, height)
    # Rehearse the original 22 cm start and 12 mm command on a minority
    # of births. Preserve random initial balance and phase. Retire by 90M.
    share = .25*xp.clip((90.-age)/30.,0.,1.)
    match = academy & (draws[:,0]>=.125) & (draws[:,0]<.125+share)
    cases=xp.asarray(((.040,.10),(.040,.16),(.040,.25),(.048,.10),(.048,.16),
                      (.048,.25),(.060,.25),(.080,.16),(.080,.25)))
    h,v=cases[(draws[:,1]*len(cases)).astype(xp.int32)].T
    return (active, xp.where(match,h,height), xp.where(match,.22,distance),
            xp.where(match,v,speed), xp.where(match,.012,lift))


def shadow_positions(xp, positions, ids, delta):
    """Translate only virtual terrain on the far side of x=1, including recycled slots."""
    ids = xp.asarray(ids)
    return positions.at[:, ids, 2].add(xp.where(positions[:, ids, 0] >= 1., delta[:, None], 0.))


def crossing(xp, *, x0, x1, old_feet, feet, edge, y_error, heading, up,
             bad, contacts, counts, streak, speed, failed):
    """One finite crossing. Distances in world coordinates, no prescribed step cycle.

    Pay changes in a bounded potential, including negative changes on retreat.
    A foot earns its landing once, on its third supported sample. A successful
    exit requires fresh support, a forward-facing body and sustained travel.
    """
    def potential(x, foot_x):
        # Give both legs a gradient while the body is waiting for weight transfer.
        stride = xp.clip(foot_x-edge[:, None], -.12, .12).sum(axis=1)
        return 100*xp.clip(x-edge, -.50, .55) + 45*stride

    dx = x1-x0
    pose = (xp.abs(heading)<.60) & (up>.82) & (bad<.5) & ~failed
    next_counts = xp.minimum(3, counts + (contacts & pose[:, None]).astype(xp.int32))
    landed = (next_counts>=3) & (counts<3)
    both = xp.all(next_counts>=3, axis=1)
    exit_zone = both & pose & (x1>=edge+.32) & (xp.abs(y_error)<.32)
    next_streak = xp.where(exit_zone, streak+1, 0)
    finish = (next_streak>=10) & xp.any(contacts, axis=1) & (dx>0.)
    gain = potential(x1, feet)-potential(x0, old_feet)
    # An unsafe gain cannot pay. Always charge retreats. Overspeed and lane
    # departure cost points, while a brief pause to load the other leg is cheap.
    gain = xp.where(pose, gain, xp.minimum(gain, 0.))
    cost = (.04 + .25*xp.minimum(1., (heading/.50)**2)
            + .12*xp.minimum(1., (y_error/.30)**2)
            + .35*xp.clip((dx/.02-speed-.20)/.3, 0., 1.))
    reward = gain-cost+5.*landed.sum(axis=1)+18.*finish
    return xp.where(failed, -22., reward), next_counts, next_streak, finish


def demonstrations(path):
    """Find real trajectory boundaries by exact overlap of consecutive histories."""
    import numpy as np
    from .school import HISTORICAL_DEMO, HISTORICAL_ROWS, sha, load_memory
    if sha(path) != HISTORICAL_DEMO:
        raise ValueError("Unexpected Gen2 climbing demonstrations")
    obs, action = load_memory(path)
    cuts = np.flatnonzero(np.any(obs[:-1,90:] != obs[1:,:270],axis=1))+1
    bounds = np.r_[0,cuts,len(obs)]
    if len(obs)!=HISTORICAL_ROWS or len(cuts)!=63 or np.min(np.diff(bounds))<2:
        raise ValueError("Expected 64 continuous climbing sequences")
    # Contact offsets were checked against the original V2 target_contact
    # arrays. Guard against mixing different windows or reordered traces.
    from pathlib import Path
    import csv
    with (Path(__file__).resolve().parents[1]/"research/gen2/contacts.csv").open() as f:
        windows=np.array([[int(r[k]) for k in ("start","lead","transfer","end")]
                          for r in csv.DictReader(f)],np.int32)
    if (windows.shape!=(64,4) or not np.array_equal(windows[:,0],bounds[:-1])
            or not np.array_equal(windows[:,3],bounds[1:])
            or np.any(np.diff(windows,axis=1)<=0)):
        raise ValueError("Contact windows disagree with saved observations")
    return obs, action, windows


def lesson_sample(xp, ids, bounds, age):
    """Age in millions of steps. Sample trajectories equally, regardless of length."""
    trajectory = ids % 64
    start, lead, transfer, end = bounds[trajectory].T
    # Work backwards from bilateral support. Then retain an equal mix of
    # preparation, transfer, departure and full-window samples.
    lane = (ids//64)%4
    phase = xp.where(age<35.,2,xp.where(age<50.,1+lane%2,lane))
    lo = xp.where(phase==2,transfer,xp.where(phase==1,lead,start))
    hi = xp.where(phase==0,lead,xp.where(phase==1,transfer,end))
    u = (((ids//256)*197)%512 + .5)/512.
    idx = lo+(u*(hi-lo)).astype(xp.int32)
    weight = .30*xp.clip((age-20.)/5.,0.,1.)*xp.clip((100.-age)/35.,0.,1.)
    return idx, xp.full_like(u,weight)


def support_force(xp, assigned, age, frame, x, vx, command, weight):
    """Brief, spatially bounded help while the six motors remain under policy control."""
    from .scaffold_school import lesson_force
    gain = xp.clip((80.-age)/35.,0.,1.)
    return lesson_force(xp, xp.where(assigned,6,-1),frame,vx,command,
                        gain,weight,forward_gain=gain,position_x=x)


def lesson_evidence(folder, step, metrics, loss):
    """One row per update, keyed by end step for deterministic checkpoint replay."""
    import csv
    import numpy as np
    coached = metrics['gen2_coached']>.5
    force = metrics['gen2_aid_bw']
    if (not np.isfinite(force).all() or np.any(force[~coached]) or
            force.max()>.539 or not np.isfinite(loss)):
        raise RuntimeError("Invalid assistance or demonstration loss")
    ended = metrics['academy_episode_attempt']>.5
    success = metrics['academy_finish_new']>.5
    row = dict(step=step, imitation_loss=float(loss), force_frames=int((force>0).sum()),
               max_force_bw=float(force.max()))
    for name, mask in (("coached",coached),("solo",~coached)):
        row[name+"_attempts"]=int((ended & mask).sum())
        row[name+"_finishes"]=int((success & mask).sum())
    path=folder/"lessons.csv"
    with path.open("a", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(row))
        if not f.tell():
            writer.writeheader()
        writer.writerow(row)
