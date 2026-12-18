"""Frozen physical comparison. Deliberately independent of the learner's reward."""
from itertools import product

import numpy as np

from .gen2 import Cell

SEEDS = (84131, 84137, 84143, 84151)
HEIGHTS = (28, 40, 60, 80)


def trials():
    return [Cell(h, h, d, v, lift) for h, d, v, lift in
            product(HEIGHTS, (195, 265, 365, 485), (.275, .425), (12, 48))]


def score(trace, i, safe):
    """Require actual top contact on both feet, then continued forward travel.

    Count cumulative supported frames in each foot's first-tile contact history.
    No demand for double stance, specific cadence or consecutive foot contacts.
    """
    live = np.asarray(trace["live_before"][:, i], bool)
    xyz = trace["root_xyz"][live, i]
    heading = trace["heading_rad"][live, i]
    contact = trace["target_contact"][live, i].astype(bool)
    if not len(xyz) or not np.isfinite(xyz).all() or not np.isfinite(heading).all():
        raise ValueError("Invalid first-life state")
    support = contact.cumsum(axis=0)
    both = (support >= 2).all(axis=1)
    x = xyz[:, 0]
    forward = np.cos(heading) > 0.
    clean = ((trace["gravity_z"][live, i] >= .85) &
             (trace["bad_contact"][live, i] < .5))
    # After reaching 45 cm beyond the lip, walk another 75 mm in one second.
    # Requiring fresh support excludes tumbling or long unsupported flight.
    exits = np.flatnonzero(both & (x >= 1.45) & (np.abs(xyz[:, 1]-.5) <= .35))
    passed = False
    if safe and forward.all():
        for start in exits:
            stop = start + 50
            if stop >= len(x):
                break
            window = slice(start, stop+1)
            if (clean[window].all() and x[stop]-x[start] >= .075 and
                    np.mean(trace["support_proxy"][live, i][window] >= .5) >= .4 and
                    np.all(np.abs(xyz[window,1]-.5) <= .35)):
                passed = True
                break
    return dict(dynamic_pass=int(passed), supported_both=int(both.any()),
                turned=int(not forward.all()), before_edge=int(x.max()<1.),
                farthest_mm=round(1000*float(x.max()-1.)),
                right_samples=int(support[-1,0]), left_samples=int(support[-1,1]))


def compare(root, labels, comparison):
    import csv
    import io
    import zipfile

    families = dict(command=384, control=256, transition=256, slope=384, step=512, resilience=256)
    expected = set(product(SEEDS, range(2), trials()))
    data, results = {}, {}
    lines = ["## Continuous crossing", "",
             "Main uses H40. Learners use H40 with the longer springs. This compares complete systems.",
             "", "| System | Lip | Fell before lip | Survived short | Both supported | Old strict | Walked away |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for label in labels:
        folder = root/label
        with (folder/"challenge.csv").open() as f:
            rows = list(csv.DictReader(f))
        indexed = {(int(r["seed"]), int(r["rep"]), Cell(*(float(r[k]) for k in Cell._fields))):r
                   for r in rows}
        if set(indexed) != expected or len(rows) != len(expected):
            raise ValueError("Missing or duplicated challenge worlds")
        data[label] = indexed
        result = results[label] = {}
        for h in HEIGHTS:
            group = [r for (_, _, c), r in indexed.items() if c.physical_mm == h]
            counts = dict(fell_short=sum(int(r["fell_short"]) for r in group),
                          survived_short=sum(int(r["survived"]) * int(r["before_edge"]) for r in group))
            counts.update({k:sum(int(r[k]) for r in group) for k in
                           ("supported_both","safe_cross","dynamic_pass")})
            result[str(h)] = dict(n=len(group), **counts)
            lines.append(f"| {label} | {h} mm | " + " | ".join(f"{n}/{len(group)}" for n in counts.values())+" |")
        with zipfile.ZipFile(folder/"pulse.zip") as z:
            flat = [r for r in csv.DictReader(io.StringIO(z.read("worlds.csv").decode()))
                    if r["kind"]=="forward_heading"]
        if len(flat)!=64 or any(comparison[label][k][1]!=v for k,v in families.items()):
            raise ValueError("Incomplete broad exam")
        metres = sum(max(0.,float(r["best_forward_progress_m"])) for r in flat)
        effort = sum(float(r["positive_servo_shaft_work_j"]) for r in flat)
        result["work_per_m"] = effort/metres if metres>0 else None
        result["heading"] = sum(r["physical_mission_pass"]=="True" for r in flat)
        result["saturation"] = float(np.mean([float(r["saturation"]) for r in
            csv.DictReader((folder/"worlds.csv").read_text().splitlines())
            if not any(float(r[k]) for k in ("physical_mm","visual_mm","grade","kick"))]))
    lines += [""]
    for label in labels:
        r = results[label]
        lines += [f"{label} · heading {r['heading']}/64 · positive servo work per metre of peak progress "
                  f"{format(r['work_per_m'],'.2f') if r['work_per_m'] is not None else 'undefined'} J/m "
                  f"· flat torque saturation {r['saturation']:.1%}", ""]
    def contrast(reference, candidate):
        a,b = results[reference],results[candidate]
        def won(label,key):
            return int(data[label][key]["dynamic_pass"])
        hard = [k for k in expected if k[2].physical_mm>=40]
        delta = {k:won(candidate,k)-won(reference,k) for k in hard}
        blocks = [sum(d for k,d in delta.items() if k[0]==s) for s in SEEDS]
        tall = [sum(won(candidate,k) for k in hard if k[0]==s and k[2].physical_mm==80) for s in SEEDS]
        gains = {k:comparison[candidate][k][0]-comparison[reference][k][0] for k in families}
        gates = dict(hard_gain=sum(blocks)>=.10*len(hard), consistent=sum(v>0 for v in blocks)>=3,
                     easy_retained=b["28"]["dynamic_pass"]-a["28"]["dynamic_pass"]>=-.05*128,
                     broad_gain=sum(gains.values())>0,
                     heading=b["heading"]-a["heading"]>=-.05*64,
                     effort=None not in (a["work_per_m"],b["work_per_m"]) and b["work_per_m"]<=1.15*a["work_per_m"],
                     saturation=b["saturation"]<=a["saturation"]+.05)
        gates.update({k:gains[k]>=-.03*n for k,n in families.items() if k!="step"})
        decision = "Benchmark win" if all(gates.values()) else "Improvement unproven"
        target = min(tall)>0 and sum(tall)>=64
        return dict(gates=gates, decision=decision, target80=target, net_per_seed=blocks,
                    passes80=tall, broad_delta=sum(gains.values()), family_delta=gains,
                    wins=list(delta.values()).count(1), losses=list(delta.values()).count(-1))

    if "student" in data:
        d=contrast("champion","student")
        results.update(d)
        decision,target,tall,blocks,gates=(d[k] for k in ("decision","target80","passes80","net_per_seed","gates"))
        lines += [f"**{decision}** · 80 mm target met = {target}. Passes per 32 trials by seed {tall}.", "",
                  f"40–80 mm paired wins {d['wins']}, losses {d['losses']}. "
                  f"Net crossings by seed {blocks}.", "",
                  "Failed checks — "+(", ".join(k for k,v in gates.items() if not v) or "none"), ""]
    if any(name.startswith("base-") for name in labels):
        from .paired_school import SEEDS as training_seeds
        headline=["## School results","",
                  "| Learner | Broad /2048 | Hard /384 | 80 mm /128 | Checks missed vs main |",
                  "|---|---:|---:|---:|---|"]
        contrasts={}
        # Prior run used the same exam, seed, world count, physics and budget.
        # It is a historical reference. The two live forks isolate late replay.
        prior=dict(broad=1430,hard=19,slope=179,recovery=247)
        for label in labels:
            r=results[label]
            broad=sum(comparison[label][k][0] for k in families)
            hard=sum(r[str(h)]["dynamic_pass"] for h in HEIGHTS[1:])
            missed="—"
            if label!="champion":
                d=contrast("champion",label)
                contrasts[label]=d
                missed=", ".join(k for k,v in d["gates"].items() if not v) or "none"
            headline.append(f"| {label} | {broad} | {hard} | {r['80']['dynamic_pass']} | {missed} |")
        headline+=["","### Effect of adding demonstrations at equal training age",""]
        base=results.get("base-735")
        if base:
            pulse=comparison["base-735"]
            changes=dict(broad=sum(pulse[k][0] for k in families)-prior["broad"],
                         hard=sum(base[str(h)]["dynamic_pass"] for h in HEIGHTS[1:])-prior["hard"],
                         slope=pulse["slope"][0]-prior["slope"],recovery=pulse["resilience"][0]-prior["recovery"])
            results["vs_previous_gen2_735"]=changes
            headline[2:2]=["At 120M, base-735 versus the previous Gen2 seed 735 (0c9f64c2), change in passes · "
                           + " · ".join(f"{k} {v:+d}" for k,v in changes.items()), ""]
        pairs={}
        for seed in training_seeds:
            control,treatment=f"solo-{seed}",f"demo-{seed}"
            if control in data and treatment in data:
                d=contrast(control,treatment)
                pairs[str(seed)]=d
                headline+=[f"Seed {seed} · {d['wins']} hard wins, {d['losses']} losses · "
                           f"{d['broad_delta']:+d} broad passes · net hard gains by exam seed {d['net_per_seed']}", ""]
        results.update(versus_main=contrasts,replay_pairs=pairs)
        if len(pairs)==len(training_seeds):
            for arm in ("solo","demo"):
                outcomes=[contrasts[f"{arm}-{s}"] for s in training_seeds]
                wins=sum(all(d["gates"].values()) for d in outcomes)
                tall=sum(d["target80"] for d in outcomes)
                results[arm+"_replicated"]=wins==len(outcomes)
                headline+=[f"{arm} · {wins}/{len(outcomes)} learners passed all main checks · "
                           f"{tall}/{len(outcomes)} met the separate 80 mm target.", ""]
            better=all(d["wins"]>d["losses"] and d["broad_delta"]>=0 for d in pairs.values())
            results["replay_direction_repeated"]=better
            headline+=["Hard gains with no broad loss repeated in both pairs." if better else
                       "Hard gains with no broad loss did not repeat in both pairs.", ""]
        else:
            headline+=["Incomplete cohort. No school conclusion yet.", ""]
        lines=headline+lines
    return results, lines
