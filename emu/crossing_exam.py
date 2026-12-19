"""Frozen physical comparison. Deliberately independent of the learner's reward."""
from itertools import product

import numpy as np

from .gen2 import Cell

SEEDS = (90313, 90329, 90347, 90359)
HEIGHTS = (28, 40, 60, 80)


def trials():
    return [Cell(h, h, d, v, lift) for h, d, v, lift in
            product(HEIGHTS, (210, 305, 385, 475), (.275, .425), (12, 48))]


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
    exits = np.flatnonzero(both & (x >= 1.45))
    physical = False
    passed = False
    if safe and forward.all():
        for start in exits:
            stop = start + 50
            if stop >= len(x):
                break
            window = slice(start, stop+1)
            if (clean[window].all() and x[stop]-x[start] >= .075 and
                    np.mean(trace["support_proxy"][live, i][window] >= .5) >= .4):
                physical = True
                if np.all(np.abs(xyz[window,1]-.5) <= .35):
                    passed = True
                    break
    return dict(physical_pass=int(physical), lateral_peak_m=float(np.abs(xyz[:,1]-.5).max()),
                dynamic_pass=int(passed), supported_both=int(both.any()),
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
             "", "| System | Lip | Fell before lip | Survived short | Both supported | Old strict | Physical | In lane |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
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
                           ("supported_both","safe_cross","physical_pass","dynamic_pass")})
            completed = [r for r in group if int(r["physical_pass"])]
            if any(int(r["dynamic_pass"])>int(r["physical_pass"]) for r in group):
                raise ValueError("In-lane success requires physical success")
            def mean(key):
                return float(np.mean([float(r[key]) for r in completed])) if completed else None
            result[str(h)] = dict(n=len(group), **counts, mean_peak_drift_m=mean("lateral_peak_m"),
                                  mean_work_j=mean("work_j"),mean_speed_error=mean("speed_mae_mps"))
            lines.append(f"| {label} | {h} mm | " + " | ".join(f"{n}/{len(group)}" for n in counts.values())+" |")
        with zipfile.ZipFile(folder/"pulse.zip") as z:
            pulse = list(csv.DictReader(io.StringIO(z.read("worlds.csv").decode())))
        flat = [r for r in pulse if r["kind"]=="forward_heading"]
        result["audit"] = {}
        for family in ("slope","step"):
            group = [r for r in pulse if r["specialty"]==family]
            if len(group)!=families[family]:
                raise ValueError("Missing pulse trials")
            pairs = [(r["physical_mission_pass"]=="True",bool(float(r["walkaway_supported"])))
                     for r in group]
            result["audit"][family] = dict(both=pairs.count((True,True)),
                strict_only=pairs.count((True,False)), walking_only=pairs.count((False,True)),
                neither=pairs.count((False,False)))
        result["approach"] = []
        for speed,lift in sorted({(c.speed,c.lift_mm) for c in trials()}):
            group = [r for (_,_,c),r in indexed.items()
                     if c.physical_mm>=60 and c.speed==speed and c.lift_mm==lift]
            vx = [float(r["approach_tail_vx"]) for r in group if r["approach_tail_vx"]]
            result["approach"].append(dict(command=speed,lift=lift,measured=len(vx),
                mean_vx=float(np.mean(vx)) if vx else None, n=len(group),
                passes=sum(int(r["dynamic_pass"]) for r in group)))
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
    lines += ["## Control and effort on physical successes", "",
              "Physical uses the same sustained walk test without the lane limit. Means cover successful trials only.",
              "", "| Actor | Lip | Physical | In lane | Peak drift (m) | Speed error (m/s) | Positive work (J) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name in labels:
        for h in HEIGHTS:
            r=results[name][str(h)]
            if r["physical_pass"]:
                lines.append(f"| {name} | {h} | {r['physical_pass']} | {r['dynamic_pass']} | "
                             f"{r['mean_peak_drift_m']:.3f} | {r['mean_speed_error']:.3f} | {r['mean_work_j']:.2f} |")
    lines += [""]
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
    from .paired_school import SEEDS as training_seeds
    if any(name.startswith("demo-") for name in labels):
        pairs = {}
        results["versus_main"] = {n:contrast("champion",n) for n in labels if n!="champion"}
        results["versus_parent"] = {}
        results["transfer_pairs"] = pairs
        headline = ["## Does coaching the missing skill improve 60 and 80 mm crossings?", ""]
        for seed in training_seeds:
            parent,control,treatment = (f"{arm}-{seed}" for arm in ("demo","fixed","coach"))
            for name in (control,treatment):
                if name in data:
                    results["versus_parent"][name] = contrast(parent,name)
            if treatment not in data or control not in data:
                continue
            d = pairs[str(seed)] = contrast(control,treatment)
            def change(ref,h):
                return results[treatment][str(h)]["dynamic_pass"]-results[ref][str(h)]["dynamic_pass"]
            d["height_delta"] = {str(h):change(control,h) for h in HEIGHTS}
            d["tall_delta"] = change(control,60)+change(control,80)
            d["tall_vs_parent"] = change(parent,60)+change(parent,80)
            d["tall_blocks"] = [sum(int(data[treatment][k]["dynamic_pass"])-int(data[control][k]["dynamic_pass"])
                                     for k in expected if k[0]==s and k[2].physical_mm>=60) for s in SEEDS]
            def retained(check):
                return (check["broad_delta"]>=-40 and
                        all(check["gates"][k] for k in ("heading","effort","saturation")) and
                        all(v>=-.03*families[k] for k,v in check["family_delta"].items()))
            d["physical_delta"] = sum(results[treatment][str(h)]["physical_pass"]-
                                      results[control][str(h)]["physical_pass"] for h in (60,80))
            d["advance"] = (d["physical_delta"]>0 and d["tall_delta"]>=13 and d["tall_vs_parent"]>0 and
                            sum(v>0 for v in d["tall_blocks"])>=3 and
                            all(change(ref,h)>=-6 for ref in (control,parent) for h in (28,40,80)) and
                            retained(d) and retained(results["versus_parent"][treatment]))
            headline += [f"Seed {seed} · coach vs fixed at 60 + 80 mm {d['tall_delta']:+d}/256 "
                         f"· physical vs fixed {d['physical_delta']:+d}/256 · in lane vs parent {d['tall_vs_parent']:+d}/256 · strict pulse vs fixed {d['broad_delta']:+d}/2048 "
                         f"· 80 mm target met {d['target80']} · advance {d['advance']}", ""]
        if len(pairs)==len(training_seeds):
            results["advance_coach"] = all(d["advance"] for d in pairs.values())
            headline += ["Advance adaptive coaching to a cold-start test." if results["advance_coach"]
                         else "Adaptive coaching did not clear both pairs. No automatic promotion.", ""]
        else:
            headline += ["Incomplete cohort. No school conclusion yet.", ""]
        lines=headline+lines
    lines += ["## Same slope and step trials under two rules", "",
              "Strict scores stand. Walking requires two samples per foot and a clean supported exit without reversal.",
              "", "| Actor | Terrain | Both | Strict only | Walking only | Neither |","|---|---|---:|---:|---:|---:|"]
    for name in labels:
        for family,audit in results[name]["audit"].items():
            lines.append(f"| {name} | {family} | " + " | ".join(map(str,audit.values()))+" |")
    lines += ["", "## Unassisted 60 and 80 mm approaches", "",
              "| Actor | Command (m/s) | Lift (mm) | Mean approach (m/s) | Measured | Crossings |",
              "|---|---:|---:|---:|---:|---:|"]
    for name in labels:
        for a in results[name]["approach"]:
            speed = "—" if a["mean_vx"] is None else format(a["mean_vx"],".3f")
            lines.append(f"| {name} | {a['command']} | {a['lift']} | {speed} | "
                         f"{a['measured']}/{a['n']} | {a['passes']}/{a['n']} |")
    return results, lines
