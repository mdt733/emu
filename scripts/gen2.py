"""Single-command, restartable Gen2 research batch. Run from a clean Git checkout."""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

from emu.gen2 import panel, demonstrations
from emu.school import HISTORICAL_DEMO, HISTORICAL_STUDY, FACULTY_FILENAME
from emu import crossing_exam as exam

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "showcase/champion.emupolicy"
SEEDS = (62011, 62012, 62013, 62014)
PULSE_SEED = 97221  # Frozen qualification only
STEPS = 120061952
RECIPE = """
--gen2 --profile sim2real --envs 4096 --device cuda --pitch-deg 8
--terrain-actor --terrain-step-max-m .08 --unified-capabilities
--terrain-carpet --carpet-prisms --carpet-transition-cap-deg 3
--academy-stream --stair-survival-curriculum --terrain-lesson coherent-careful
--foundation-steps 20000000 --foundation-mix main --growth-recipe main-mature
--teaching-schedule terrain-early --force-program gentle --athletic-rehearsal-share .15
--retention-share .30 --academy-intro-steps 25000000 --academy-start-steps 40000000
--academy-ramp-steps 20000000 --academy-intro-share .08 --academy-max-share .28
--academy-height-cap-m .08 --academy-course-episode-frames 1200
--fixed-eval-every-steps 0 --live-skill-observer --seed 735
""".split()


def train_args(root):
    run = root / "runs" / "gen2-s735"
    resume = ["--resume", "auto"] if any((run / "checkpoints").glob("*.pkl")) else []
    return ["train", *RECIPE, "--steps", str(STEPS), "--run-dir", str(run), *resume]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, text):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(text, encoding="utf8")
    tmp.replace(path)


def write_rows(path, rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, buf.getvalue())


def probe(actor_path, folder, cpu=False, challenge=False):
    from emu.ppo import configure_jax, require_backend
    configure_jax("cpu" if cpu else "cuda")
    require_backend(cpu)
    import numpy as np
    from emu.policy_export import load_exported_actor_for_exam
    from scripts.movement_lab_search import evaluator, outcome, trace_safe
    from scripts.climbing_momentum import approach_metrics

    cells = (exam.trials() if challenge else panel()) * 2
    n = len(cells)
    params, norm, actor = load_exported_actor_for_exam(actor_path)
    evaluate = evaluator(params, norm, actor,
        np.array([c.physical_mm / 1000 for c in cells]),
        np.array([[c.speed, 0., 0.] for c in cells], np.float32),
        grades=np.array([c.grade for c in cells], np.float32),
        kicks=np.array([c.kick for c in cells], np.float32), gen2_probe=cells)
    rows = []
    seeds = exam.SEEDS if challenge else SEEDS
    for seed in seeds:
        print(f"Paired exam {seed} · {n} worlds", flush=True)
        result = evaluate(np.zeros((n, 9, 6)), np.repeat([0, 1], n//2),
                          [c.lift_mm / 1000 for c in cells], seed, trace=True)
        tr = result.pop("mechanical_trace")
        for i, c in enumerate(cells):
            live = tr["live_before"][:, i].astype(bool)
            torque = np.abs(tr["torque_nm"][live, i])
            limit = tr["torque_limit_nm"][live, i]
            vx = tr["pre_qvel"][live, i, 0]
            if not np.isfinite(vx).all() or not np.isfinite(torque).all():
                raise ValueError("Nonfinite physical trace")
            row = dict(seed=seed, rep=i//64, **c._asdict(), **outcome(result, i),
                       **approach_metrics(tr, i), trace_safe=int(trace_safe(tr, i)),
                       frames=len(vx), min_vx=float(vx.min()),
                       saturation=float(np.mean(torque >= .99*limit)),
                       min_gravity=float(tr["gravity_z"][live, i].min()),
                       tail_speed=float(result["final2s_horizontal_speed_mps"][i]))
            row["safe_cross"] = int(row["trace_safe"] and row["traversed_5frame"])
            row["early_failure"] = int(not row["survived"] and row["frames"] <= 61
                                       and row["best_forward_progress_m"] < .02)
            row["fell_short"] = int(not row["survived"] and row["best_forward_progress_m"] < c.approach_mm/1000)
            if challenge:
                row["work_j"]=float(result["positive_servo_shaft_work_j"][i])
                row.update(exam.score(tr,i,row["trace_safe"] and row["survived"]))
            rows.append(row)
        if challenge:
            # Preserve a successful, disputed and failed first life at each
            # height when available, with their exact source row identifiers.
            selected = {}
            for i, r in enumerate(rows[-n:]):
                kind = "pass" if r["dynamic_pass"] else "drift" if r["physical_pass"] else "short" if r["before_edge"] else "other"
                selected.setdefault((r["physical_mm"], kind), i)
            ids = list(selected.values())
            np.savez_compressed(folder/f"review-{seed}.npz", world=ids, **{
                k:tr[k][:,ids] for k in ("live_before","post_qpos","target_contact",
                    "heading_rad","gravity_z","support_proxy","bad_contact","root_xyz","torque_nm","foot_xyz","actor_action")})
        elif seed == SEEDS[0]:
            # First pair per cell, including time before the first supported top contact.
            np.savez_compressed(folder / "first100.npz", **{
                key: tr[key][:100, :64] for key in (
                    "live_before", "pre_qpos", "pre_qvel", "target_contact",
                    "tof_range_m", "tof_valid", "actor_action", "torque_nm", "gravity_z")})
    write_rows(folder / ("challenge.csv" if challenge else "worlds.csv"), rows)


def call(root, name, module, *args):
    print(f"\n>>> {name}", flush=True)
    target=int(args[args.index("--steps")+1]) if "--steps" in args else STEPS
    first = None
    start = time.monotonic()
    with (root / (name + ".log")).open("a") as log:
        with subprocess.Popen([sys.executable, "-u", "-m", module, *map(str, args)],
                              env=dict(os.environ, EMU_PHYSICAL_PROFILE=(
                                  "h40" if name.startswith("champion-") else "h40-spring-only")),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if line.startswith("STUDIO TRAIN "):
                    print(line, end="", flush=True)
                    step = int(line.split()[-1])
                    if first is None:
                        first, t0 = step, time.monotonic()
                    if step > first:
                        eta = (time.monotonic()-t0)*(target-step)/(step-first)
                        line = f"Gen2 {name} {step:,}/{target:,}  ETA {eta/60:.1f} min\n"
                print(line, end="", flush=True)
        if proc.returncode:
            raise RuntimeError(f"{name} exited {proc.returncode}. See {log.name}")
    print(f"{name} finished in {time.monotonic()-start:.1f}s", flush=True)


def run_exam(root, label, actor, *, trails_only=False, qualification=False):
    folder = root / label
    folder.mkdir(exist_ok=True)
    worker = "scripts.qualify" if qualification else "scripts.gen2"
    for stage, files, module, args in [
        ("panel", ["worlds.csv", "first100.npz"], worker,
         ["--probe", actor, "--root", folder]),
        ("challenge", ["challenge.csv", *[f"review-{s}.npz" for s in exam.SEEDS]],
         worker, ["--probe", actor, "--root", folder, "--challenge"]),
        *([("trails", ["trails.csv"], worker if qualification else "emu.trails", [actor,folder])]
          if qualification or (root/"paired-school.json").is_file() else []),
        ("pulse", ["pulse.zip"], "scripts.examine_h40_specialties",
         ["--policy", actor, "--output", folder / "pulse.zip", "--seed", PULSE_SEED if qualification else 62021]),
    ]:
        if trails_only and stage!="trails":
            continue
        seal = folder / (stage + ".json")
        if not seal.exists():
            for f in files:
                if (folder / f).exists():
                    (folder / f).rename(folder / f"{f}.interrupted-{time.time_ns()}")
            call(root, label+"-"+stage, module, *args)
            atomic(seal, json.dumps({f:digest(folder/f) for f in files} | {"actor":digest(actor)}))
        if json.loads(seal.read_text()) != {f:digest(folder/f) for f in files} | {"actor":digest(actor)}:
            raise ValueError(f"Changed {label} {stage} evidence")


def report(root, labels):
    lines = ["# EMU Gen2", "", "Each cell has eight paired births. Treat small differences as exploratory.",
             "Only matching physical and visual heights are autonomous capability tests.",
             "The 470 mm start gives room to accelerate. Check measured speed in worlds.csv.",
             "Safe crossing requires a full trace and five aligned frames 600 mm past the edge.",
             "Early failure means less than 20 mm progress and a fall within 61 frames.", ""]
    summaries = []
    comparison = {}
    for label in labels:
        folder = root / label
        with zipfile.ZipFile(folder/"pulse.zip") as z:
            pulse = json.loads(z.read("summary.json"))["headlines"]
        comparison[label] = {p["specialty"]: (p["passed"], p["attempted"]) for p in pulse}
        lines += [f"## {label}", "", " · ".join(f"{p['specialty']} {p['passed']}/{p['attempted']}" for p in pulse), ""]
        with (folder/"worlds.csv").open() as f:
            rows = list(csv.DictReader(f))
        lines += ["| Actual / seen (mm) | Start (mm) | Command | Early falls | Lead | Both | Safe crossing |",
                  "|---|---|---|---|---|---|---|"]
        for c in panel():
            group = [r for r in rows if all(float(r[k]) == v for k,v in c._asdict().items())]
            if {(int(r["seed"]), int(r["rep"])) for r in group} != {(s,j) for s in SEEDS for j in range(2)} or len(group)!=8:
                raise ValueError("Incomplete paired panel")
            counts = {k:sum(int(r[k]) for r in group) for k in
                      ("early_failure","fell_short","lead_foot_top","both_feet_top_five","safe_cross","survived","lab_near_traversal")}
            summaries.append(dict(actor=label, **c._asdict(), trials=len(group), **counts))
            if c.lift_mm==12 and not c.kick and not c.grade:
                cross = counts["safe_cross"] if c.physical_mm==c.visual_mm and c.physical_mm else "—"
                lines.append(f"| {c.physical_mm} / {c.visual_mm} | {c.approach_mm} | {c.speed} | "
                             f"{counts['early_failure']} | {counts['lead_foot_top']} | {counts['both_feet_top_five']} | {cross} |")
        lines += ["", "The clearance sweep, gradients and recovery kicks are included in summary.csv and worlds.csv.", ""]
        for name, condition, metric in (
            ("Flat ground with false 100 mm return, 220 mm start", lambda r: r["physical_mm"]==0 and r["visual_mm"]==100 and r["approach_mm"]==220, "early_failure"),
            ("Real 100 mm step, 220 mm start", lambda r: r["physical_mm"]==r["visual_mm"]==100 and r["approach_mm"]==220, "early_failure"),
            ("Real 40 mm step, 12 mm lift", lambda r: r["physical_mm"]==r["visual_mm"]==40 and r["lift_mm"]==12, "safe_cross"),
            ("Real 48–100 mm steps, increased lift", lambda r: r["physical_mm"]==r["visual_mm"]>=48 and r["lift_mm"]>12, "safe_cross"),
        ):
            selected = [r for r in summaries if r["actor"]==label and condition(r)]
            comparison[label][name+" ("+metric+")"] = (sum(r[metric] for r in selected), sum(r["trials"] for r in selected))
    if "student" in labels:
        table = ["## Matched comparison", "", "Lower early failure is better. Higher pass and crossing counts are better.", "",
                 "| Measure | Champion | Student | Change (pp) |", "|---|---:|---:|---:|"]
        for key, (a, n) in comparison["champion"].items():
            b, m = comparison["student"][key]
            if m!=n or not n:
                raise ValueError("Unmatched denominator")
            table.append(f"| {key} | {a}/{n} | {b}/{n} | {(b-a)*100/n:+.1f} |")
        lines[2:2] = table + [""]
    decision, headline = exam.compare(root, labels, comparison)
    if (root/"paired-school.json").is_file():
        from emu import trails
        headline=trails.report(root,labels,decision)+headline
    if len(labels)>2 and "student" in labels:
        headline.extend(["## Same-leg comparison", "",
                         "Both historical specialists trained for 346.6M steps. The student trained for 120.1M.",
                         "", "| System | 40–80 mm walkaways | Broad passes | Recovery | Slope |",
                         "|---|---:|---:|---:|"])
        for label in labels[1:]:
            scores=comparison[label]
            hard=sum(decision[label][str(h)]["dynamic_pass"] for h in (40,60,80))
            broad=sum(scores[k][0] for k in ("command","control","transition","step","slope","resilience"))
            headline.append(f"| {label} | {hard}/384 | {broad}/2048 | {scores['resilience'][0]}/256 | "
                            f"{scores['slope'][0]}/384 |")
        headline.append("")
    if "transfer_pairs" in decision and (root/"paired-school.json").is_file():
        from emu.transfer_school import lesson_report as transfer_report
        headline.extend(transfer_report(root,labels))
    atomic(root/"decision.json", json.dumps(decision, indent=2))
    lessons=root/"runs/gen2-s735/lessons.csv"
    if "student" in labels and lessons.exists():
        headline.extend(lesson_report(lessons))
    if (root/"specialists.json").exists():
        headline+=["Historical B specialists on the same spring profile, shown for reference only.",""]
        for label,status in json.loads((root/"specialists.json").read_text()).items():
            if label not in labels:
                headline+=[f"{label} — {status}", ""]
    lines[2:2] = headline
    write_rows(root / "summary.csv", summaries)
    atomic(root / "report.md", "\n".join(lines))


def pack(root):
    dest = root / "results-emu-gen2.zip"
    tmp = dest.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for pattern in ("*.json", "*.csv", "*.md", "*.log", "*/pulse.zip", "*/*.csv",
                        "*/*.npz", "*/*.json", "runs/*/exposure.csv", "runs/*/transfer.csv", "runs/*/recovery-*mm.npz", "runs/*/practice.csv", "runs/*/metrics.csv", "runs/*/lessons.csv", "runs/*/*.json", "*.emupolicy"):
            for p in sorted(root.glob(pattern)):
                z.write(p, p.relative_to(root))
    tmp.replace(dest)
    print(f"Results {dest}", flush=True)


def prepare_examples(root):
    from scripts.consolidated_school import install_faculty, publish_copy
    target = root/FACULTY_FILENAME
    studies = Path.home()/"emu-data/studies"
    from emu.paired_school import STUDY
    sources = [target, root.parent/STUDY/FACULTY_FILENAME, root.parent/"_faculty"/FACULTY_FILENAME,
               studies/"_faculty"/FACULTY_FILENAME, studies/"emu-gen2-0c9f64c230a7"/FACULTY_FILENAME, Path.home()/"Downloads"/FACULTY_FILENAME]
    if os.environ.get("EMU_GEN2_DOWNLOADS"):
        sources.append(Path(os.environ["EMU_GEN2_DOWNLOADS"])/FACULTY_FILENAME)
    source = next((p for p in sources if p.is_file() and digest(p)==HISTORICAL_DEMO), None)
    if source is None:
        source = install_faculty(root, studies/HISTORICAL_STUDY)
    publish_copy(source, target, HISTORICAL_DEMO)
    demonstrations(target)
    print("Verified 64 climbs, 7944 frames",flush=True)


def lesson_report(path):
    with path.open() as f:
        updates={int(r["step"]):r for r in csv.DictReader(f)}
    interval = 4096*32
    if set(updates)!=set(range(interval,STEPS+1,interval)):
        raise ValueError("Incomplete lesson history")
    lines=["## Practice and withdrawal", "",
           "Finishes / attempts by assignment. Only independent exams count toward the verdict.", "",
           "| Training age | Coached | Solo | Frames with aid |", "|---|---:|---:|---:|"]
    for start,end in ((0,45),(45,80),(80,100),(100,121)):
        rows=[r for step,r in updates.items() if start*1e6<=step-interval<end*1e6]
        def total(k):
            return sum(int(r[k]) for r in rows)
        if start>=80 and total("force_frames"):
            raise ValueError("Assistance persisted after withdrawal")
        if start>=100 and any(float(r["imitation_loss"]) for r in rows):
            raise ValueError("Imitation persisted in final practice")
        lines.append(f"| {start}–{min(end,120)}M | {total('coached_finishes')}/{total('coached_attempts')} "
                     f"| {total('solo_finishes')}/{total('solo_attempts')} | {total('force_frames')} |")
    return lines+[""]


def historical_exams(root):
    from scripts.climbing_momentum import sources, authenticate
    pins={"B-s9501":"658a3dbf27b51e5689799dfb9bace71043a03e412ddeaa4abccc0c12d392e9b8",
          "B-s9502":"83b6b5a3d20583a74d1998ae7c888451f0547a5e9f053dc7ee47e571b1c8df6c"}
    labels=[]
    status={}
    for item in sources(Path.home()/"emu-data/studies"):
        name,folder=item[:2]
        if not name.startswith("B-"):
            continue
        if not (folder/"actor.emupolicy").exists():
            status[name]="Local historical actor unavailable"
            continue
        try:
            actor,sha,_=authenticate((*item[:-1],pins[name]))
            run_exam(root,name,actor)
            status[name]=sha
            labels.append(name)
        except (ValueError, KeyError, RuntimeError, OSError) as error:
            status[name]=f"Excluded — {error}"
    atomic(root/"specialists.json",json.dumps(status,indent=2))
    return labels


def batch(root, revision, baseline_only):
    run = root / "runs" / "gen2-s735"
    if digest(BASE) != "178c201af661d3172d701a7d1d8a7711f9b2106e1f7058bc4902aa9c64a37c7a":
        raise ValueError("Frozen main actor changed")
    spec = dict(examples_sha256=HISTORICAL_DEMO, main="78a261c22487871137c4c957a136080586842694", baseline_profile="h40",
                challenge_seeds=exam.SEEDS, trials=[c._asdict() for c in exam.trials()],
                source=revision, baseline=digest(BASE), steps=STEPS, recipe=RECIPE, profile="h40-spring-only", pulse_seed=62021,
                seeds=SEEDS, conditions=[c._asdict() for c in panel()])
    registration = root / "experiment.json"
    text = json.dumps(spec, indent=2)
    if registration.exists() and registration.read_text()!=text:
        raise ValueError("Source or experiment changed. Use the original checkout to resume.")
    atomic(registration, text)
    atomic(root/"status.json", json.dumps(dict(complete=False, baseline_only=baseline_only)))
    if not baseline_only:
        prepare_examples(root)
    call(root, "preflight", "emu.cli", *train_args(root), "--check-resume-only")
    run_exam(root, "champion", BASE)
    report(root, ["champion"])
    pack(root)
    if baseline_only:
        return
    call(root, "train", "emu.cli", *train_args(root))
    from emu.policy_export import build_bundle, write_bundle, load_exported_actor_for_exam
    actor = root / "gen2.emupolicy"
    if not actor.exists():
        tmp = root / "candidate.tmp"
        write_bundle(build_bundle(run / "checkpoints/final.pkl"), tmp)
        tmp.replace(actor)
    source = load_exported_actor_for_exam(actor)[2]["source"]
    if source["git_commit"]!=revision or source["step"]!=STEPS or source["run_name"]!=run.name:
        raise ValueError("Unexpected trained policy identity")
    run_exam(root, "student", actor)
    report(root, ["champion", "student"])
    pack(root)
    print("Looking for historical B specialists", flush=True)
    references=historical_exams(root)
    report(root, ["champion", "student", *references])


PRIOR = {
    735: "e3982b59ead83130caf6f028b0c293a1d8f027651cae5d1cc74b5ebb59bf8ea2",
    736: "e4c326baa50f14b95fca6e302e95093edcdf1bb8e93708bc70506b1d28f88ab4",
}


def prior_exams(root):
    previous=root.parent/"emu-gen2-74cca6208e46"
    for seed,expected in PRIOR.items():
        filename=f"fixed-{seed}.emupolicy"
        actor=root/f"prior-{seed}.emupolicy"
        if not actor.exists():
            source=previous/filename
            archive=previous/"results-emu-gen2.zip"
            if source.is_file():
                content=source.read_bytes()
            elif archive.is_file():
                with zipfile.ZipFile(archive) as z:
                    content=z.read(filename)
            else:
                print(f"Optional historical comparison unavailable for {seed}",flush=True)
                continue
            if hashlib.sha256(content).hexdigest()!=expected:
                raise ValueError(f"Unexpected previous actor for {seed}")
            tmp=actor.with_suffix(".part")
            tmp.write_bytes(content)
            tmp.replace(actor)
        if digest(actor)!=expected:
            raise ValueError(f"Historical actor changed for {seed}")
        run_exam(root,f"prior-{seed}",actor,trails_only=True)


def paired_batch(root, revision, baseline_only):
    from emu import paired_school as school
    from emu.policy_export import build_bundle, write_bundle, load_exported_actor_for_exam
    if digest(BASE)!="178c201af661d3172d701a7d1d8a7711f9b2106e1f7058bc4902aa9c64a37c7a":
        raise ValueError("Frozen main actor changed")
    from emu import trails
    spec=dict(trail_seed=trails.SEED,trail_frames=trails.HORIZON,trail_worlds=trails.trials(),schema=school.SCHEMA, source=revision, runs=school.RUNS, recipe=school.RECIPE,
              training_seeds=school.SEEDS, parent_source=school.SOURCE, checkpoints=school.CHECKPOINTS,
              parent_actors=school.ACTORS, practice_speeds=school.SPEEDS, practice_mm=school.HEIGHTS, examples=HISTORICAL_DEMO, total=school.TOTAL,
              baseline=digest(BASE), pulse_seed=62021, challenge_seeds=exam.SEEDS, seeds=SEEDS,
              trials=[c._asdict() for c in exam.trials()], conditions=[c._asdict() for c in panel()])
    text=json.dumps(spec,indent=2)
    for name in ("experiment.json","paired-school.json"):
        registration=root/name
        if registration.exists() and registration.read_text()!=text:
            raise ValueError("Experiment changed. Resume from the original revision.")
        atomic(registration,text)
    atomic(root/"status.json",json.dumps(dict(complete=False,baseline_only=baseline_only)))
    if not baseline_only:
        school.check_parents(root)
        prepare_examples(root)
        for name in school.RUNS:
            call(root,f"preflight-{name}","emu.cli",*school.args_for(root,name),"--check-resume-only")
    run_exam(root,"champion",BASE)
    labels=["champion"]
    report(root,labels)
    pack(root)
    if baseline_only:
        return
    prior_exams(root)
    for name in school.ACTORS:
        run_exam(root,name,root.parent/school.STUDY/f"{name}.emupolicy")
        labels.append(name)
        report(root,labels)
        pack(root)
    for name,target in school.RUNS.items():
        run=root/"runs"/name
        checkpoint=run/"checkpoints/final.pkl"
        actor=root/f"{name}.emupolicy"
        receipt=root/f"{name}.json"
        if not receipt.exists():
            call(root,"train-"+name,"emu.cli",*school.args_for(root,name))
            tmp=root/"candidate.tmp"
            write_bundle(build_bundle(checkpoint),tmp)
            tmp.replace(actor)
            atomic(receipt,json.dumps(dict(checkpoint=digest(checkpoint),actor=digest(actor))))
        if json.loads(receipt.read_text())!=dict(checkpoint=digest(checkpoint),actor=digest(actor)):
            raise ValueError(f"Changed {name} checkpoint or policy")
        source=load_exported_actor_for_exam(actor)[2]["source"]
        if source["git_commit"]!=revision or source["step"]!=target or source["run_name"]!=name:
            raise ValueError(f"Wrong {name} identity")
        run_exam(root,name,actor)
        labels.append(name)
        report(root,labels)
        pack(root)


def verify_cohort(z):
    from emu import paired_school as school
    decision=json.loads(z.read("decision.json"))
    if set(decision["transfer_pairs"])!={str(s) for s in school.SEEDS}:
        raise ValueError("Missing matched pair")
    for name,target in school.RUNS.items():
        prefix=f"runs/{name}/"
        with z.open(prefix+"metrics.csv") as f:
            rows=list(csv.DictReader(io.TextIOWrapper(f)))
        if not rows or int(rows[-1]["step"])!=target:
            raise ValueError(f"Training incomplete for {name}")
        if not any(float(r["lab_replay_loss"])>0 for r in rows):
            raise ValueError(f"Missing replay loss for {name}")
        practice=list(csv.DictReader(io.StringIO(z.read(prefix+"practice.csv").decode())))
        delivered={int(r["step"]):r for r in practice}
        if set(delivered)!=set(range(school.BASE+school.BATCH,target+1,school.BATCH)):
            raise ValueError(f"Incomplete practice log for {name}")
        for key in ("v10","v16","v25","v40","v45"):
            seen=any(int(r[key])>0 for r in delivered.values())
            if seen!=(int(key[1:])/100 in school.SPEEDS[name.split("-")[0]]):
                raise ValueError(f"Wrong practice exposure for {name} at {key}")
        evidence = list(csv.DictReader(io.StringIO(z.read(prefix+"transfer.csv").decode())))
        from emu.transfer_school import verify_lessons
        verify_lessons(evidence, delivered, name.startswith("coach-"))
        from emu.transfer_school import verify_exposure
        verify_exposure(csv.DictReader(io.StringIO(z.read(prefix+"exposure.csv").decode())),
                        delivered,name.startswith("coach-"))
        if hashlib.sha256(z.read(f"{name}.emupolicy")).hexdigest()!=json.loads(z.read(f"{name}.json"))["actor"]:
            raise ValueError(f"Wrong policy in archive for {name}")
        for item in ("pulse.zip","challenge.csv","worlds.csv"):
            if not z.getinfo(f"{name}/{item}").file_size:
                raise ValueError(f"Missing {name} exam")
    from emu import trails
    if "advance_trails" not in decision or len(decision["trail_pairs"])!=len(school.SEEDS):
        raise ValueError("Missing trail comparison")
    for name in ("champion",*school.ACTORS,*school.RUNS,*(f"prior-{s}" for s in decision["mixed_vs_prior"])):
        scores=trails.summarize(list(csv.DictReader(io.StringIO(z.read(name+"/trails.csv").decode()))))
        if scores!=decision["trails"][name]:
            raise ValueError("Trail results changed")
    if z.testzip() is not None:
        raise RuntimeError("Gen2 archive failed CRC check")
    print(f"Verified both training pairs, four continuations and {school.TOTAL:,} world steps",flush=True)


def verify_archive(root, revision, baseline_only):
    with zipfile.ZipFile(root/"results-emu-gen2.zip") as z:
        if (json.loads(z.read("experiment.json"))["source"] != revision or
                json.loads(z.read("status.json")) != dict(complete=True, baseline_only=baseline_only)):
            raise RuntimeError("Gen2 archive does not match this run")
        if baseline_only:
            print("Champion exams only. No training requested.", flush=True)
            return
        if "paired-school.json" in z.namelist():
            return verify_cohort(z)
        prefix = "runs/gen2-s735/"
        metrics = list(csv.DictReader(io.StringIO(z.read(prefix+"metrics.csv").decode())))
        if not metrics or int(metrics[-1]["step"]) != STEPS:
            raise RuntimeError("Gen2 archive lacks final training metrics")
        for name in (prefix+"lessons.csv", "gen2.emupolicy", "student/challenge.csv",
                     "student/pulse.zip", "report.md"):
            if not z.getinfo(name).file_size:
                raise RuntimeError(f"Empty Gen2 result {name}")
        if z.testzip() is not None:
            raise RuntimeError("Gen2 archive failed CRC check")
    print(f"Verified {STEPS:,} world steps, student policy and exam results for {revision[:12]}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--paired",action="store_true")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--baseline-only", action="store_true")
    p.add_argument("--challenge", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--probe", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    os.chdir(REPO)
    profile = os.environ.get("EMU_PHYSICAL_PROFILE") if args.probe else None
    os.environ.update(EMU_PHYSICAL_PROFILE=profile or "h40-spring-only", EMU_UNIFIED_CONTINUOUS="cold-growth-approved",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false")
    for name in ("EMU_UNIFIED_ACCEPTANCE", "EMU_COLD_SCHOOL_MILESTONES",
                 "EMU_INITIAL_AUDIT", "EMU_MISSION_REFRESHER_SHA256"):
        os.environ.pop(name, None)
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR",str(Path.home()/".cache/emu/gen2"))
    if args.probe:
        return probe(args.probe, args.root, challenge=args.challenge)
    revision = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    root = (args.root or Path.home()/"emu-data/studies"/("emu-gen2-"+revision[:12])).expanduser().resolve()
    if args.plan and args.paired:
        from emu import paired_school as school
        print(f"Two demo parents, four continuations, {school.TOTAL:,} world steps total. Output {root}")
        for name in school.RUNS:
            print(*school.args_for(root,name))
        return
    if args.plan:
        print(f"{len(panel())+len(exam.trials())} conditions × 8 births + 2048 pulse worlds per actor. Output {root}")
        return subprocess.check_call([sys.executable, "-m", "emu.cli", *train_args(root), "--plan"])
    if root==REPO or REPO in root.parents or root==Path.home():
        p.error("Use a dedicated study directory outside the checkout")
    if subprocess.check_output(["git","status","--porcelain"]):
        p.error("Launch from the clean source-pinned checkout")
    root.mkdir(parents=True,exist_ok=True)
    with (root/"batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (root/"experiment.json").exists() and any(
                p.name!="batch.lock" for p in root.iterdir()):
            p.error("The selected output directory already contains unrelated files")
        if args.baseline_only and ((root/"student").exists() or (root/"runs").exists()):
            p.error("This run already contains student results")
        try:
            (paired_batch if args.paired else batch)(root, revision, args.baseline_only)
            atomic(root/"status.json",json.dumps(dict(complete=True,baseline_only=args.baseline_only)))
            pack(root)
            verify_archive(root, revision, args.baseline_only)
        except BaseException:
            import traceback
            atomic(root/"status.json",json.dumps(dict(complete=False,error=traceback.format_exc())))
            pack(root)
            raise


if __name__ == "__main__":
    main()
