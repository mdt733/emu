"""Cold-start co-design for the round-foot Mini. Units mm, N/mm, radians, Hz."""

import argparse
import fcntl
import hashlib
import json
import time
import zipfile
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

import endurance as exam
import learn
import world
from train import save

# Each triple is free length, rate, signed anchor separation at joint zero.
ZERO = np.array([22.0, 0.0, -1.4, 22.0, 0.0, 0.0, 22.0, 0.0, 1.0, 2.0])
LOW = np.array([18.0, 0.0, -2.4, 18.0, 0.0, -2.0, 18.0, 0.0, 0.1, 1.3])
HIGH = np.array([30.0, 3.0, -0.4, 30.0, 3.0, 2.0, 30.0, 3.0, 2.0, 3.1])
RATES = [1, 4, 7]
SIZE = 12
TASKS = len(exam.TASKS)
FLAT = ["flat15", "flat20", "flat24", "fast30"]


def bound(g):
    g = np.clip(g, LOW, HIGH)
    # Length <=34 mm, moment arm <=10 mm. Reserve torque even at +10% rate.
    g[RATES] = np.minimum(
        g[RATES], np.array([0.13, 0.13, 0.105]) / (0.011 * (34 - g[[0, 3, 6]]))
    )
    g[RATES] = np.where(g[RATES] < 0.04, 0, g[RATES])
    return g


def population(rng):
    pop = [
        ZERO,
        bound(np.array([22.0, 0.9, -1.55, 22.0, 0.0, 0.0, 21.0, 0.82, 1.0, 2.0])),
    ]
    while len(pop) < SIZE:
        g = rng.uniform(LOW, HIGH)
        g[9] = rng.uniform(1.7, 2.3)
        g[RATES] *= rng.choice([0.0, 0.4, 1.0], 3, p=[0.25, 0.35, 0.4])
        pop.append(bound(g))
    return np.array(pop)


def torque(q, t, nominal=False):
    # Left and right roll axes are mirrored. Tension only, tau = -dU/dq.
    length, rate, offset = (t[35:44] if nominal else t[45:54]).reshape(3, 3).T
    angle = q.reshape(2, 3) + offset * j.array([[1, 1, 1], [-1, 1, 1]])
    dist = j.sqrt(24**2 + 10**2 - 480 * j.cos(angle))
    return (-0.240 * rate * j.maximum(dist - length, 0) * j.sin(angle) / dist).reshape(
        6
    )


def birth(key, plan, index):
    level, pop, jitter = plan
    testing = index >= 0
    slot = j.where(testing, index, -2 - index)
    gene = pop[slot % SIZE]
    # Common starts per design. Train mostly flat until the first gait emerges.
    task = j.where(testing, index // SIZE % TASKS, -1)
    task = j.where(
        (~testing) & (jax.random.uniform(jax.random.fold_in(key, 91)) > level), 0, task
    )
    r = exam.birth(key, j.array([level, level, level, 1.0, 0.0, 1.0]), task)
    noise = jax.random.uniform(
        jax.random.fold_in(key, 777), (3,), minval=-1.0, maxval=1.0
    )
    actual = gene[:9].at[1::3].multiply(1 + jitter * noise)
    t = j.concatenate([r.track, gene, actual])
    return r._replace(track=t)


def inputs(s):
    return j.concatenate(
        [exam.inputs(s), (s.track[:, 35:45] - j.array(ZERO)) / j.array(HIGH - LOW)],
        axis=1,
    )


def transition():
    step = exam.transition(torque)

    def advance(r, a, rhythm):
        # Add the difference to the built-in 2 Hz phase once per control frame.
        nxt, *metrics = step(r, a, rhythm)
        t = nxt.track.at[3].add(0.02 * 2 * j.pi * (r.track[44] - 2))
        nxt = nxt._replace(track=t)
        return (
            nxt._replace(history=nxt.history.at[-2:].set(world.observe(nxt)[-2:])),
            *metrics,
        )

    return advance


def evaluate(env, p, plan, n, frames, seed, final=False):
    collect, _, births = env
    key = jax.random.PRNGKey(seed)
    keys = j.repeat(jax.random.split(key, n // SIZE), SIZE, axis=0)
    if final:
        keys = jax.random.split(key, n)
    initial = state = births(keys, plan, j.arange(n))
    rows = []
    for _ in range((world.LIFE + frames - 1) // frames):
        state, (_, metrics) = collect(p, state, key, plan, j.bool_(True), j.float32(1))
        rows.append(jax.device_get(metrics))
    arrays = [np.concatenate(x)[: world.LIFE] for x in zip(*rows)]
    if final:
        order = np.arange(n).reshape(-1, TASKS, SIZE).transpose(0, 2, 1).flatten()
        start = jax.tree.map(lambda x: x[order], initial)
        return exam.grade(
            start, np.asarray(start.track[:, 0]), [x[:, order] for x in arrays]
        )
    reports = []
    for i in range(SIZE):
        start = jax.tree.map(lambda x, i=i: x[i::SIZE], initial)
        reports.append(
            exam.grade(
                start, np.asarray(start.track[:, 0]), [x[:, i::SIZE] for x in arrays]
            )
        )
    return reports


def summary(report):
    flat = [report[k] for k in FLAT]
    # Pool flat walking tasks equally. Never select a collapsed robot for low load.
    rms = np.sqrt(np.mean([np.square(x["motors"]["rms"]) for x in flat], axis=0))
    duty = np.mean([x["motors"]["over"] for x in flat], axis=0)
    walking = exam.fraction(report, FLAT, "walk")
    terrain = exam.fraction(
        report, [k for k in report if k not in FLAT + ["stand", "restart"]]
    )
    speed = np.mean([x["mean_mps"] for x in flat])
    quality = (
        0.35 * walking
        + 0.20 * exam.fraction(report, FLAT)
        + 0.35 * terrain
        + 0.10 * min(1.0, speed / 0.2)
    )
    cost = float(max(rms) + 0.3 * max(duty))
    return {
        "walk": float(walking),
        "terrain": float(terrain),
        "speed": float(speed),
        "worst": float(max(rms)),
        "duty": float(max(duty)),
        "quality": float(quality),
        "load": cost,
        "score": float(quality - 0.26 * cost * walking),
    }


def select(scores):
    moving = [
        i
        for i in range(1, SIZE)
        if scores[i]["walk"] >= 0.75 and scores[i]["speed"] >= 0.12
    ]
    picks = []
    while len(picks) < 4:
        pool = [i for i in moving if i not in picks] or [
            i for i in range(1, SIZE) if i not in picks
        ]
        front = [
            i
            for i in pool
            if not any(
                scores[k]["quality"] >= scores[i]["quality"]
                and scores[k]["load"] <= scores[i]["load"]
                and (
                    scores[k]["quality"] > scores[i]["quality"]
                    or scores[k]["load"] < scores[i]["load"]
                )
                for k in pool
            )
        ]

        def rank(i):
            s = scores[i]
            return (
                (s["score"], s["quality"], -s["load"], s["terrain"])[len(picks)]
                if i in moving
                else s["quality"]
            )

        picks.append(max(front, key=rank))
    return picks


def breed(pop, picks, rng):
    elite = pop[picks]
    children = [ZERO, *elite]
    while len(children) < SIZE - 1:
        a, b = elite[rng.integers(4, size=2)]
        g = (
            np.where(rng.random(10) < 0.5, a, b)
            + rng.normal(size=10) * (HIGH - LOW) * 0.08
        )
        if rng.random() < 0.35:
            g[rng.choice(RATES)] = 0
        children.append(bound(g))
    return np.array(children + [population(rng)[-1]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=2701)
    args = parser.parse_args()
    smoke = args.smoke
    if not smoke and jax.default_backend() != "gpu":
        raise SystemExit("Full Darwin requires JAX GPU. No training started.")
    source = hashlib.sha256(
        b"".join(
            Path(__file__).with_name(f + ".py").read_bytes()
            for f in ["bench", "world", "learn", "train", "pace", "endurance", "darwin"]
        )
    ).hexdigest()
    root = (
        Path.home()
        / "emu-data/studies"
        / f"darwin-{'smoke' if smoke else 'gpu'}-{source[:12]}-{args.seed}"
    )
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    n, frames, block, generations = (192, 32, 1, 2) if smoke else (576, 64, 32, 16)
    warm, period, special = (1, 1, 1) if smoke else (1024, 896, 1920)
    shared = warm + period * generations
    total = shared + 5 * special
    batch = n * frames
    print(
        root,
        jax.devices()[0],
        f"Random initialization | {total * batch:,} total training steps",
    )
    print("Compiling MJX and PPO. Existing blocks are restored automatically.")
    dest = root / "Darwin-results.zip"
    if dest.exists():
        with zipfile.ZipFile(dest) as z:
            receipt = json.loads(z.read("results.json"))
            if (
                z.testzip()
                or receipt["source"] != source
                or receipt["steps"] != total * batch
                or len(receipt["finalists"]) != 5
            ):
                raise RuntimeError("Invalid completed archive")
        print("Already completed. Zero new PPO steps.", dest)
        return
    env = learn.engine(
        n,
        frames,
        birth=birth,
        trainer=learn.optimizer,
        inputs=inputs,
        shaping=exam.reward,
        transition=transition(),
        indexed=True,
    )
    collect, update, births = env
    key, init_key = jax.random.split(jax.random.PRNGKey(args.seed))
    initial = learn.init(init_key, width=150)

    def plan(pop, level, jitter=0.08):
        return j.float32(level), j.asarray(pop, dtype=j.float32), j.float32(jitter)

    def run(name, parent, pop, count, offset):
        shared_run = name == "shared"
        p = parent
        opt = learn.optimizer.init(p)
        k, b = jax.random.split(key)
        state = births(
            jax.random.split(b, n),
            plan(pop, 0.0 if shared_run else 1.0),
            -2 - j.arange(n),
        )
        tree = jax.tree.structure((p, opt, k, state))
        path = root / (name + ".npz")
        history = []
        start = 0
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                p, opt, k, state = tree.unflatten(
                    [j.asarray(data[f"a{i}"]) for i in range(tree.num_leaves)]
                )
                history = json.loads(str(data["history"]))
                start = int(data["updates"])
                pop = data["pop"]
            if int(opt[1][0].count) != 16 * start or start > count:
                raise RuntimeError("Checkpoint counters disagree")
            print(name, "restored", start, "/", count, "updates")
        for lo in range(start, count, block):
            stamp = time.monotonic()
            level = (
                min(1.0, max(0.0, (lo - warm * 0.25) / (warm + period * 3)))
                if shared_run
                else 1.0
            )
            current = plan(pop, level)
            before = p[0][-1][0]
            for _ in range(block):
                k, a, b = jax.random.split(k, 3)
                state, (data, metrics) = collect(
                    p, state, a, current, j.bool_(False), j.float32(1)
                )
                p, opt, stats = update(p, opt, b, state, data, metrics[0])
            end = lo + block
            delta = float(j.linalg.norm(p[0][-1][0] - before))
            if not np.all(np.isfinite(stats)) or not np.isfinite(delta) or delta == 0:
                raise RuntimeError("Invalid PPO update")
            rate = batch * block / (time.monotonic() - stamp)
            left = (total - offset - end) * batch / rate / 3600
            print(
                f"{name} | {(offset + end) * batch:,}/{total * batch:,} | {rate:,.0f}/s | PPO ETA {left:.2f} h | actor delta {delta:.4g}"
            )
            if shared_run and end >= warm and (end - warm) % period == 0:
                generation = (end - warm) // period
                # Four matched panels, 12 starts/task at full scale.
                reports = [
                    evaluate(
                        env,
                        p,
                        plan(pop, 1.0, 0.1),
                        n,
                        frames,
                        31000 + generation * 10 + i,
                    )
                    for i in range(1 if smoke else 4)
                ]
                scores = []
                for group in zip(*reports):
                    items = list(map(summary, group))
                    scores.append(
                        {k: float(np.mean([s[k] for s in items])) for k in items[0]}
                    )
                picks = select(scores)
                history.append(
                    {
                        "generation": generation,
                        "updates": end,
                        "pop": pop.tolist(),
                        "scores": scores,
                        "picks": picks,
                    }
                )
                print(
                    "Generation",
                    generation,
                    "selected",
                    picks,
                    "leader",
                    scores[picks[0]],
                )
                if end < count and (smoke or max(s["walk"] for s in scores) >= 0.5):
                    pop = breed(
                        pop, picks, np.random.default_rng(args.seed + generation + 1)
                    )
            save(
                path,
                updates=end,
                pop=pop,
                history=json.dumps(history, allow_nan=False),
                **{
                    f"a{i}": x
                    for i, x in enumerate(jax.tree.leaves((p, opt, k, state)))
                },
            )
        return p, history

    pop = population(np.random.default_rng(args.seed))
    ancestor, history = run("shared", initial, pop, shared, 0)
    last = history[-1]
    result = {
        "source": source,
        "seed": args.seed,
        "smoke": smoke,
        "steps": total * batch,
        "history": history,
        "motors": exam.MOTORS,
        "finalists": {},
    }
    names = ["control", "balanced", "walking", "economy", "terrain"]
    for i, (name, slot) in enumerate(zip(names, [0, *last["picks"]])):
        gene = np.array(last["pop"][slot])
        group = np.tile(gene, (SIZE, 1))
        p, _ = run(name, ancestor, group, special, shared + i * special)
        save(
            root / f"policy-{name}.npz",
            gene=gene,
            **{f"a{j}": x for j, x in enumerate(jax.tree.leaves(p))},
        )
        record = {"gene": gene.tolist(), "slot": slot}
        for test, jitter in [("nominal", 0.0), ("tolerance", 0.10)]:
            report = evaluate(env, p, plan(group, 1.0, jitter), n, frames, 88731, True)
            record[test] = {"summary": summary(report), "tasks": report}
            print(name, test, summary(report))
        result["finalists"][name] = record
    tmp = root / "results.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("results.json", json.dumps(result, allow_nan=False))
        for name in names:
            z.write(root / f"policy-{name}.npz", f"policy-{name}.npz")
    tmp.replace(dest)
    print("Complete.", dest)


if __name__ == "__main__":
    main()
