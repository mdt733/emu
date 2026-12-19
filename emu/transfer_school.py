"""First-lip curriculum. No target geometry or teacher state enters actor inputs."""

import csv
import numpy as np

from .adaptive_scaffold import AdaptiveScaffold, CODES
from .school import HEIGHTS

GATES = ("commit", "place", "transfer", "both", "recover")
WINDOW = 32


def advance(
    xp,
    previous,
    ids,
    target,
    bonus,
    top,
    xy,
    vx,
    heading,
    gravity,
    support,
    bad,
    failed,
):
    """Single-life cumulative contacts, highest milestone, clean exit streak, reversal."""
    counts, old, streak, turned = previous
    turned = turned | (xp.cos(heading) <= 0)
    clean = (ids >= 6) & ~failed & ~turned & (gravity >= 0.85) & (bad < 0.5)
    moving = clean & (vx > 0.05) & (support >= 0.5)
    x = xy[:, 0]
    contact = top & clean[:, None]
    counts = xp.minimum(2, counts + contact.astype(xp.int32))
    placed = xp.any(counts >= 2, axis=1)
    committed = moving & (x >= 0.95) & (xp.abs(heading) <= 0.6)
    over = placed & (x >= 1.06) & xp.any(contact, axis=1)
    both = (over | (old >= 3)) & xp.all(counts >= 2, axis=1) & clean
    exit_ok = (
        both & clean & (vx > 0.05) & (x >= 1.35) & (xp.abs(xy[:, 1] - 0.5) <= 0.35)
    )
    streak = xp.where(exit_ok, streak + (support >= 0.5).astype(xp.int32), 0)
    reached = xp.where(
        streak >= 8,
        5,
        xp.where(
            both, 4, xp.where(over, 3, xp.where(placed, 2, committed.astype(xp.int32)))
        ),
    )
    phase = xp.maximum(old, reached)
    # A single bounded payment per life. Later phases subsume earlier ones.
    paid = clean & (old < target) & (phase >= target)
    return (counts, phase, streak, turned), xp.where(paid, bonus, 0.0)


class TransferTeacher(AdaptiveScaffold):
    """Separate evidence for withdrawing assistance and selecting unaided lessons."""

    SCHEMA = "emu_transfer_teacher_v1"

    def __init__(self):
        super().__init__()
        self.hist = np.zeros((6, 6), dtype=np.int64)
        self.stage = np.zeros(6, dtype=np.int32)
        self.priority = np.ones(6)
        self.rounds = np.zeros(6, dtype=np.int64)

    def packet_into(self, params):
        weights = 1 / 12 + 0.5 * self.priority / self.priority.sum()
        for i, stage in enumerate(self.stage):
            params[f"skill_uphill_weight_{i}"] = float(weights[i])
            params[f"skill_uphill_stage_{i}"] = int(stage)
            params[f"skill_uphill_bonus_{i}"] = 2.0 if stage else 0.0
        return weights

    def state_dict(self, step):
        return dict(
            super().state_dict(step),
            hist=self.hist.tolist(),
            stage=self.stage.tolist(),
            priority=self.priority.tolist(),
            rounds=self.rounds.tolist(),
        )

    @classmethod
    def from_state_dict(cls, state, step):
        out = super().from_state_dict(state, step)
        for key in ("hist", "stage", "priority", "rounds"):
            arr = np.asarray(state[key])
            if (
                arr.shape != getattr(out, key).shape
                or not np.isfinite(arr).all()
                or np.any(arr < 0)
                or (key == "priority" and np.any(arr < 1))
                or (key != "priority" and np.any(arr != np.floor(arr)))
                or (key == "stage" and np.any(arr > 5))
            ):
                raise ValueError("Invalid transfer teacher " + key)
            setattr(out, key, arr.astype(getattr(out, key).dtype))
        return out

    def lessons(self, m, step, run, coach):
        ids = np.asarray(m["skill_uphill_id"])
        end = (ids >= 6) & (m["episode_done"] > 0.5)
        cases = ids[end].astype(int) - 6
        codes = m["skill_scaffold_birth_code"][end].astype(int)
        phase = m["transfer_phase"][end].astype(int)
        recovered = (
            (phase == 5)
            & (m["episode_fell"][end] < 0.5)
            & ~m["transfer_turn"][end].astype(bool)
        )
        phase = np.where((phase == 5) & ~recovered, 4, phase)
        counts = {}
        for case, code in set(zip(cases.tolist(), codes.tolist())):
            mask = (cases == case) & (codes == code)
            # AdaptiveScaffold uses attempt count and column 6 for dose decisions.
            counts[case, code] = (
                [int(mask.sum())]
                + [int((phase[mask] >= i).sum()) for i in range(1, 6)]
                + [
                    int(recovered[mask].sum()),
                    int((m["episode_fell"][end][mask] < 0.5).sum()),
                ]
            )
        decisions = self.observe(counts)
        unaided = codes % CODES == 0
        hist = np.bincount(cases[unaided] * 6 + phase[unaided], minlength=36).reshape(
            6, 6
        )
        self.hist += hist
        for i, block in enumerate(self.hist):
            n = block.sum()
            if n < WINDOW:
                continue
            # Later gates compete on failure given a chance to try.
            self.stage[i] = missing_stage(block) if coach and block[5] / n < 0.75 else 0
            if coach:
                self.priority[i] = 1 + 3 * (1 - block[5] / n)
            self.rounds[i] += 1
            block.fill(0)
        weights = self.packet_into({})
        stage = m["skill_uphill_birth_stage"]
        exposure = np.bincount(stage.ravel().astype(int), minlength=6)[1:]
        mixed = m.get("mixed_world", np.zeros_like(ids, dtype=bool))
        if np.any(mixed & (ids >= 0)):
            raise ValueError("Ordinary terrain leaked into stair practice")
        with (run / "exposure.csv").open("a", newline="") as f:
            writer = csv.writer(f)
            if not f.tell():
                writer.writerow(["step", "mixed_frames", "mixed_episodes", *GATES])
            writer.writerow(
                [
                    step,
                    mixed.sum(),
                    (mixed & (m["episode_done"] > 0.5)).sum(),
                    *exposure,
                ]
            )
        path = run / "transfer.csv"
        with path.open("a", newline="") as f:
            writer = csv.writer(f)
            if not f.tell():
                writer.writerow(
                    [
                        "step",
                        "mm",
                        "attempts",
                        "unaided",
                        "miss",
                        *GATES,
                        "round",
                        "next_stage",
                        "weight",
                        "assigned",
                        "paid",
                    ]
                )
            for i, h in enumerate(HEIGHTS):
                paid = (ids == i + 6) & (m["transfer_paid"] > 0)
                writer.writerow(
                    [
                        step,
                        h,
                        int((cases == i).sum()),
                        hist[i].sum(),
                        *hist[i],
                        self.rounds[i],
                        self.stage[i],
                        weights[i],
                        ((ids == i + 6) & (m["skill_uphill_birth_stage"] > 0)).sum(),
                        paid.sum(),
                    ]
                )
        return decisions


def save_examples(run, step, m, raw_obs):
    """Retain bounded PPO snippets ending at unaided recovery, never evaluation rows."""
    take = (
        m["transfer_new"]
        & (m["skill_uphill_id"] >= 10)
        & (m["skill_scaffold_birth_code"] % CODES == 0)
    )
    for case in (10, 11):
        hits = np.argwhere(take & (m["skill_uphill_id"] == case))
        if not len(hits):
            continue
        t, w = hits[-1]
        # Restrict to this rollout and this life, never cross a reset boundary.
        prior = np.flatnonzero(m["episode_done"][:t, w])
        start = int(prior[-1] + 1) if len(prior) else 0
        span = slice(start, t + 1)
        obs = np.asarray(raw_obs.reshape((*take.shape, -1))[:, w])[span]
        path = run / f"recovery-{HEIGHTS[case - 6]}mm.npz"
        temp = path.with_suffix(".part")
        with temp.open("wb") as f:
            np.savez_compressed(
                f,
                obs=obs,
                action=m["transfer_action"][span, w],
                phase=m["transfer_phase"][span, w],
                step=step,
                world=w,
            )
        temp.replace(path)


def verify_lessons(rows, steps, coach):
    # On resume only the last observation for each update and height counts.
    records = {(int(r["step"]), int(r["mm"])): r for r in rows}
    if set(records) != {(s, h) for s in steps for h in HEIGHTS}:
        raise ValueError("Missing transfer lesson evidence")
    for h in HEIGHTS:
        group = [records[s, h] for s in steps]
        if not sum(int(r["unaided"]) for r in group):
            raise ValueError(f"No unaided practice at {h} mm")
    for r in records.values():
        if sum(int(r[k]) for k in ("miss", *GATES)) != int(r["unaided"]):
            raise ValueError("Inconsistent transfer outcomes")
        if not coach and (
            int(r["paid"])
            or int(r["next_stage"])
            or not np.isclose(float(r["weight"]), 1 / 6)
        ):
            raise ValueError("Coaching escaped into uniform control")
    if coach and not any(int(r["assigned"]) for r in records.values()):
        raise ValueError("No targeted lessons were delivered")


def lesson_report(root, labels):
    lines = [
        "## Unaided training attempts",
        "",
        "Each attempt appears once at its highest milestone. Only recover requires survival to episode end.",
        "The target is the final focus. Each skill also gets a protected share. Payments include assisted practice.",
        "",
        "| Student | mm | Miss | Commit | Place | Transfer | Both | Recover | Target | Payments |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for name in labels:
        path = root / "runs" / name / "transfer.csv"
        if not path.exists():
            continue
        with path.open() as f:
            records = {(int(r["step"]), int(r["mm"])): r for r in csv.DictReader(f)}
        for h in HEIGHTS:
            group = [records[key] for key in sorted(records) if key[1] == h]
            totals = [sum(int(r[k]) for r in group) for k in ("miss", *GATES, "paid")]
            stage = ("none", *GATES)[int(group[-1]["next_stage"])]
            lines.append(
                f"| {name} | {h} | "
                + " | ".join(map(str, totals[:-1]))
                + f" | {stage} | {totals[-1]} |"
            )
    return lines + [""]


def missing_stage(block):
    """Conditional failure with two pseudo-successes and two pseudo-failures."""
    reached = np.cumsum(block[::-1])[::-1][:-1]
    rates = (block[:5] + 2) / (reached + 4)
    return int(np.argmax(np.where(reached >= 4, rates, -1))) + 1


def assign_stage(xp, ids, focus, draw):
    # Reserve 10% of births per skill. The other half target the current bottleneck.
    # A zero focus leaves the unreserved half free of extra reward.
    target = xp.where(draw < 0.5, 5 - xp.floor(draw * 10).astype(xp.int32), focus)
    stage = xp.where(ids >= 6, target, 0).astype(xp.int32)
    return stage, xp.where(stage > 0, 2.0, 0.0)


def mixed_worlds(xp, seed, academy, reference, clean, cross):
    from .terrain_carpet_mjx import hash_float

    return (
        ~academy
        & (reference < 0)
        & ~clean
        & ~cross
        & (hash_float(xp, 0, 0, seed, 811) < 0.25)
    )


def varied_envelope(xp, seed, mask, slope, up, down):
    from .terrain_carpet_mjx import hash_float

    # The generator scales steps up to 1.5x with up to 10% additional jitter.
    # Keep ordinary practice under its 40 mm ceiling.
    def draw(salt):
        return hash_float(xp, 0, 0, seed, salt)

    return (
        xp.where(mask, 2.0 + 6.0 * draw(812), slope),
        xp.where(mask, 0.006 + 0.018 * draw(813), up),
        xp.where(mask, 0.006 + 0.018 * draw(814), down),
    )


def verify_exposure(rows, steps, coach):
    index = {int(r["step"]): r for r in rows}
    if set(index) != set(steps):
        raise ValueError("Missing curriculum exposure")
    totals = [
        sum(int(row[k]) for row in index.values())
        for k in ("mixed_frames", "mixed_episodes", *GATES)
    ]
    if not all(totals[:2]) or any(bool(n) != coach for n in totals[2:]):
        raise ValueError(
            "Missing mixed terrain or incorrect protected skill assignments"
        )
