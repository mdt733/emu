"""Birth-locked, two-axis physical scaffolding. No actor inputs or rewards."""
import numpy as np

PROFILE = 'scaffold-adaptive'
TRANSFER_PROFILE = 'scaffold-transfer'
ADAPTIVE_PROFILES = (PROFILE, TRANSFER_PROFILE)
LEVELS = 4
CODES = 25
MIN_ATTEMPTS = 20
PASS_RATE = .60
RELATIVE_RATE = .80
CONFIRMATIONS = 2
REPAIR_RATE = .40
KEY = 'skill_scaffold_table'
GATES = ('approach', 'first_contact', 'first_support', 'each_foot_five', 'traversed', 'mission', 'survived')


def pack_table(value=None):
    a = np.asarray(np.zeros((6, 3)) if value is None else value, dtype=np.float64)
    if (a.shape != (6, 3) or not np.isfinite(a).all() or
            np.any(a != np.floor(a)) or np.any(a < 0) or
            np.any(a[:, :2] > LEVELS) or np.any(a[:, 2] > 1000)):
        raise ValueError('Invalid adaptive scaffold table')
    return a.astype(np.float32).reshape(-1)


def birth_code(xp, ids, draw, table):
    table = table.reshape((6, 3)).astype(xp.int32)
    u, f, g = table[xp.clip(ids.astype(xp.int32)-6, 0, 5)].T
    # 35% baseline, 15% lower up, 15% lower forward, 35% zero.
    uu = xp.where((draw >= .35) & (draw < .50), xp.maximum(u-1, 0), u)
    ff = xp.where((draw >= .50) & (draw < .65), xp.maximum(f-1, 0), f)
    return xp.where((ids >= 6) & (ids < 12),
                    g*CODES + xp.where(draw >= .65, 0, uu*5+ff), -1)


def decode(xp, code):
    code = xp.maximum(code, 0).astype(xp.int32)
    return (code % CODES // 5 / 4., code % 5 / 4.)


def terminal_counts(metrics):
    """Only completed lives; keys encode case, exact birth generation/dose."""
    done = np.asarray(metrics['episode_done']) > .5
    ids = np.asarray(metrics['skill_uphill_id'])[done].astype(int)
    codes = np.asarray(metrics['skill_scaffold_birth_code'])[done].astype(int)
    take = (ids >= 6) & (ids < 12)
    if np.any(codes[take] < 0) or np.any(codes[~take] != -1):
        raise ValueError('Invalid scaffold birth identity')
    survived = np.asarray(metrics['episode_fell'])[done] < .5
    verdicts = [np.asarray(metrics['skill_stair_'+k])[done] > .5 for k in GATES[:5]]
    verdicts += [survived & verdicts[-1], survived]
    out = {}
    # At most a few distinct dose pairs per case/generation.
    for case, code in set(zip(ids[take]-6, codes[take])):
        sel = take & (ids == case+6) & (codes == code)
        out[(int(case), int(code))] = [int(sel.sum())] + [int((sel & v).sum()) for v in verdicts]
    return out


class AdaptiveScaffold:
    SCHEMA = 'emu_adaptive_scaffold_v1'

    def __init__(self):
        self.table = [[4, 4, 0] for _ in range(6)]
        self.pending = [{} for _ in range(6)]
        self.confirm = [{} for _ in range(6)]
        self.history = [[] for _ in range(6)]
        self.regressions = [0]*6

    def packet(self):
        return [row[:] for row in self.table]

    def observe(self, counts):
        for (case, code), values in counts.items():
            u, f, g = self.table[case]
            if code // CODES != g:
                continue  # Old lives are recorded but never vote on new doses.
            dose = code % CODES
            if dose not in self.candidates(u, f) | {u*5+f}:
                raise ValueError('Unregistered adaptive scaffold dose')
            n, k = values[0], values[6]  # mission = survived AND traversed
            cell = self.pending[case].setdefault(str(dose), [0, 0])
            cell[0] += n
            cell[1] += k
        decisions = []
        for case, (u, f, g) in enumerate(self.table):
            base = u*5+f
            pending = self.pending[case]
            candidates = self.candidates(u, f)
            if not all(pending.get(str(d), [0, 0])[0] >= MIN_ATTEMPTS for d in candidates | {base}):
                continue
            base_n, base_k = pending[str(base)]
            self.regressions[case] = self.regressions[case]+1 if base_k/base_n < REPAIR_RATE else 0
            repair = bool(self.history[case]) and self.regressions[case] >= CONFIRMATIONS
            ready = []
            for d in sorted(candidates):
                n, k = pending[str(d)]
                good = k/n >= PASS_RATE and k/n >= RELATIVE_RATE*base_k/base_n
                key = str(d)
                self.confirm[case][key] = self.confirm[case].get(key, 0)+1 if good else 0
                if self.confirm[case][key] >= CONFIRMATIONS:
                    ready.append(d)
            # Prefer proven zero; otherwise choose the stronger one-axis probe.
            winner = min(ready, key=lambda d: (d != 0, -pending[str(d)][1]/pending[str(d)][0], d)) if ready else base
            if repair:
                old_u, old_f = self.history[case].pop()
                winner = old_u*5+old_f
            elif winner != base:
                self.history[case].append([u,f])
            event = dict(case=case, generation=g, old=[u, f], new=[winner//5, winner%5],
                         repair=repair,
                         block={k:v[:] for k,v in pending.items()}, confirmations=dict(self.confirm[case]))
            decisions.append(event)
            self.pending[case] = {}  # non-overlapping evidence blocks
            if winner != base:
                self.table[case] = [winner//5, winner%5, g+1]
                self.confirm[case] = {}
                self.regressions[case] = 0
        return decisions

    @staticmethod
    def candidates(u, f):
        base = u*5+f
        return {0, max(0,u-1)*5+f, u*5+max(0,f-1)} - {base}

    def state_dict(self, step):
        return dict(schema=self.SCHEMA, step=int(step), table=self.packet(),
                    pending=[{k:v[:] for k,v in p.items()} for p in self.pending],
                    confirm=[dict(p) for p in self.confirm],
                    history=[[r[:] for r in h] for h in self.history], regressions=self.regressions[:])

    @classmethod
    def from_state_dict(cls, state, step):
        if not isinstance(state, dict) or state.get('schema') != cls.SCHEMA or state.get('step') != int(step):
            raise ValueError('Missing or mismatched scaffold teacher checkpoint')
        out = cls()
        out.table = pack_table(state['table']).reshape(6,3).astype(int).tolist()
        if any(len(state[k]) != 6 for k in ('pending','confirm','history','regressions')):
            raise ValueError('Invalid teacher checkpoint cases')
        for i, (u, f, _) in enumerate(out.table):
            valid = {str(d) for d in cls.candidates(u, f) | {u*5+f}}
            for k, v in state['pending'][i].items():
                if k not in valid or len(v) != 2 or any(type(x) is not int for x in v) or not 0 <= v[1] <= v[0]:
                    raise ValueError('Invalid pending dose counts')
                out.pending[i][k] = v[:]
            for k, v in state['confirm'][i].items():
                if k not in valid or type(v) is not int or not 0 <= v < CONFIRMATIONS:
                    raise ValueError('Invalid dose confirmations')
                out.confirm[i][k] = v
            h = state['history'][i]
            if any(len(r)!=2 or any(type(x) is not int or not 0<=x<=LEVELS for x in r) for r in h):
                raise ValueError('Invalid repair history')
            n = state['regressions'][i]
            if type(n) is not int or n<0:
                raise ValueError('Invalid repair count')
            out.history[i] = [r[:] for r in h]
            out.regressions[i] = n
        return out
