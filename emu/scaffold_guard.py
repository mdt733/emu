"""Experiment abort guard, NOT a reward, teacher gate or model promotion."""
def catastrophic_lesson_failure(cells,assisted_period):
    def total(prefix,gate,cases):
        pairs=[cells.get(f"{prefix}/{gate}/{i}",(0,0)) for i in cases]
        return sum(x[0] for x in pairs),sum(x[1] for x in pairs)
    if assisted_period:
        n,a=total("practice_uphill","approach",(0,1))
        ns,s=total("practice_uphill","survived",(0,1))
        if n!=ns:raise ValueError("Mismatched easy lesson counters")
        if n>=40 and a/n<.05 and s/n<.05:
            return f"easy practice catastrophic: {a}/{n} approach, {s}/{n} survive"
    n,s=total("reference_uphill","survived",range(6))
    if n>=100 and s/n<.20:
        return f"unassisted reference catastrophic: {s}/{n} survive"
    return None
