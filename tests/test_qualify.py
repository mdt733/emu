import hashlib
import zipfile

import pytest

from scripts import qualify as q


def test_freeze_from_original_archive_and_detect_change(tmp_path, monkeypatch):
    data = b"frozen actor"
    monkeypatch.setitem(q.ACTORS, "student", ("h40-spring-only", hashlib.sha256(data).hexdigest()))
    with zipfile.ZipFile(tmp_path/"results-emu-gen2.zip", "w") as z:
        z.writestr("coach-735.emupolicy", data)
    target = tmp_path/"copy"
    q.freeze(tmp_path, target)
    assert target.read_bytes() == data
    target.write_bytes(b"changed")
    with pytest.raises(ValueError):
        q.freeze(tmp_path, target)


def test_general_checks_are_independent_of_stair_target():
    a = dict(finishes=69, pushed=43, robust=8, survival=233)
    b = dict(finishes=125, pushed=78, robust=17, survival=369)
    d = dict(gates=dict(effort=True), trails=dict(champion=a, student=b), target80=False)
    assert all(q.checks(d).values())
    d.update(target80=True)
    b.update(robust=8)
    assert not q.checks(d)["triples"]
    d["gates"]["effort"] = False
    assert not q.checks(d)["benchmark"]


def test_workers_use_fresh_blocks(tmp_path, monkeypatch):
    calls = []
    for obj, key in [(q.gen2,"SEEDS"), (q.gen2.exam,"SEEDS"), (q.trails,"SEED"), (q.trails,"ROUTES")]:
        monkeypatch.setattr(obj, key, getattr(obj, key))
    old = set(q.gen2.SEEDS + q.gen2.exam.SEEDS + (q.trails.SEED, 62021))
    routes = set(q.trails.ROUTES.values())
    q.configure()
    assert routes.isdisjoint(q.trails.ROUTES.values())
    assert old.isdisjoint(q.gen2.SEEDS + q.gen2.exam.SEEDS + (q.trails.SEED, q.gen2.PULSE_SEED))
    def fake(root, name, module, *args):
        calls.append((name, module, args))
        for f in ["worlds.csv", "first100.npz", "challenge.csv", "trails.csv", "pulse.zip",
                  *[f"review-{s}.npz" for s in q.gen2.exam.SEEDS]]:
            (root/"champion"/f).touch()
    monkeypatch.setattr(q.gen2, "call", fake)
    for _ in range(2):
        q.gen2.run_exam(tmp_path, "champion", q.gen2.BASE, qualification=True)
    assert len(calls) == 4
    assert all(module == "scripts.qualify" for _,module,_ in calls[:3])
    assert calls[-1][2][-1] == q.gen2.PULSE_SEED


def test_summary_keeps_scores_and_omits_weights_and_traces(tmp_path):
    for file in ("qualification.json", "decision.json", "report.md", "summary.csv",
                 "coach-735.emupolicy"):
        (tmp_path/file).write_text(file)
    for name in q.ACTORS:
        folder = tmp_path/name
        folder.mkdir()
        for file in ("challenge.csv", "trails.csv", "worlds.csv", "first100.npz"):
            (folder/file).write_text(name)
        with zipfile.ZipFile(folder/"pulse.zip", "w") as pulse:
            for file in ("manifest.json", "summary.json", "worlds.csv"):
                pulse.writestr(file, name)
    target = q.share_summary(tmp_path)
    with zipfile.ZipFile(target) as z:
        assert z.read("student/pulse/worlds.csv") == b"student"
        assert z.read("champion/trails.csv") == b"champion"
        assert all(n.endswith((".json", ".md", ".csv")) for n in z.namelist())
    assert (tmp_path/"coach-735.emupolicy").exists()
