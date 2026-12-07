import json
from pathlib import Path
from scripts import studio
from scripts.momentum_progress import ACTORS, BATCHES, RESULT, CASES, write_status
from scripts.studio_progress import progress
from scripts.studio_eta import forecast

def test_momentum_manifest_and_measured_progress(tmp_path):
    root=tmp_path/"study";root.mkdir()
    m=studio.manifest((Path(studio.__file__).resolve().parents[1]/"launch.json").read_text())
    assert m["module"]=="scripts.climbing_momentum"
    assert m["students"]==list(ACTORS) and m["target_step"]==BATCHES
    focus=dict(root=str(root),commit="a"*40,manifest=m)
    p=progress(focus,[],"",True)
    assert p["diagnostic"] and p["training_done"]==0 and p["training_total"]==16
    assert forecast(focus,[],p,"",tmp_path) is None
    q=dict(source_commit=focus["commit"],finished={CASES[0][0]:dict(kind="exam",seconds=10.)},
           current=CASES[1][0],started=100.)
    write_status(root,q)
    p=progress(focus,[],"",True)
    assert p["student_steps"][ACTORS[0]]==1 and p["done"]==1
    eta=forecast(focus,[],p,"",tmp_path,now=105.)
    assert eta["remaining_seconds"]>0
    q["finished"]={n:dict(kind=k,seconds=10.) for n,k in CASES}
    q.update(current=None,started=None)
    write_status(root,q)
    p=progress(focus,[],"",True)
    assert p["phase"]=="Packaging results" and p["sealed"]==4
    (root/RESULT).touch()
    assert progress(focus,[],"",False)["phase"]=="Complete"
    q["source_commit"]="b"*40
    (root/RESULT).unlink()
    write_status(root,q)
    assert progress(focus,[],"",False)["done"]==0
