import csv
import json
import http.client
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from pathlib import Path
from scripts import studio
from scripts.momentum_progress import ACTORS, BATCHES, RESULT, CASES, SEEDS, REPS, write_status, diagnostic_cells
from scripts.studio_progress import progress
from scripts.studio_eta import forecast

def test_momentum_manifest_and_measured_progress(tmp_path):
    root=tmp_path/"study";root.mkdir()
    m=studio.manifest(json.dumps(dict(schema="emu.launch.v1",id="climbing-momentum-v1",title="Momentum diagnostic",description="Frozen",module="scripts.climbing_momentum",args=["--output","{study_root}","--parent-root","{parent_root}"],parent_study="parent",result=RESULT,worlds=98,students=list(ACTORS),parent_step=0,target_step=BATCHES,profile="h40-spring-only")))
    assert m["module"]=="scripts.climbing_momentum"
    assert m["students"]==list(ACTORS) and m["target_step"]==BATCHES
    focus=dict(root=str(root),commit="a"*40,manifest=m)
    p=progress(focus,[],"",True)
    assert p["diagnostic"] and p["training_done"]==0 and p["training_total"]==16
    provisional=forecast(focus,[],p,"",tmp_path,now=100.)
    assert provisional["remaining_seconds"]>0 and provisional["rate"] is None
    assert provisional["sample_counts"]=={"batches":0} and "Provisional" in provisional["note"]
    q=dict(source_commit=focus["commit"],finished={CASES[0][0]:dict(kind="exam",seconds=10.)},
           current=CASES[1][0],started=100.)
    write_status(root,q)
    p=progress(focus,[],"",True)
    assert p["student_steps"][ACTORS[0]]==1 and p["done"]==1
    eta=forecast(focus,[],p,"",tmp_path,now=105.)
    assert eta["remaining_seconds"]>0 and eta["rate"]==19.6
    assert [x["name"] for x in eta["timeline"]]==list(ACTORS)
    assert p["trials_done"]==196 and p["trials_total"]==3136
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

def test_sealed_cells_and_unsafe_traversal(tmp_path):
    name=ACTORS[0];folder=tmp_path/name;folder.mkdir()
    focus=dict(root=str(tmp_path),commit="a"*40)
    q=dict(source_commit=focus["commit"],finished={},current=None,started=None)
    write_status(tmp_path,q)
    rows=[]
    for seed in SEEDS:
        for rep in range(REPS):
            rows.append(dict(actor=name,batch=0,height_mm=80,vx_mps=.4,seed=seed,rep=rep,
                lead_foot_top=1,both_feet_top_five=1,survived=1,trace_safe=int(rep!=0),
                lab_near_traversal=1,traversed_5frame=1,approach_tail_vx=.31))
    with (folder/"worlds.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows+rows[:1])
    assert diagnostic_cells(focus)[name]==[]
    q["finished"]={CASES[0][0]:dict(kind="exam",seconds=10.)}
    write_status(tmp_path,q)
    c=diagnostic_cells(focus)[name][0]
    assert c["n"]==14 and c["lead"]==14 and c["strict"]==12 and c["near"]==12
    assert abs(c["approach_vx"]-.31)<1e-9
    assert diagnostic_cells({**focus,"commit":"b"*40})=={}

def test_studio_recordings_route_same_origin_and_actor_validation(tmp_path):
    root=tmp_path/"climbing-momentum-v1-test";root.mkdir()
    m=studio.manifest(json.dumps(dict(schema="emu.launch.v1",id="climbing-momentum-v1",title="Momentum diagnostic",description="Frozen",module="scripts.climbing_momentum",args=["--output","{study_root}","--parent-root","{parent_root}"],parent_study="parent",result=RESULT,worlds=98,students=list(ACTORS),parent_step=0,target_step=BATCHES,profile="h40-spring-only")))
    focus=dict(root=str(root),manifest=m,commit="a"*40)
    fake=SimpleNamespace(study_base=tmp_path,monitor=False,lock=threading.RLock(),job=focus,selected=focus,token="test")
    server=ThreadingHTTPServer(("127.0.0.1",0),studio.handler(fake,0))
    port=server.server_port
    server.RequestHandlerClass=studio.handler(fake,port)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    def get(path):
        conn=http.client.HTTPConnection("127.0.0.1",port,timeout=5)
        try:
            conn.request("GET",path);r=conn.getresponse();return r.status,r.getheader("Content-Security-Policy"),r.read()
        finally:conn.close()
    try:
        code,csp,body=get("/")
        assert code==200 and b'id="etaRemaining"' in body and b'id="momentumMatrix"' in body
        assert "frame-src 'self'" in csp and "frame-ancestors 'none'" in csp
        code,csp,body=get("/recordings?embed=1&actor=school-180M&height=80&speed=.4")
        assert code==200 and "frame-ancestors 'self'" in csp and b"Recorded movement" in body
        assert get("/recordings?embed=1&actor=unknown")[0]==400
    finally:server.shutdown();server.server_close();thread.join(timeout=5)
