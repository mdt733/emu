"""Legacy Studio ETA compatibility, with console fallback.

Never replace the old controller or touch its GPU/control lock. A monitor
is optional: the original live console also receives forecasts on real
progress changes, even if the browser cannot connect to port 8772.
"""
from contextlib import contextmanager
import json
import re
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from urllib.request import build_opener, ProxyHandler, Request


def studio_state(checkout):
    checkout=Path(checkout).resolve()
    if (checkout.parent.name!="checkouts" or len(checkout.name)!=40 or
            any(c not in "0123456789abcdef" for c in checkout.name)):
        return None
    state=checkout.parent.parent
    if not (state/"selection.json").is_file() or not (state/"gpu.lock").is_file():
        return None
    return state


def companion_command(checkout, env):
    rev=env.get("EMU_STUDIO_UI_REV")
    if rev in ("momentum-v1","studio-dashboard-v2"):return None
    if rev=="school-v1":
        try:is_momentum=json.loads((Path(checkout)/"launch.json").read_text()).get("module")=="scripts.climbing_momentum"
        except (OSError,ValueError):is_momentum=False
        if not is_momentum:return None
    if rev=="eta-v7-nn-scaffold":
        try:is_school=json.loads((Path(checkout)/"launch.json").read_text()).get("module")=="scripts.consolidated_school"
        except (OSError,ValueError):is_school=False
        if not is_school:return None
    state=studio_state(checkout)
    if state is None: return None
    checkout=Path(checkout).resolve()
    common=Path(subprocess.check_output(
        ["git","rev-parse","--path-format=absolute","--git-common-dir"],
        cwd=checkout,text=True).strip())
    if common.name!=".git": return None
    return [sys.executable,"-m","scripts.studio","--repo",str(common.parent),
            "--state",str(state),"--monitor","--port","8772"]


def duration(seconds):
    seconds=max(0,round(seconds))
    return f"{seconds//3600}h {seconds%3600//60:02d}m" if seconds>=3600 else f"{seconds//60}m {seconds%60:02d}s"


def console_forecasts(stop,checkout,state,root,proc):
    try:
        from scripts.studio import student_data,tail,manifest
        from scripts.studio_progress import progress
        from scripts.studio_eta import forecast
        m=manifest((checkout/"launch.json").read_text())
        focus=dict(commit=checkout.name,root=str(Path(root).resolve()),manifest=m)
        log_path=state/(m["id"]+"-"+checkout.name[:12]+".log")
        opener=build_opener(ProxyHandler({}))
        ready=False; notified=False; started=time.monotonic()
        last=None; next_eta=0.
        while not stop.is_set():
            if proc is not None and not ready and not notified:
                if proc.poll() is not None:
                    print("STUDIO ETA monitor exited; console forecasts remain available",flush=True)
                    notified=True
                else:
                    try:
                        with opener.open("http://127.0.0.1:8772/",timeout=1) as response:
                            html=response.read(256000).decode("utf-8")
                        token=re.search(r'const token\s*=\s*["\']([A-Za-z0-9_-]+)["\']',html)
                        # Verify the live status API for this exact job.
                        if token and 'id="etaRemaining"' in html:
                            req=Request("http://127.0.0.1:8772/api/status",
                                        headers={"X-EMU-Token":token[1]})
                            with opener.open(req,timeout=2) as response:
                                status=json.load(response)
                            ready=((status.get("job") or {}).get("commit")==checkout.name
                                   and (status.get("progress") or {}).get("eta") is not None)
                    except (OSError,ValueError,UnicodeError): pass
                    if ready:
                        print("STUDIO ETA READY: open http://localhost:8772/ in your browser (no terminal); controls/results on 8770",flush=True)
                    elif time.monotonic()-started>20:
                        print("STUDIO ETA monitor not confirmed; use console forecasts or try http://localhost:8772/",flush=True)
                        notified=True
            if time.monotonic()>=next_eta:
                log=tail(log_path,limit=256000)
                rows=[student_data(Path(root),n,m["parent_step"],m["target_step"]) for n in m["students"]]
                s=progress(focus,rows,log,True)
                signature=(s["phase"],s["student"],s["done"],s["training_done"],s["sealed"])
                if signature!=last or s.get("diagnostic"):
                    e=forecast(focus,rows,s,log,state)
                    if e is not None:
                        pct=100*s["training_done"]/max(1,s["training_total"])
                        unit="diagnostic cases" if s.get("diagnostic") else "training"
                        finish=time.strftime("%H:%M",time.localtime(e["finish_unix"])) if e.get("finish_unix") else "complete"
                        rate=e.get("rate")
                        current=e.get("current_seconds")
                        grouped={}
                        for item in e.get("components",[]):
                            grouped[item["kind"]]=grouped.get(item["kind"],0.)+item["seconds"]
                        breakdown="; ".join(f"{kind} {duration(seconds)}" for kind,seconds in grouped.items())
                        print(f"STUDIO ETA | {pct:.1f}% {unit} | {s['phase']} {s['student'] or ''} | "
                              f"remaining {duration(e['remaining_seconds'])} | finish {finish} | "
                              f"range {duration(e['low_seconds'])}–{duration(e['high_seconds'])} | "
                              +(f"current phase {duration(current)} | " if current is not None else "")
                              +(f"{rate:,.0f} steps/s | " if rate else "")
                              +e["note"]+" | "+breakdown,flush=True)
                    last=signature
                next_eta=time.monotonic()+30.
            stop.wait(2.)
    except Exception as e:
        print("STUDIO ETA console forecast unavailable:",e,flush=True)


@contextmanager
def legacy_eta_monitor(root=None):
    proc=None; worker=None; stop=threading.Event()
    checkout=Path(__file__).resolve().parents[1]
    state=studio_state(checkout)
    try:
        cmd=companion_command(checkout,os.environ)
        if cmd:
            proc=subprocess.Popen(cmd,cwd=checkout,close_fds=True)
            print("STUDIO ETA: starting browser monitor http://localhost:8772/; forecasts also in this console",flush=True)
    except (OSError,subprocess.SubprocessError) as e:
        print("STUDIO ETA companion unavailable:",e,flush=True)
    if root is not None and state is not None:
        worker=threading.Thread(target=console_forecasts,args=(stop,checkout,state,root,proc),daemon=True)
        worker.start()
    try:
        yield
    finally:
        stop.set()
        if worker is not None: worker.join(timeout=3)
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            except ProcessLookupError:
                pass
