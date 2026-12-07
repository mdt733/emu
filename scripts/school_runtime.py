"""Common local GPU acceptance and subprocess logging."""
import subprocess
from scripts.ks150_abc_school import call,read,write_new
from scripts.studio_eta import timed_stage

def acceptance(root,commit,tall_school=False):
    seal=root/"acceptance"/"combined.json"
    args=["-m","scripts.smoke_gpu_carpet","--worlds","4096","--device","cuda","--prisms","--ppo",
          "--full-update","--stair-survival-curriculum","--live-recovery-smoke","--live-uphill-smoke",
          "--benchmark-updates","12","--uphill-profile","scaffold-transfer",
          "--recovery-reference-share",".50","--recovery-practice-share",".25"]
    variants=[args,args+["--movement-lab-smoke"]]
    if tall_school:variants.append(args+["--movement-lab-smoke","--school-tall-smoke"])
    want=dict(source_commit=commit,args=args,variants=variants)
    if seal.exists():
        if read(seal)!=want:raise RuntimeError("Acceptance receipt changed")
        return
    seal.parent.mkdir(exist_ok=True)
    print("PRECHECK: both mature lesson families, 12 updates",flush=True)
    with timed_stage("acceptance","study"):
        for variant in variants:call(*variant)
    write_new(seal,want)

def logged_call(log,*args):
    from scripts.ks150_abc_school import env_for,REPO
    import sys
    command=[sys.executable,*map(str,args)]
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open("a") as fp:
        proc=subprocess.Popen(command,cwd=REPO,env=env_for(),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in proc.stdout:
            fp.write(line);fp.flush();print(line,end="",flush=True)
        if proc.wait()!=0:raise subprocess.CalledProcessError(proc.returncode,command)

