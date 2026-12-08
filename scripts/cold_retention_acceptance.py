"""Mandatory real protected PPO acceptance before either cold student."""
from scripts.ks150_abc_school import call,read,write_new
from scripts.studio_eta import timed_stage
def protected_acceptance(root,commit):
    p=root/"acceptance"/"retention.json"
    args=["-m","scripts.smoke_gpu_carpet","--worlds","4096","--device","cuda","--prisms","--ppo","--full-update","--stair-survival-curriculum","--live-recovery-smoke","--live-uphill-smoke","--benchmark-updates","12","--uphill-profile","scaffold-transfer","--recovery-reference-share",".50","--recovery-practice-share",".25","--movement-lab-smoke","--retention-smoke","--cold-retention-smoke"]
    want=dict(source_commit=commit,args=args)
    if p.is_file():
        if read(p)!=want:raise RuntimeError("Cold retention acceptance changed")
        return
    with timed_stage("acceptance","protected cold school"):call(*args)
    write_new(p,want)
