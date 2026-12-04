"""Teacher-only temporary physical assistance during real PPO.

No actor feature, motor override, reward bonus or change to ordinary lessons.
Registered fork age, not process elapsed time, controls the fade.
"""
PROFILES=("scaffold-control","scaffold-train")
PARENT_STEP=120061952
UPDATE_STEPS=4096*32
HOLD_END=PARENT_STEP+120*UPDATE_STEPS
ZERO_STEP=PARENT_STEP+240*UPDATE_STEPS
FINAL_STEP=PARENT_STEP+320*UPDATE_STEPS
RELEASE_AGE=200
UP_BW=.50
FORWARD_BW=.20

def school_gain(step,profile):
    if profile not in PROFILES:raise ValueError("Unknown scaffold school profile")
    if profile=="scaffold-control":return 0.
    return min(1.,max(0.,(ZERO_STEP-step)/(ZERO_STEP-HOLD_END)))

def episode_gain(xp,age):
    return xp.clip(xp.minimum(age/25.,(RELEASE_AGE-age)/50.),0.,1.)

def lesson_force(xp,ids,age,vx,command,gain,bw):
    practice=(ids>=6)&(ids<12)
    dose=xp.where(practice,episode_gain(xp,age)*gain,0.)
    # World-frame forward force helps only against a forward speed shortfall.
    forward=xp.clip((command-vx)/xp.maximum(command,.10),0.,1.)
    return xp.stack((FORWARD_BW*bw*dose*forward,xp.zeros_like(vx),UP_BW*bw*dose),axis=1)
