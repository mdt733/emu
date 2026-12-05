"""Diagnostic-only teacher forces. No torque, motor override or actor input."""
MODES=("control","unload","engage")
RELEASE_FRAME=150
UP_BW=.25
FORWARD_BW=.15
TARGET_VX=.25

def envelope(xp,i):
    # Twenty-five frame rise, 75 plateau, 50 frame fade.
    return xp.clip(xp.minimum(i/25.,(RELEASE_FRAME-i)/50.),0.,1.)

def scaffold_force(xp,i,vx,live,bw,mode):
    if mode not in MODES:raise ValueError("Unknown scaffold mode")
    gain=xp.where(live,envelope(xp,i),0.)
    zero=xp.zeros_like(vx)
    if mode=="control":return xp.stack((zero,zero,zero),axis=1)
    z=UP_BW*bw*gain
    x=FORWARD_BW*bw*gain*xp.clip((TARGET_VX-vx)/TARGET_VX,0.,1.) if mode=="engage" else zero
    return xp.stack((x,zero,z),axis=1)
