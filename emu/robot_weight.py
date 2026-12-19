"""Robot-only nominal gravity force. Terrain bodies are not payload."""
import numpy as np

def robot_weight_audit(model,torso_id):
    masses=np.asarray(model.body_mass,dtype=np.float64)
    parents=np.asarray(model.body_parentid,dtype=int)
    mocap=np.asarray(model.body_mocapid,dtype=int)
    if (masses.ndim!=1 or parents.shape!=masses.shape or mocap.shape!=masses.shape
        or not 0<torso_id<len(masses) or parents[torso_id]!=0
        or not np.isfinite(masses).all() or np.any(masses<0)):
        raise ValueError("Invalid torso/body mass topology")
    selected=np.zeros(len(masses),bool)
    selected[torso_id]=True
    for i in range(1,len(masses)):
        if not 0<=parents[i]<i:raise ValueError("Body hierarchy not parent-first")
        if i!=torso_id:selected[i]=selected[parents[i]]
    if np.any(mocap[selected]>=0):raise ValueError("Mocap terrain in robot subtree")
    kg=float(masses[selected].sum())
    if not np.isclose(kg,float(model.body_subtreemass[torso_id]),atol=1e-8,rtol=1e-7):
        raise ValueError("Compiled torso subtree mass disagrees with explicit sum")
    g=abs(float(model.opt.gravity[2]))
    if not .40<=kg<=.65 or not 9.7<=g<=9.9:
        raise ValueError(f"Unexpected H40 robot mass/gravity: {kg}kg, {g}m/s²")
    bw=kg*g
    allkg=float(masses.sum())
    return dict(robot_mass_kg=kg,world_body_mass_kg=allkg,gravity_mps2=g,
        nominal_robot_weight_n=bw,excluded_body_mass_kg=allkg-kg,
        legacy_weight_n=allkg*g,legacy_overestimate_factor=allkg/kg,
        full_up_cap_n=.50*bw,full_forward_cap_n=.20*bw,
        legacy_full_up_cap_n=.50*allkg*g,legacy_full_forward_cap_n=.20*allkg*g)

def check_audit(audit):
    kg=float(audit["robot_mass_kg"]);g=float(audit["gravity_mps2"])
    bw=float(audit["nominal_robot_weight_n"])
    if not (.40<=kg<=.65 and 9.7<=g<=9.9 and np.isclose(bw,kg*g,atol=1e-8,rtol=1e-7)
        and np.isclose(audit["full_up_cap_n"],.5*bw) and np.isclose(audit["full_forward_cap_n"],.2*bw)):
        raise ValueError("Invalid absolute assistance scale")
    return bw
