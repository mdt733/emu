import json
from scripts.momentum_transfer_contract import *
def test_budget_and_progress(tmp_path):
    assert TARGET==25165824
    focus=dict(root=str(tmp_path),commit="a"*40)
    (tmp_path/"transfer-status.json").write_text(json.dumps(dict(source_commit=focus["commit"],phase="Specialist PPO",actor="reverse",stage="transfer",steps={"reverse":WORLDS*ROLLOUT*UPDATES+WORLDS*ROLLOUT},rates=[1200.])))
    p=progress(focus,[],"",True)
    assert p["training_total"]==50331648 and p["done"]==WORLDS*ROLLOUT
    assert eta(focus,[],p,100)["rate"]==1200.
    assert read_status({**focus,"commit":"b"*40})=={}

def test_stage_checkpoint_roundtrip(tmp_path):
    import jax,jax.numpy as jnp
    from emu.ppo import PPOState
    from scripts.transfer_checkpoint import save_stage,restore_stage
    initial=PPOState({"pi":jnp.zeros((2,3))},(jnp.zeros((2,)),),None,None,jax.random.PRNGKey(0))
    state=initial._replace(params={"pi":jnp.ones((2,3))},opt_state=(jnp.ones((2,)),),key=jax.random.PRNGKey(5))
    identity={"stages":list(STAGES),"source_commit":"a"*40}
    save_stage(tmp_path,state,identity,1)
    restored,count=restore_stage(tmp_path,initial,identity)
    assert count==1 and bool(jnp.all(restored.params["pi"]==1))
    assert bool(jnp.all(restored.opt_state[0]==1)) and bool(jnp.all(restored.key==state.key))

def test_old_study_uses_its_own_budget(tmp_path):
    focus=dict(root=str(tmp_path),commit="a"*40,manifest=dict(target_step=2359296,result="results-momentum-transfer-v1.zip"))
    (tmp_path/"transfer-status.json").write_text(json.dumps(dict(source_commit=focus["commit"],phase="Specialist PPO",actor="reverse",stage="transfer",steps={"reverse":589824+3072})))
    p=progress(focus,[],"",True)
    assert p["training_total"]==4718592 and p["total"]==589824 and p["done"]==3072
