import json
from scripts.momentum_transfer_contract import *
def test_budget_and_progress(tmp_path):
    assert TARGET==2359296
    focus=dict(root=str(tmp_path),commit="a"*40)
    (tmp_path/"transfer-status.json").write_text(json.dumps(dict(source_commit=focus["commit"],phase="Specialist PPO",actor="reverse",stage="transfer",steps={"reverse":WORLDS*ROLLOUT*UPDATES+WORLDS*ROLLOUT},rates=[1200.])))
    p=progress(focus,[],"",True)
    assert p["training_total"]==4718592 and p["done"]==WORLDS*ROLLOUT
    assert eta(focus,[],p,100)["rate"]==1200.
    assert read_status({**focus,"commit":"b"*40})=={}
