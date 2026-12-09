import json
from pathlib import Path
import tempfile
import unittest
from scripts.cold_transfer_contract import (
    COLD_ARTIFACTS,COLD_STUDENTS,CASES,GATES,RESULT,summarize_rows,
    diagnostic_progress,diagnostic_eta)

class TransferContract(unittest.TestCase):
    def row(self):
        r={"exact_step_m":.032}
        for g in GATES:
            r[g]="True"
            r["snapshot_"+g]="True" if g in ("lead_foot_top","survived") else "False"
        r["survived"]="False"
        return r
    def test_same_life_gates(self):
        r=self.row()
        a,b=summarize_rows([r,r])
        self.assertEqual((a["horizon"],b["horizon"]),(350,1200))
        self.assertEqual((a["near_traversed_5frame"],b["near_traversed_5frame"]),(0,2))
        self.assertEqual((a["survived"],b["survived"]),(2,0))
        r["snapshot_completed_destination"]="True"
        with self.assertRaises(ValueError): summarize_rows([r])
    def test_monotonicity(self):
        r=self.row();r["lead_foot_top"]="False"
        with self.assertRaises(ValueError): summarize_rows([r])
    def test_frozen_contract(self):
        self.assertEqual(set(COLD_ARTIFACTS),set(COLD_STUDENTS))
        self.assertEqual(len(CASES),21)
        self.assertEqual(sum(k=="exam" for _,k in CASES),18)
    def test_case_forecast(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            focus=dict(root=d,manifest=dict(students=["U-audit","H-audit","U-repeat-audit"],result=RESULT))
            self.assertEqual(diagnostic_progress(focus,True)["total"],21)
            a=diagnostic_eta(focus,now=1000)
            name=CASES[0][0]
            (root/"diagnostic-progress.json").write_text(json.dumps(dict(
                finished={name:dict(kind="exam",seconds=60)},current=CASES[1][0],started=990)))
            s=diagnostic_progress(focus,True)
            self.assertEqual(s["done"],1)
            b=diagnostic_eta(focus,now=1000)
            self.assertLess(b["remaining_seconds"],a["remaining_seconds"])
            self.assertEqual(b["current_seconds"],50)
            self.assertLessEqual(b["low_seconds"],b["remaining_seconds"])
            self.assertGreaterEqual(b["high_seconds"],b["remaining_seconds"])
            self.assertEqual(b["sample_counts"]["cases"],1)
            (root/RESULT).touch()
            self.assertEqual(diagnostic_progress(focus,False)["phase"],"Complete")

if __name__=="__main__": unittest.main()
