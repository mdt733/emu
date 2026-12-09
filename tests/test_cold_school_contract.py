import unittest
from emu.cold_school_contract import BATCH, MILESTONES, FINAL_STEP, requested_milestones, milestone_exam_names

class ColdContractTests(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(MILESTONES,(40108032,80084992,120061952))
        self.assertEqual(FINAL_STEP,160038912)
        self.assertEqual(FINAL_STEP//BATCH,1221)
        self.assertEqual(FINAL_STEP*6,960233472)
        value=",".join(map(str,MILESTONES))
        self.assertEqual(requested_milestones(value,4096,FINAL_STEP,True),MILESTONES)
        self.assertEqual(requested_milestones("",2048,1,False),())
        for args in ((value,2048,FINAL_STEP,True),(value,4096,FINAL_STEP,False),
                     ("40",4096,FINAL_STEP,True),(value,4096,1,True)):
            with self.assertRaises(ValueError): requested_milestones(*args)
    def test_exam_names(self):
        self.assertEqual(milestone_exam_names("U-s9601",0,FINAL_STEP),
                         ("U-s9601-at-40108032","U-s9601-at-80084992",
                          "U-s9601-at-120061952","U-s9601"))
        self.assertEqual(milestone_exam_names("H-s9501",120061952,151519232),("H-s9501",))

if __name__=="__main__": unittest.main()
