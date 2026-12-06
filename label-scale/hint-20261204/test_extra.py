"""Extra tests required by the brief: hint tokens >= 4 letters; wrong-Rx control never the same patient; scorer on a synthetic transcript."""
import hl, json, unittest
from hl import *
import scorelib as S
import sys; sys.path.insert(0, P3)
import rx as RX
class Extra(unittest.TestCase):
    def test_rx_tokens_min_length(self):
        t = RX.tokens("Pan D", "Tab ABC Dolo 650 ibuprofen", "Zn")
        self.assertTrue(all(len(x) >= 4 for x in t)); self.assertIn("dolo", t); self.assertIn("ibuprofen", t); self.assertNotIn("abc", t)
    def test_hint_lists_min_length_and_control_other_patient(self):
        cons = json.load(open(WORK + "/consults.json"))
        for c in cons:
            for t in c["hint_true"] + c["hint_ctl"]: self.assertGreaterEqual(len(t), 4, (c["uid"], t))
            self.assertNotEqual(load_rx(c["ctl_uid"])["patient_uid"], load_rx(c["uid"])["patient_uid"])
            self.assertNotEqual(c["ctl_uid"], c["uid"])
    def test_synthetic_recall(self):
        meds = [{"brand": "Glycomet", "generic": "Metformin", "tokens": ["glycomet", "metformin"]}]
        ents = [["glycomet"], ["telmisartan"], ["amlodipine"], ["ecosprin"]]
        f, n = S.recall_counts(ents, meds, S.words_from_text("take Metformin and telmisartan daily"))
        self.assertEqual((f, n), (2, 4)); self.assertAlmostEqual(f / n, 0.5)
if __name__ == "__main__": unittest.main(verbosity=2)
