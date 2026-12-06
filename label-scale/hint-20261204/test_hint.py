import unittest, json, math, sys
sys.dont_write_bytecode = True
import numpy as np
import hl
from hl import *
import hintlib as H, scorelib as S
V = H.load_vocab()
def match(n, w): return tmatch(cmp_form(n), cmp_form(w))

class TrieTests(unittest.TestCase):
    def test_credit_and_withdraw(self):
        tr = H.Trie(); tr.add((1, 2, 3)); tr.add((1, 2, 4, 5))
        n, p, d = tr.step(0, 0, 1); self.assertEqual((d, p), (1, 1))
        n, p, d2 = tr.step(n, p, 2); self.assertEqual((d2, p), (1, 2))
        n, p, d3 = tr.step(n, p, 3); self.assertEqual(d3, 1); self.assertEqual(p, 0)     # word end: credit committed
        # break after partial path: credit withdrawn
        n, p, a = tr.step(0, 0, 1); n, p, b = tr.step(n, p, 2); n, p, c = tr.step(n, p, 4); self.assertEqual(p, 3)
        n, p, w = tr.step(n, p, 9); self.assertEqual((n, p), (0, 0)); self.assertEqual(a + b + c + w, 0)
    def test_unrelated_token_no_credit(self):
        tr = H.Trie(); tr.add((1, 2)); self.assertEqual(tr.step(0, 0, 7), (0, 0, 0))

def synth(path_a, path_b, margin, V=6):
    """frames: blank=V-1. Path A (the acoustic winner) vs B (hint) with B `margin` nats worse per token; one token per frame separated by blanks"""
    T = len(path_a) * 2; lp = np.full((T, V), -20.0)
    for i, (a, b) in enumerate(zip(path_a, path_b)):
        f = 2 * i
        lp[f, a] = math.log(0.6); lp[f, b] = math.log(0.6) - margin if a != b else math.log(0.6); lp[f, V - 1] = math.log(0.3)
        lp[f + 1, V - 1] = -0.01
    return lp
class BeamTests(unittest.TestCase):
    def test_boost_flips_only_with_matching_hint(self):
        lp = synth([0, 1, 2], [3, 4, 0], 1.5)
        tr = H.Trie(); tr.add((3, 4, 0))
        self.assertEqual(H.ctc_beam(lp), [0, 1, 2])
        self.assertEqual(H.ctc_beam(lp, tr, 0.0), [0, 1, 2])          # boost 0 == plain
        self.assertEqual(H.ctc_beam(lp, tr, 1.0), [0, 1, 2])           # too weak
        self.assertEqual(H.ctc_beam(lp, tr, 3.0), [3, 4, 0])           # strong enough
        tr2 = H.Trie(); tr2.add((5 - 1, 0, 3))                          # hint not on any plausible path
        self.assertEqual(H.ctc_beam(lp, tr2, 3.0), [0, 1, 2])
    def test_no_hint_beam_equals_greedy_on_easy_input(self):
        lp = synth([0, 1, 2], [0, 1, 2], 0.0)
        self.assertEqual(H.ctc_beam(lp), H.greedy(lp))
    def test_partial_hint_never_rewards_incomplete_word(self):
        # hint (3,4,0); acoustics only support first token of it: boosted output must not keep the stray credit at the end
        lp = synth([0, 1, 2], [3, 1, 2], 0.5)
        tr = H.Trie(); tr.add((3, 4, 0))
        for bst in (0.2, 3.0, 8.0): self.assertEqual(H.ctc_beam(lp, tr, bst), [0, 1, 2], bst)

class HintBuildTests(unittest.TestCase):
    def test_variants_kept_only_if_scorer_matches(self):
        for lang in ("kn", "hi", "te"):
            for w in ("paracetamol", "pantoprazole", "glycomet", "montair"):
                nv = H.native_variants(w, lang, match)
                self.assertTrue(len(nv) >= 3, (lang, w, len(nv)))
                self.assertTrue(all(match(x, w) for x in nv))
    def test_tokenisation_roundtrips(self):
        for lang in ("kn", "hi", "te"):
            for w in ("paracetamol", "metformin"):
                for nat in H.native_variants(w, lang, match)[:5]:
                    seqs = H.tokenize_variants(nat, V[lang]); self.assertTrue(seqs)
                    for sq in seqs: self.assertEqual(H.ids_to_text(list(sq), V[lang]), nat)
    def test_boost_zero_when_no_hints(self):
        tr, tot, cnt = H.build_trie([], "kn", V["kn"], match); self.assertEqual(tot, 0)

class ScoreTests(unittest.TestCase):
    meds = [{"brand": "Glycomet", "generic": "Metformin", "tokens": ["glycomet", "metformin"]}]
    ents = [["glycomet"], ["telmisartan"]]
    def test_recall_alias_and_miss(self):
        f, n = S.recall_counts(self.ents, self.meds, ["metformin", "tablet"]); self.assertEqual((f, n), (1, 2))   # generic counts for spoken brand (scorer v2)
        f, n = S.recall_counts(self.ents, self.meds, ["hello", "world"]); self.assertEqual((f, n), (0, 2))
        f, n = S.recall_counts(self.ents, self.meds, ["glycomet", "telmisartan"]); self.assertEqual((f, n), (2, 2))
        f, n = S.recall_counts(self.ents, self.meds, ["glycomat", "telmisarten"]); self.assertEqual((f, n), (2, 2))      # fuzzy
    def test_insertions(self):
        hints = ["glycomet", "metformin", "amlodipine"]
        n, w = S.insertions(hints, self.ents, self.meds, ["amlodipine", "hello"]); self.assertEqual((n, w), (1, ["amlodipine"]))
        n, w = S.insertions(hints, self.ents, self.meds, ["metformin"]); self.assertEqual(n, 0)     # supported via alias of a spoken drug
        n, w = S.insertions(hints, self.ents, self.meds, ["hello"]); self.assertEqual(n, 0)
    def test_insertion_stats_and_spam_ceiling(self):
        hints = ["glycomet", "metformin", "amlodipine", "atorvastatin"]
        n, uns, w = S.insertion_stats(hints, self.ents, self.meds, ["amlodipine"]); self.assertEqual((n, uns, w), (1, 2, ["amlodipine"]))   # glycomet+metformin supported; 2 unsupported, 1 inserted
        f, tot = S.recall_counts(self.ents, self.meds, ["hello"] + ["glycomet"]); self.assertEqual(f, 1)    # appending a hint token finds the mapped entity: the no-audio ceiling
    def test_words_from_text(self):
        self.assertEqual(S.words_from_text("Hello, ವಿಶ್ವ  x1!"), ["hello", "ವಿಶ್ವ", "x1"])
    def test_bootstrap(self):
        a = [3, 2, 4, 1, 5, 2, 3, 4]; b = [1, 1, 2, 0, 3, 1, 1, 2]; d = [5] * 8
        r = S.paired_boot(a, b, d); self.assertGreater(r["ci95"][0], 0); self.assertAlmostEqual(r["delta"], (sum(a) - sum(b)) / 40)
        r0 = S.paired_boot(a, a, d); self.assertEqual(r0["ci95"], [0.0, 0.0])
        self.assertEqual(S.paired_boot(a, b, d), S.paired_boot(a, b, d))      # fixed seed -> deterministic
        m = S.mean_boot([2, 2, 2], [1, 1, 1]); self.assertEqual(m["ci95"], [1.0, 1.0])

class ControlTests(unittest.TestCase):
    def test_control_invariants(self):
        cons = json.load(open(hl.WORK + "/consults.json")); rx = {c["uid"]: load_rx(c["uid"]) for c in cons}
        self.assertEqual(len(cons), 52)
        for c in cons:
            self.assertTrue(c["hint_true"]); self.assertTrue(c["hint_ctl"]); self.assertNotEqual(c["ctl_uid"], c["uid"])
            self.assertNotEqual(rx[c["ctl_uid"]]["patient_uid"], rx[c["uid"]]["patient_uid"])
            for t in c["hint_ctl"]:
                self.assertFalse(any(tmatch(cmp_form(t), cmp_form(x)) for x in c["hint_true"]), (c["uid"], t))
if __name__ == "__main__": unittest.main(verbosity=2)
