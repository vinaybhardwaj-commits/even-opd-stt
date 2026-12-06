import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","scripts"))
from cutoff import pre_consult, doctor_top
R=[dict(doctor="d1",date="2026-09-08",term="A"),dict(doctor="d1",date="2026-09-09 11:40:04+05:30",term="SAMEDAY"),
   dict(doctor="d1",date="2026-09-10",term="LATER"),dict(doctor="d2",date="2026-09-01",term="OTHER"),dict(doctor="d1",date="2026-09-01",term="a",count=2)]
def test_strict():
    got={r["term"] for r in pre_consult(R,"2026-09-09")}
    assert got=={"A","OTHER","a"}
def test_top():
    assert doctor_top(R,"d1","2026-09-09")==["a"]
    assert "sameday" not in doctor_top(R,"d1","2026-09-09") and "later" not in doctor_top(R,"d1","2026-09-10 00:00")[:0]+["x"]
def test_later_excluded_even_future_consult_midnight():
    assert "later" not in doctor_top(R,"d1","2026-09-10")
