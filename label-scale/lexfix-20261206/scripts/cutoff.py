"""The ONE place where the no-leakage cut-off lives. Everything lexicon-side must pass through pre_consult()."""
import collections
def pre_consult(rows, consult_date):
    """rows: iterable of dicts with 'date' (ISO 'YYYY-MM-DD' or full timestamp, IST). Keep strictly BEFORE consult_date (a date).
    Same-day rows are dropped: the signed prescription of the consult itself is same-day."""
    d0 = consult_date[:10]
    return [r for r in rows if r["date"] and r["date"][:10] < d0]
def doctor_top(rows, doctor, consult_date, key="term", n=200):
    """rows: dicts with doctor, date, term, (optional count). Top-n terms for `doctor` using only rows before consult_date."""
    c = collections.Counter()
    for r in pre_consult([r for r in rows if r["doctor"] == doctor], consult_date):
        c[r[key].strip().lower()] += r.get("count", 1)
    return [t for t, _ in sorted(c.items(), key=lambda x: (-x[1], x[0]))[:n]]
