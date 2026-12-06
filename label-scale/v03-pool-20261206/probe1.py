import sys,os,csv,hashlib
sys.path.insert(0,os.path.expanduser("~/dev/eta-lab/studies/2026-09-24-surgery-30"))
import mb
H=lambda s: hashlib.sha256(str(s).encode()).hexdigest()[:12]
P=os.path.expanduser("~/oc/fable/saarasv4-pool-20261205/")
cl=list(csv.DictReader(open(P+"targets_clean.tsv"),delimiter="\t"))[:30]
un=list(csv.DictReader(open(P+"targets_unknown.tsv"),delimiter="\t"))[:30]
def run(label,rows):
    IN=",".join("\x27%s\x27"%r["consult_uid"] for r in rows)
    known={r["consult_uid"]:r["patient_keys"] for r in rows}
    for t,cols in [("individuals-prescriptions",["_parent_id"]),("individuals-prescriptions-prescription_history",["_parent_id"]),("individuals-prescriptions-prescription_extract_snapshots",["_parent_id"]),("individuals-individual_vitals_records",["_parent_id"]),("chart_pharmacy_orders",["individual_uid","_parent_id"]),("scribe_consult_recordings",["individual_uid","_parent_id"]),("scribe_consult_transcripts",["_parent_id"]),("cdmss_opd_audits",["_parent_id"])]:
        sel=",".join(cols)
        c,r,tr=mb.query("select consult_uid,%s from \"%s\" where consult_uid in (%s)"%(sel,t,IN))
        hit=0;match=0;n=len(set(x[0] for x in r))
        for x in r:
            for v in x[1:]:
                if v and H(v) in (known[x[0]] or "").split(","): match+=1
        print(label,t,"rows",len(r),"uids",n,"match_known",match)
run("clean",cl); run("unk",un)
