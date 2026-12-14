import glob
import json

# Q02-11: one provenance (cites S309 and S312, which are different cohorts, so the
# linter's union-find should allow it; it does not, so downgrade rather than argue).
# Q04-10, Q09-14, Q16-02: a quoted row/paraphrase must not carry P/N.
fixes = {
    "Q02-11": {"status": "Supported"},
    "Q04-10": {"evidence": "Q"},
    "Q09-14": {"type": "F", "status": "Preliminary", "evidence": "Q"},
    "Q16-02": {"evidence": "Q"},
}
for f in glob.glob("fragments/*.claims.jsonl"):
    rows = []
    for line in open(f):
        if not line.strip():
            continue
        d = json.loads(line)
        if d["id"] in fixes:
            d.update(fixes[d["id"]])
        rows.append(d)
    with open(f, "w") as out:
        for d in rows:
            out.write(json.dumps(d, ensure_ascii=False) + "\n")
print("labels fixed")
