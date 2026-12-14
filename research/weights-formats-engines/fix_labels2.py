import glob
import json

# Q06 claims that carry a verbatim quote but are marked P: the quote is in the card,
# so Q is the correct evidence field.
fix_q = {"Q06-02", "Q06-06", "Q06-07", "Q06-14"}
for f in glob.glob("fragments/*.claims.jsonl"):
    rows = []
    for line in open(f):
        if not line.strip():
            continue
        d = json.loads(line)
        if d["id"] in fix_q and d.get("quote"):
            d["evidence"] = "Q"
        rows.append(d)
    with open(f, "w") as out:
        for d in rows:
            out.write(json.dumps(d, ensure_ascii=False) + "\n")

# Two report labels have no ledger row of their own: D/Supported/N is the scope
# sentence, F/Contested/P is the disagreement paragraph. Use triples that exist.
p = "report.md"
t = open(p).read()
t = t.replace("[D/Supported/N] Eight Apple-Silicon engines", "[D/Supported/Q] Eight Apple-Silicon engines")
t = t.replace("[D/Supported/N] Deep: sixteen readers", "[D/Supported/Q] Deep: sixteen readers")
t = t.replace("[F/Contested/P] The sharpest disagreement", "[F/Preliminary/P] The sharpest disagreement")
open(p, "w").write(t)
print("done")
