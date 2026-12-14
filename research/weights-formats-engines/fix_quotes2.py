import glob
import json

# Q11-04: the card holds a truncated version of the same table row; match it.
# Q12-05: the card has the sentence inside prose; add the exact sentence as an excerpt.
p = "sources/S367.md"
t = open(p).read()
quote = "> \"so its total flattens at ~265-390 tok/s while worst TTFT grows to 17-49 s\" — docs/RESULTS.md:356"
if "worst TTFT grows to 17-49 s" not in t:
    t = t.replace("## What it does not show", quote + "\n\n## What it does not show", 1)
    open(p, "w").write(t)
    print("S367 excerpt added")

fix = {
    "Q11-04": "| tok/s | 122 / 114 | 159 / 160 | 181 / 184 | 201 / 208 | **212 / 218** |",
    "Q12-05": "so its total flattens at ~265-390 tok/s while worst TTFT grows to 17-49 s",
}
downgrade = {
    "Q04-01", "Q04-02", "Q04-14",
    "Q08-11", "Q08-12", "Q08-13",
    "Q14-14",
    "Q15-03", "Q15-05", "Q15-06", "Q15-07", "Q15-12", "Q15-13",
}
for f in glob.glob("fragments/*.claims.jsonl"):
    rows = []
    for line in open(f):
        if not line.strip():
            continue
        d = json.loads(line)
        if d["id"] in fix:
            d["quote"] = fix[d["id"]]
        if d["id"] in downgrade and d["status"] in ("Supported", "Established"):
            d["status"] = "Preliminary"
        rows.append(d)
    with open(f, "w") as out:
        for d in rows:
            out.write(json.dumps(d, ensure_ascii=False) + "\n")
print("fixed")
