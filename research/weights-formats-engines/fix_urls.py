import glob
import re

FIX_ORG = [
    ("github.com/incoai/inferd", "github.com/Incept5-AI/inferd"),
    ("github.com/inferd/inferd", "github.com/Incept5-AI/inferd"),
    ("github.com/hyperflare/hyperflare-inference", "github.com/NVIDIA/hyperflare-inference"),
]

changed = []
for p in sorted(glob.glob("sources/S*.md")):
    t = open(p).read()
    m = re.search(r"^url:\s*(.+)$", t, re.M)
    if not m:
        continue
    raw = m.group(1).strip()
    url = raw
    # composite lists: keep the primary identifier only
    if " ; " in url:
        url = url.split(" ; ")[0].strip()
    # annotations appended outside the identifier
    url = re.sub(r"\s*\(file:.*\)\s*$", "", url).strip()
    for a, b in FIX_ORG:
        url = url.replace(a, b)
    if url != raw:
        t = t[: m.start(1)] + url + t[m.end(1):]
        open(p, "w").write(t)
        changed.append((p, raw[:70], url[:70]))

for c in changed:
    print(c[0], "->", c[2])
print(len(changed), "urls normalized")
