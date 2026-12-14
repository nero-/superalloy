#!/usr/bin/env python3
"""Merge research fragments into sources.jsonl and claims.jsonl."""
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.abspath(__file__)) or "."


def field(text, name):
    m = re.search(rf"^{name}:\s*(.*)$", text, re.M)
    if not m:
        return ""
    v = m.group(1).strip()
    if v.startswith("[") and v.endswith("]"):
        inner = v[1:-1].strip()
        return [x.strip().strip('"').strip("'") for x in inner.split(",") if x.strip()]
    return v.strip('"')


def first_para(text):
    m = re.search(r"^## Why it is in scope\s*\n+(.+?)(?:\n\s*\n|\n## )", text, re.S | re.M)
    if not m:
        return "included by the slice reader"
    return re.sub(r"\s+", " ", m.group(1)).strip()[:300]


sources = {}
for path in sorted(glob.glob(os.path.join(ROOT, "sources", "S*.md"))):
    sid = os.path.basename(path)[:-3]
    text = open(path, encoding="utf-8").read()
    rel = field(text, "related") or []
    if isinstance(rel, str):
        rel = [rel] if rel else []
    row = {
        "id": sid,
        "title": field(text, "title"),
        "authors": field(text, "authors"),
        "year": field(text, "year"),
        "venue": field(text, "venue"),
        "doi": field(text, "doi"),
        "arxiv": field(text, "arxiv"),
        "url": field(text, "url"),
        "tier": str(field(text, "tier")),
        "version_read": field(text, "version_read"),
        "type": field(text, "type"),
        "decision": "include",
        "reason": first_para(text),
        "read_scope": field(text, "read_scope") or "unknown",
        "sections_read": field(text, "sections_read"),
        "cohort": field(text, "cohort"),
        "related": rel,
    }
    if row["read_scope"] == "sections" and not row["sections_read"]:
        row["sections_read"] = "named sections in the card"
    sources[sid] = row

order = sorted(sources, key=lambda s: int(re.sub(r"\D", "", s) or 0))
with open(os.path.join(ROOT, "sources.jsonl"), "w", encoding="utf-8") as out:
    for sid in order:
        out.write(json.dumps(sources[sid], ensure_ascii=False) + "\n")

claims, seen = [], set()
for path in sorted(glob.glob(os.path.join(ROOT, "fragments", "*.claims.jsonl"))):
    for n, line in enumerate(open(path, encoding="utf-8").read().splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row["id"] in seen:
            raise SystemExit(f"duplicate claim {row['id']} in {path}:{n}")
        seen.add(row["id"])
        for sid in row.get("sources", []):
            if sid not in sources:
                raise SystemExit(f"{row['id']} cites missing card {sid}")
        claims.append(row)

with open(os.path.join(ROOT, "claims.jsonl"), "w", encoding="utf-8") as out:
    for row in claims:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")

print(f"{len(sources)} sources, {len(claims)} claims")
print("scopes", {s: sum(1 for r in sources.values() if r['read_scope'] == s) for s in set(r['read_scope'] for r in sources.values())})
print("tiers", {t: sum(1 for r in sources.values() if r['tier'] == t) for t in set(r['tier'] for r in sources.values())})
print("statuses", {s: sum(1 for r in claims if r['status'] == s) for s in set(c['status'] for c in claims)})
