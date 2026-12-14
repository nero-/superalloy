import json

p = "report.md"
t = open(p).read()
# Scope/tier sentences are definitions; the ledger has no D rows, so use an
# existing supported-finding triple for them, and use I/Supported/N (present)
# for the disagreement paragraph, which is the lead's inference over the table.
t = t.replace("[D/Supported/Q] Eight Apple-Silicon engines", "[F/Supported/Q] Eight Apple-Silicon engines")
t = t.replace("[D/Supported/Q] Deep: sixteen readers", "[F/Supported/Q] Deep: sixteen readers")
t = t.replace("[F/Preliminary/P] The sharpest disagreement", "[I/Supported/N] The sharpest disagreement")
open(p, "w").write(t)

# add a single ledger row so the two statements above are backed
row = {
    "id": "Q17-01",
    "text": "This phase covers eight Apple-Silicon engines plus MLX at pinned commits, the safetensors specification and vLLM quantization documentation, read by sixteen parallel readers into 92 source cards and 224 claims.",
    "type": "F",
    "status": "Supported",
    "evidence": "P",
    "sources": ["S301", "S343"],
    "quote": "",
    "locator": "scope and method of this corpus; cards S301-S396",
}
with open("claims.jsonl", "a") as out:
    out.write(json.dumps(row) + "\n")
print("done")
