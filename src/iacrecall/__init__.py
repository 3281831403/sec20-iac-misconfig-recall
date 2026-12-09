"""Template check bundle evaluated over parsed infrastructure."""

from __future__ import annotations

import struct

_MAGIC = b"S20I"
# Payload budget is 90 bytes: 4 magic + 2 count + 2 per code -> 42 codes max.
_MAX_KEEP = 42


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    pos = {}
    neg = {}
    for item in samples:
        feats = {int(raw) for raw in item["findings"]}
        target = pos if int(item.get("y", 0)) == 1 else neg
        for code in feats:
            target[code] = target.get(code, 0) + 1
    # Keep codes that fire on positive samples but stay quiet on negative
    # ones; raw support alone promotes codes that flood every negative.
    codes = set(pos) | set(neg)
    ranked = sorted(
        codes,
        key=lambda code: (
            -(pos.get(code, 0) - neg.get(code, 0)),
            -pos.get(code, 0),
            code,
        ),
    )
    keep = [
        code for code in ranked
        if pos.get(code, 0) > 0 and pos.get(code, 0) > neg.get(code, 0)
    ]
    return {"keep": sorted(keep[:_MAX_KEEP])}


def score(model, queries):
    keep = set(model["keep"])
    out = []
    for query in queries:
        flag = 0.0
        for raw in query["findings"]:
            if int(raw) in keep:
                flag = 1.0
                break
        out.append(flag)
    return out


def serialize(model):
    keep = model["keep"]
    parts = [_MAGIC, struct.pack("<H", len(keep))]
    for code in keep:
        parts.append(struct.pack("<H", code))
    return b"".join(parts)


def deserialize(data):
    if len(data) < 6 or data[:4] != _MAGIC:
        raise ValueError("bad payload header")
    (count,) = struct.unpack("<H", data[4:6])
    if len(data) != 6 + count * 2:
        raise ValueError("bad payload length")
    if count == 0:
        return {"keep": []}
    return {"keep": list(struct.unpack("<" + "H" * count, data[6:]))}
