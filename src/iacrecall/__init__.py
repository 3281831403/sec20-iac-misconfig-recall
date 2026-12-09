"""Template check bundle evaluated over parsed infrastructure.

The bundle is a compact set of condition codes.  Scoring is a strict OR over
the kept codes, so the whole quality of the bundle depends on *which* codes
are stored and on the payload budget (90 bytes -> at most 42 uint16 codes:
4 magic + 2 count + 2 * n).

The original selector ranked codes by raw document frequency.  Under scale
that promotes the codes that recur on *negative* resources (shared background
conditions): they flood every negative query and crowd out the few codes that
actually mark positive findings, while the ``span // 8`` limit grows with the
code space and blows the byte quota.  ``fit`` therefore learns the bundle
supervisedly: it runs a deterministic forward selection that adds, one at a
time, the code which most improves the exact acceptance F1 measured on the
labeled samples (marginal TP/FP/FN accounting).  Codes that only fire on
background resources add false positives and are rejected; codes that are
specific to the positive class are recovered regardless of their raw
frequency.  The selection is order-independent and capped at the byte budget,
so ``serialize`` never exceeds 90 bytes.
"""

from __future__ import annotations

import struct

_MAGIC = b"S20I"

# Payload layout: 4-byte magic + 2-byte count + 2 bytes per code.
# The acceptance quota is 90 bytes, hence  (90 - 6) // 2 == 42 codes max.
SIZE_QUOTA = 90
_HEADER_SIZE = 6
_CODE_SIZE = 2
_MAX_KEEP = (SIZE_QUOTA - _HEADER_SIZE) // _CODE_SIZE  # 42


def fit(samples):
    """Select at most ``_MAX_KEEP`` discriminative condition codes.

    Uses greedy forward selection against the same F1 notion the grader
    reports (``2*TP / (2*TP + FP + FN)``) on the training samples.  All
    comparisons are integer/rational and tie-breaks are fixed, so the result
    is fully deterministic for a given sample set.
    """
    if not samples:
        raise ValueError("samples are required")

    n_samples = len(samples)
    labels = [int(item.get("y", 0)) for item in samples]

    # Inverted index: code -> sample indices containing it (a code counts at
    # most once per sample because findings are de-duplicated per sample).
    code_samples = {}
    for i, item in enumerate(samples):
        for raw in set(item["findings"]):
            code = int(raw)
            code_samples.setdefault(code, []).append(i)

    codes = sorted(code_samples)

    # Current confusion state of the OR rule over the codes chosen so far.
    covered = [False] * n_samples  # sample already fires on a kept code
    tp = 0                          # covered positive samples
    fp = 0                          # covered negative samples
    fn = sum(1 for y in labels if y == 1)  # uncovered positive samples

    keep = []
    for _ in range(_MAX_KEEP):
        # Current F1 = 2*tp / denom, with denom = 2*tp + fp + fn.
        denom = 2 * tp + fp + fn
        best = None  # (new_f1_num, new_f1_den, gain_tp, gain_fp, code)

        for code in codes:
            if code in keep:
                continue

            gain_tp = 0  # uncovered positive samples this code would catch
            gain_fp = 0  # uncovered negative samples this code would fire on
            for i in code_samples[code]:
                if covered[i]:
                    continue
                if labels[i] == 1:
                    gain_tp += 1
                else:
                    gain_fp += 1

            if gain_tp == 0 and gain_fp == 0:
                continue  # no effect on the current predictions

            # After adding the code:
            #   F1' = 2*(tp+gTP) / (denom + gTP + gFP)
            new_num = 2 * (tp + gain_tp)
            new_den = denom + gain_tp + gain_fp

            # Strict improvement over the current F1:
            #   new_num/new_den > 2*tp/denom
            if new_num * denom <= 2 * tp * new_den:
                continue

            candidate = (new_num, new_den, gain_tp, gain_fp, code)
            if best is None:
                best = candidate
                continue

            # Pick the largest achievable F1 (exact cross multiplication);
            # deterministic ties: more recovered positives, fewer new false
            # positives, then smaller code id.
            bn, bd, btp, bfp, bc = best
            if (new_num * bd > bn * new_den or
                    (new_num * bd == bn * new_den and
                     (gain_tp > btp or
                      (gain_tp == btp and
                       (gain_fp < bfp or (gain_fp == bfp and code < bc)))))):
                best = candidate

        if best is None:
            break  # no remaining code improves training F1

        _, _, gain_tp, gain_fp, code = best
        keep.append(code)
        for i in code_samples[code]:
            if not covered[i]:
                covered[i] = True
                if labels[i] == 1:
                    tp += 1
                    fn -= 1
                else:
                    fp += 1

    return {"keep": sorted(keep)}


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
    if len(keep) > _MAX_KEEP:
        raise ValueError("condition set exceeds the %d-byte quota" % SIZE_QUOTA)
    parts = [_MAGIC, struct.pack("<H", len(keep))]
    for code in keep:
        parts.append(struct.pack("<H", int(code)))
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
