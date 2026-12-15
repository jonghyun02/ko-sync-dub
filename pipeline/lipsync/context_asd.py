"""Continuous LR-ASD evidence; visual-only and audio-visual heads share the encoder."""

import numpy as np


def align(gray, box, points):
    import cv2

    # The detector follows the camera frame by frame. Smoothing a moving box
    # across a fast pan would shift the mouth out of the input crop.
    eyes = points[[38, 88]].astype(float)
    dx, dy = eyes[1] - eyes[0]
    norm = np.hypot(dx, dy)
    if norm < 8:
        dx, dy, norm = 1.0, 0.0, 1.0
    size = max(box[2] - box[0], box[3] - box[1])
    rotation = np.array([[dx, dy], [-dy, dx]]) * (160.0 / (size * norm))
    # A blend of the box and rigid eye anchors avoids cancelling lip motion.
    middle = 0.5 * (box[2:] + box[:2])
    shift = 0.5 * ([56.0, 24.0] - rotation @ middle) + 0.5 * (
        [56.0, 8.0] - rotation @ eyes.mean(0)
    )
    matrix = np.column_stack([rotation, shift])
    return cv2.warpAffine(gray, matrix, (112, 112), borderValue=110)


def continuous_scores(video, data, net, pcm, n):
    import cv2
    import torch
    from python_speech_features import mfcc

    index = data["index"]
    offsets = np.searchsorted(index[:, 0], np.arange(n + 1))
    scores = np.full((len(index), 2), np.nan, dtype=np.float32)
    cap = cv2.VideoCapture(str(video))
    chunk = 75
    pad = 12
    cursor = 0
    crops = {}
    try:
        for start in range(0, n, chunk):
            left = max(0, start - pad)
            stop = min(n, start + chunk)
            right = min(n, stop + pad)
            crops = {k: v for k, v in crops.items() if k >= offsets[left]}
            while cursor < right:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("LR-ASD video ended early")
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                for k in range(offsets[cursor], offsets[cursor + 1]):
                    crops[k] = align(gray, data["boxes"][k], data["landmarks"][k])
                cursor += 1
            parts = {}
            for k in range(offsets[left], offsets[right]):
                parts.setdefault(int(index[k, 1]), []).append(k)
            for rows in parts.values():
                if len(rows) < 8:
                    continue
                t = index[rows, 0].astype(int)
                keep = (t >= start) & (t < stop)
                if not keep.any():
                    continue
                assert t[-1] - t[0] + 1 == len(rows)
                clip = pcm[t[0] * 640 : (t[-1] + 1) * 640]
                if len(clip) < len(rows) * 640 - 320:
                    continue
                feat = mfcc(
                    np.pad(clip, (0, len(rows) * 640 + 240 - len(clip))),
                    16000,
                    numcep=13,
                )
                with torch.inference_mode():
                    x = torch.as_tensor(feat, device="cuda", dtype=torch.float32)[None]
                    y = torch.as_tensor(
                        np.stack([crops[k] for k in rows]),
                        device="cuda",
                        dtype=torch.float32,
                    )[None]
                    av, v = net.model(x, y)
                    logits = torch.stack([net.lossAV.FC(av), net.lossV.FC(v)], dim=1)
                    diff = (logits[:, :, 1] - logits[:, :, 0]).cpu().numpy()
                scores[np.asarray(rows)[keep]] = diff[keep]
    finally:
        cap.release()
    return scores


def summarize(index, scores, groups, rows, coverage=0.65):
    """Per-window evidence for stable identities; preserve gaps and the original track IDs."""
    ids = np.array([groups[int(t)] for t in index[:, 1]], dtype=int)
    for row in rows:
        a, b = row["start"], row["end"]
        lo, hi = np.searchsorted(index[:, 0], [a, b])
        candidates = []
        row["candidates"] = candidates
        if row.get("silent"):
            continue
        for tid in np.unique(ids[lo:hi]):
            inside = np.flatnonzero(ids[lo:hi] == tid) + lo
            if len(inside) < coverage * (b - a):
                continue
            part = scores[inside]
            valid = part[np.isfinite(part).all(axis=1)]
            av, visual = None, None
            if len(valid) >= max(2, 0.5 * len(part)):
                av, visual = map(float, valid.mean(axis=0))
            candidates.append(
                {
                    "id": int(tid),
                    "frames": len(inside),
                    "av": av,
                    "visual": visual,
                    "first": int(index[inside[0], 0]),
                    "first_index": int(inside[0]),
                }
            )


def match_speakers(votes, threshold):
    """Maximize total evidence with a private abstention option for each speaker."""
    from scipy.optimize import linear_sum_assignment

    if not votes:
        return {}
    speakers = list(dict.fromkeys(s for s, _ in votes))
    faces = sorted({i for _, i in votes})
    mat = np.array(
        [
            [votes.get((s, i), 0.0) for i in faces] + [threshold] * len(speakers)
            for s in speakers
        ]
    )
    return {
        speakers[r]: faces[c]
        for r, c in zip(*linear_sum_assignment(-mat))
        if c < len(faces) and mat[r, c] > threshold
    }


def _estimated_matches(votes, threshold):
    # A noisy audio cluster can split one speaker into several groups.
    # Permit multiple groups per face but require a unique winner in each.
    ranked = {}
    for (s, i), value in votes.items():
        ranked.setdefault(s, []).append((value, i))
    result = {}
    for s, options in ranked.items():
        options.sort(reverse=True)
        best, face = options[0]
        if best > threshold and (len(options) == 1 or best - options[1][0] > 0.25):
            result[s] = face
    return result


def associate(
    rows, audio_weight=None, relative_weight=0.8, threshold=None, estimated=False
):
    """Match anonymous diarization labels to faces. Never assume a label is a face ID."""
    from collections import defaultdict
    from math import sqrt

    # WeSpeaker clusters can be noisy. Demand stronger aggregate support and
    # local agreement, giving the audio-visual head slightly more weight.
    if audio_weight is None:
        audio_weight = 0.25 if estimated else 0.15
    if threshold is None:
        threshold = 1.0 if estimated else 0.75
    blocks = defaultdict(list)
    for row in rows:
        blocks[row["start"] // 1500].append(row)
    report = []
    for block, batch in blocks.items():
        total, duration = defaultdict(float), defaultdict(float)
        for row in batch:
            speaker = row["speaker"]
            logits = {
                c["id"]: audio_weight * (c["av"] + 2.0)
                + (1.0 - audio_weight) * (c["visual"] + 1.25)
                for c in row["candidates"]
                if c["av"] is not None
            }
            for c in row["candidates"]:
                tid = c["id"]
                if tid not in logits or speaker in ("", None):
                    continue
                rival = max([-1.5] + [x for k, x in logits.items() if k != tid])
                evidence = logits[tid] - relative_weight * (rival + 0.65)
                weight = min(1.4, sqrt(c["frames"] / 50.0))
                key = (speaker, tid)
                total[key] += weight * max(-0.8, evidence)
                duration[key] += weight
                c["evidence"] = evidence
        votes = {key: v / sqrt(duration[key]) for key, v in total.items()}
        mapping = (
            _estimated_matches(votes, threshold)
            if estimated
            else match_speakers(votes, threshold)
        )
        report.extend(
            {"block": block, "speaker": s, "track": i, "score": votes[s, i]}
            for s, i in mapping.items()
        )
        for row in batch:
            target = mapping.get(row["speaker"])
            local = False
            if estimated and target is None:
                top = max(
                    row["candidates"],
                    key=lambda c: c.get("evidence", -100.0),
                    default=None,
                )
                if top is not None and top.get("evidence", -100.0) > 2.5:
                    target = top["id"]
                    local = True
            found = next((c for c in row["candidates"] if c["id"] == target), None)
            if row.get("silent"):
                reason = "silent"
            elif target is None:
                reason = "unassigned"
            elif not found:
                reason = "not_visible"
            elif found["frames"] < 3:
                reason = "too_short"
            elif estimated and found.get("evidence", -100.0) < -0.5:
                reason = "weak_local"
            else:
                reason = "local" if local else "context"
            row.update(
                selected=target if reason in ("context", "local") else None,
                reason=reason,
            )
    return report
