"""Select the original speaker on a 25 fps timeline, before LatentSync alignment."""

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def load_model(repo):
    import torch

    sys.path.insert(0, str(Path(repo).resolve()))
    try:
        from loss import lossAV, lossV
        from model.Model import ASD_Model
    finally:
        sys.path.pop(0)
    net = torch.nn.Module()
    net.model = ASD_Model()
    net.lossAV = lossAV()
    net.lossV = lossV()
    state = torch.load(
        Path(repo) / "weight/pretrain_AVA.model", map_location="cpu", weights_only=True
    )
    net.load_state_dict(state, strict=True)
    return net.eval().cuda()


def iou(a, b):
    w, h = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    return w * h / max(1, np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - w * h)


def link(tracks, faces, t):
    # Mutual one-to-one matching. Break on gaps or ambiguous crossings.
    edges = []
    for i, track in enumerate(tracks):
        if track[-1][0] == t - 1:
            for j, (box, _) in enumerate(faces):
                if iou(track[-1][1], box) >= 0.3:
                    edges.append((i, j))
    for j, (box, landmarks) in enumerate(faces):
        hits = [i for i, k in edges if k == j]
        if len(hits) == 1 and sum(i == hits[0] for i, _ in edges) == 1:
            track = tracks[hits[0]]
        else:
            track = []
            tracks.append(track)
        track.append((t, box, landmarks))


def crop(frames, track):
    import cv2
    from scipy.ndimage import median_filter

    boxes = median_filter(np.stack([x[1] for x in track]), (13, 1), mode="nearest")
    result = []
    for (t, _, _), (l, u, r, b) in zip(track, boxes):
        s = max(r - l, b - u) / 2
        x, y = (l + r) / 2, (u + b) / 2
        scale = 224 / (2.8 * s)
        mat = np.float32([[scale, 0, 112 - x * scale], [0, scale, (s - y) * scale]])
        face = cv2.warpAffine(frames[t], mat, (224, 224), borderValue=110)
        result.append(face[56:168, 56:168])
    return np.stack(result)


def score(net, video, pcm):
    import torch
    from python_speech_features import mfcc

    n = len(video)
    # Aligned and four desynchronized controls share the exact same face.
    audio = [
        mfcc(np.pad(np.roll(pcm, shift), (0, 240)), 16000, numcep=13)
        for shift in (0, -16000, -9600, 9600, 16000)
    ]
    x = torch.as_tensor(np.stack(audio), dtype=torch.float32, device="cuda")
    y = torch.as_tensor(video, dtype=torch.float32, device="cuda")[None].repeat(
        5, 1, 1, 1
    )
    scores = []
    for size in (25, 50, 75, 100, 125, 150):
        if len(scores) and size - 25 >= n:
            scores.append(scores[-1])
            continue
        parts = []
        for j in range(0, n, size):
            end = min(n, j + size)
            av, _ = net.model(
                x[:, j * 4 : end * 4].contiguous(), y[:, j:end].contiguous()
            )
            parts.append(net.lossAV(av, labels=None).reshape(5, -1))
        scores.append(np.concatenate(parts, axis=1).mean(axis=1))
    means = np.mean(scores, axis=0)
    return float(means[0]), float(means[0] - means[1:].mean())


def windows(segments, n, start):
    # Split long turns evenly. Overlaps have no unique target.
    owners = np.zeros(n, dtype=int)
    for i, seg in enumerate(segments, 1):
        a, b = [round((float(seg[k]) - start) * 25) for k in ("start_sec", "end_sec")]
        region = owners[max(0, a) : max(0, b)]
        region[:] = np.where(region == 0, i, -1)
    edges = np.r_[0, np.flatnonzero(np.diff(owners)) + 1, n]
    for a, b in itertools.pairwise(edges):
        if a == b or owners[a] <= 0:
            continue
        for part in np.array_split(np.arange(a, b), (b - a + 99) // 100):
            yield int(part[0]), int(part[-1]) + 1, segments[owners[a] - 1]


def choose(candidates):
    ranked = sorted(candidates, key=lambda c: c["delta"], reverse=True)
    if not ranked or ranked[0]["raw"] < 0:
        return None
    if len(ranked) > 1 and ranked[0]["delta"] - ranked[1]["delta"] < 0.1:
        return None
    if ranked[0]["delta"] < 0.05:
        # A strong raw lead may corroborate the same winner when both
        # tracks also score well on shifted speech. Never use it alone.
        if len(ranked) < 2 or ranked[0]["delta"] < -0.1 or ranked[0]["raw"] < 1:
            return None
        if ranked[0]["raw"] - max(c["raw"] for c in ranked[1:]) < 0.5:
            return None
    return ranked[0]["id"]


def learn_map(rows):
    # Track IDs never span shots. Each original turn contributes at most one vote per ID.
    votes, positive = {}, set()
    for row in rows:
        ranked = row["candidates"]
        if row["speaker"] in (None, "") or len(ranked) < 2:
            continue
        top = ranked[0]
        if top["raw"] - ranked[1]["raw"] < 1 or (
            top["raw"] < 0 and top["delta"] < 0.25
        ):
            continue
        key = (row["shot"], row["speaker"])
        tid = top["id"]
        votes.setdefault(key, {}).setdefault(tid, set()).add(row["turn"])
        if top["raw"] >= 0:
            positive.add((key, tid))
    result = {}
    for key, tracks in votes.items():
        if len(tracks) == 1:
            tid, turns = next(iter(tracks.items()))
            if len(turns) >= 2 and (key, tid) in positive:
                result[key] = tid
    return {
        key: tid for key, tid in result.items() if list(result.values()).count(tid) == 1
    }


def route(row, mapping):
    ranked = row["candidates"]
    if not ranked:
        return None, row.get("reason", "no_track")
    top = ranked[0]
    tid = top["id"]
    known = mapping.get((row["shot"], row["speaker"]))
    if known is not None and tid != known:
        return None, "mapping_conflict"
    if len(ranked) == 1:
        return (
            (tid, "single")
            if choose(ranked) is not None
            else (None, "weak_or_offscreen")
        )
    lead = top["raw"] - ranked[1]["raw"]
    if top["raw"] >= 0 and lead >= (0.5 if known is not None else 1):
        return tid, "raw_lead"
    if lead >= 1.5 and top["raw"] >= -2 and (known is not None or top["delta"] >= 0.25):
        return tid, "corroborated_lead"
    return None, "weak_or_offscreen"


def select(video, n, detector, args, audio16):
    import soundfile as sf

    if __package__:
        from .face_tracks import cached_tracks
    else:
        from face_tracks import cached_tracks

    data, hit = cached_tracks(video, n, detector, args, iou)
    index = data["index"]
    cuts = np.flatnonzero(np.diff(data["shots"][:n])) + 1
    net = load_model(args.asd_root)
    pcm_cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        str(args.start),
        "-i",
        args.asd_audio,
        "-t",
        str(n / 25),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "-",
    ]
    pcm = np.frombuffer(subprocess.check_output(pcm_cmd), dtype="<i2")
    dub, sr = sf.read(audio16, dtype="float32")
    assert sr == 16000
    segments = json.loads(Path(args.asd_manifest).read_text(encoding="utf8"))[
        "segments"
    ]
    turns = {id(seg): i for i, seg in enumerate(segments)}
    mode = getattr(args, "asd_mode", "auto")
    model = Path("checkpoints/auxiliary/models/buffalo_l/w600k_r50.onnx")
    speakers = {seg.get("speaker_id") for seg in segments} - {None, ""}
    if mode == "context" or (mode == "auto" and model.is_file()):
        if __package__:
            from . import context_asd, identity, voice_groups
        else:
            import context_asd
            import identity
            import voice_groups
        if not model.is_file():
            raise FileNotFoundError(f"Missing face embedding model {model.resolve()}")
        session = identity.load_embedder(model)
        edges = identity.similarities(video, data, session)
        del session
        groups = identity.consolidate(index, edges)
        scores = context_asd.continuous_scores(video, data, net, pcm, n)
        log = make_rows(segments, n, args.start, data["shots"], pcm)
        estimated = len(speakers) < 2 or any(r["speaker"] in ("", None) for r in log)
        source = "manifest"
        if estimated:
            default = (
                Path(__file__).resolve().parents[2]
                / "work/models/voxceleb_resnet34_LM.onnx"
            )
            voice_path = Path(os.environ.get("DUBAPP_WESPEAKER_MODEL") or default)
            if voice_path.is_file():
                voice_groups.estimate(log, pcm, identity.load_embedder(voice_path))
                source = "wespeaker"
            else:
                voice_groups.cluster(log, [], [])
                source = "window"
        context_asd.summarize(index, scores, groups, log)
        mappings = context_asd.associate(log, estimated=estimated)
        for row in log:
            for c in row["candidates"]:
                c["bbox"] = data["boxes"][c.pop("first_index")].tolist()
        report = {
            "mode": "context",
            "speaker_source": source,
            "cache_hit": hit,
            "mappings": mappings,
            "tracks": groups,
        }
    else:
        log, mapping = legacy_scores(
            video, args, n, net, data, pcm, segments, turns, cuts
        )
        groups = {int(t): int(t) for t in np.unique(index[:, 1])}
        report = {
            "mode": "legacy",
            "cache_hit": hit,
            "mappings": [
                {"shot": s, "speaker": p, "track": t} for (s, p), t in mapping.items()
            ],
        }
    choices = edit_targets(log, data, groups, segments, args.start, dub)
    Path(args.work, "speaker_map.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    Path(args.work, "asd.json").write_text(json.dumps(log, indent=2), encoding="utf8")
    return choices


def make_rows(segments, n, start, shots, pcm):
    turns = {id(seg): i for i, seg in enumerate(segments)}
    cuts = np.flatnonzero(np.diff(shots[:n])) + 1
    log = []
    for left, right, seg in windows(segments, n, start):
        edges = [left, *map(int, cuts[(cuts > left) & (cuts < right)]), right]
        for a, b in itertools.pairwise(edges):
            clip = pcm[640 * a : 640 * b]
            silent = len(clip) < (b - a) * 640 - 320 or np.std(clip) < 60
            log.append(
                {
                    "start": a,
                    "end": b,
                    "shot": int(shots[a]),
                    "turn": turns[id(seg)],
                    "speaker": seg.get("speaker_id"),
                    "silent": bool(silent),
                }
            )
    return log


def edit_targets(log, data, groups, segments, start, dub):
    choices = {}
    index = data["index"]
    for row in log:
        winner = row["selected"]
        row["edited_frames"] = 0
        if winner is None:
            continue
        seg = segments[row["turn"]]
        begin = float(seg.get("effective_start_sec", seg["start_sec"]))
        stop = begin + float(
            seg.get("synced_tts_duration_sec", seg["end_sec"] - seg["start_sec"])
        )
        lo, hi = np.searchsorted(index[:, 0], [row["start"], row["end"]])
        for k in range(lo, hi):
            gi, tid = map(int, index[k])
            if groups[tid] != winner or not begin <= start + (gi + 0.5) / 25 < stop:
                continue
            activity = dub[max(0, gi - 2) * 640 : (gi + 3) * 640]
            if len(activity) and np.max(np.abs(activity)) > 0.003:
                choices[gi] = (
                    (row["start"], tid),
                    (tuple(data["boxes"][k]), data["landmarks"][k]),
                )
                row["edited_frames"] += 1
    return choices


def legacy_scores(video, args, n, net, data, pcm, segments, turns, cuts):
    import cv2
    import torch

    index = data["index"]
    log = []
    cap = cv2.VideoCapture(str(video))
    cursor = 0
    try:
        for left, right, seg in windows(segments, n, args.start):
            edges = [left, *map(int, cuts[(cuts > left) & (cuts < right)]), right]
            for a, b in itertools.pairwise(edges):
                row = {
                    "start": a,
                    "end": b,
                    "shot": int(data["shots"][a]),
                    "turn": turns[id(seg)],
                    "speaker": seg.get("speaker_id"),
                    "candidates": [],
                }
                log.append(row)
                clip = pcm[640 * a : 640 * b]
                if b - a < 15 or len(clip) < (b - a) * 640 - 320 or np.std(clip) < 60:
                    row["reason"] = "short_or_silent"
                    continue
                clip = np.pad(clip, (0, (b - a) * 640 - len(clip)))
                lo, hi = np.searchsorted(index[:, 0], [a, b])
                tracks = {}
                for k in range(lo, hi):
                    t, tid = index[k]
                    tracks.setdefault(int(tid), []).append(
                        (int(t) - a, data["boxes"][k], data["landmarks"][k])
                    )
                frames = []
                while cursor < b:
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError("ASD video ended early")
                    if cursor >= a:
                        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                    cursor += 1
                for tid, track in tracks.items():
                    if len(track) < 0.8 * (b - a):
                        continue
                    with torch.inference_mode():
                        raw, delta = score(
                            net,
                            crop(frames, track),
                            clip[track[0][0] * 640 : (track[-1][0] + 1) * 640],
                        )
                    row["candidates"].append(
                        {
                            "id": tid,
                            "raw": raw,
                            "delta": delta,
                            "bbox": track[0][1].tolist(),
                            "first": a + track[0][0],
                        }
                    )
                row["candidates"].sort(key=lambda c: c["raw"], reverse=True)
    finally:
        cap.release()
    mapping = learn_map(log)
    for row in log:
        winner, reason = route(row, mapping)
        row.update(selected=winner, reason=reason)
    return log, mapping
