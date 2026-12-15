"""Offline appearance association of disjoint face tracks. No external gallery."""

from pathlib import Path

import numpy as np


def load_embedder(path):
    import onnxruntime as ort

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(Path(path)), sess_options=opt, providers=["CPUExecutionProvider"]
    )


def appearance(video, data, session):
    """Sample up to five aligned crops per contiguous track. Keep vectors in memory."""
    import cv2
    from insightface.utils.face_align import norm_crop

    index = data["index"]
    members = {}
    for k, (_, tid) in enumerate(index):
        members.setdefault(int(tid), []).append(k)
    samples = {}
    for tid, keys in members.items():
        count = min(5, 1 + len(keys) // 12)
        for j in range(count):
            k = keys[(2 * j + 1) * len(keys) // (2 * count)]
            samples.setdefault(int(index[k, 0]), []).append((tid, k))
    vectors = {}
    if not samples:
        return vectors
    cap = cv2.VideoCapture(str(video))
    try:
        for t in range(max(samples) + 1):
            if not cap.grab():
                raise RuntimeError("Video ended before the last appearance sample")
            if t not in samples:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise RuntimeError("Failed to read appearance sample")
            for tid, k in samples[t]:
                points = data["landmarks"][k, [38, 88, 86, 52, 61]].astype(np.float32)
                if np.linalg.norm(points[0] - points[1]) < 8:
                    continue
                image = norm_crop(frame, points, image_size=112)
                blob = cv2.dnn.blobFromImage(
                    image, 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True
                )
                vec = session.run(None, {session.get_inputs()[0].name: blob})[0].ravel()
                norm = np.linalg.norm(vec)
                if norm > 1e-6 and np.isfinite(norm):
                    vectors[tid] = vectors.get(tid, 0) + vec / norm
    finally:
        cap.release()
    return {tid: v / max(1e-6, np.linalg.norm(v)) for tid, v in vectors.items()}


def similarities(video, data, session):
    """Pairwise cosines for temporally disjoint tracks within a bounded horizon."""
    vectors = appearance(video, data, session)
    spans = {}
    for frame, tid in data["index"]:
        spans.setdefault(int(tid), [int(frame), int(frame)])[1] = int(frame)
    ids = sorted(vectors, key=lambda tid: spans[tid][0])
    edges = []
    for pos, tid in enumerate(ids):
        end = spans[tid][1]
        for j in range(pos + 1, len(ids)):
            other = ids[j]
            if spans[other][0] - end > 25 * 120:
                break
            if spans[other][0] > end:
                similarity = float(vectors[tid] @ vectors[other])
                if similarity >= 0.12:
                    edges.append((similarity, tid, other))
    return sorted(edges, reverse=True)


def consolidate(index, edges, threshold=0.4):
    """Agglomerate by cosine, disallowing overlap even via transitive links."""
    spans = {}
    for t, tid in index:
        spans.setdefault(int(tid), [int(t), int(t)])[1] = int(t)
    parent = {i: i for i in spans}
    groups = {i: [i] for i in spans}
    for score, a, b in edges:
        if score < threshold:
            continue
        x, y = parent[a], parent[b]
        if x == y:
            continue
        if len(groups[x]) < len(groups[y]):
            x, y = y, x
        if any(
            spans[i][0] <= spans[j][1] and spans[j][0] <= spans[i][1]
            for i in groups[x]
            for j in groups[y]
        ):
            continue
        for i in groups[y]:
            parent[i] = x
        groups[x].extend(groups.pop(y))
    return {i: min(group) for group in groups.values() for i in group}
