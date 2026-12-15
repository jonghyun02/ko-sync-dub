"""25 fps scene-local face tracks, independent of ASR and the dubbed timeline."""
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np


def project(box, matrix):
    l, t, r, b = box
    points = np.array([[l,t,1], [r,t,1], [l,b,1], [r,b,1]]) @ matrix.T
    return np.r_[points.min(0), points.max(0)]


def movement(old, gray, scale):
    """Estimate camera motion in input pixel coordinates, or fall back to ordinary IoU."""
    import cv2
    points = cv2.goodFeaturesToTrack(old, 250, .01, 9)
    if points is None or len(points) < 15:
        return None
    new, status, err = cv2.calcOpticalFlowPyrLK(old, gray, points, None)
    if new is None:
        return None
    good = (status[:,0] == 1) & (err[:,0] < 25)
    if good.sum() < 12:
        return None
    matrix, mask = cv2.estimateAffinePartial2D(
        points[good]*scale, new[good]*scale, method=cv2.RANSAC,
        ransacReprojThreshold=max(2, 5*scale/3))
    if matrix is None or mask.sum() < max(12, .45*good.sum()):
        return None
    if not .85 < np.linalg.norm(matrix[0,:2]) < 1.15:
        return None
    return matrix


def assign(previous, boxes, next_id, matrix, iou):
    # Only unambiguous pairs inherit a track. Never infer landmarks across a gap.
    if matrix is None and len(previous) == len(boxes) >= 2:
        # A fast pan can defeat sparse flow. Accept only a common displacement
        # with tight residuals and consistent sizes across all visible faces.
        center = lambda box: (box[:2] + box[2:]) / 2
        old = np.stack(sorted(previous.values(), key=lambda b: center(b)[0]))
        new = np.stack(sorted(boxes, key=lambda b: center(b)[0]))
        delta = ((new[:, :2] - old[:, :2]) + (new[:, 2:] - old[:, 2:])) / 2
        shift = np.median(delta, axis=0)
        size = old[:, 2:] - old[:, :2]
        if (np.all(np.abs(shift) <= size) and np.all(np.abs(delta-shift) <= .15*size)
                and np.all(np.abs(new[:, 2:] - new[:, :2] - size) <= .15*size)):
            matrix = np.column_stack((np.eye(2), shift))
    edges = []
    for track, box in previous.items():
        predicted = project(box, matrix) if matrix is not None else box
        for j, current in enumerate(boxes):
            if iou(predicted, current) >= .3:
                edges.append((track, j))
    ids = []
    for j in range(len(boxes)):
        hits = [k for k, idx in edges if idx == j]
        if len(hits) == 1 and sum(k == hits[0] for k, _ in edges) == 1:
            ids.append(hits[0])
        else:
            ids.append(next_id)
            next_id += 1
    return ids, next_id


def fingerprint(video, min_w, min_h):
    digest = hashlib.sha256(f"cmc-v2:buffalo_l:512:{min_w}:{min_h}".encode())
    with open(video, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def track_video(video, detector, min_w, min_h, iou):
    import cv2
    cap = cv2.VideoCapture(str(video))
    indices, boxes, landmarks, shots = [], [], [], []
    previous = {}
    old = None
    shot = next_id = frame = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            found = []
            for face in detector.app.get(rgb):
                box = np.rint(face.bbox).astype(int)
                w,h = box[2:] - box[:2]
                if face.det_score >= .5 and w >= min_w and h >= min_h:
                    found.append((box, np.rint(face.landmark_2d_106).astype(np.int32)))
            h,w = image.shape[:2]
            scale = max(1., w/640)
            gray = cv2.cvtColor(cv2.resize(image, (round(w/scale), round(h/scale))), cv2.COLOR_BGR2GRAY)
            matrix = None
            if old is not None:
                if previous and found:
                    matrix = movement(old, gray, scale)
                if matrix is None and cv2.mean(cv2.absdiff(old, gray))[0] > 35:
                    previous = {}
                    shot += 1
            old = gray
            shots.append(shot)
            ids, next_id = assign(previous, [x[0] for x in found], next_id, matrix, iou)
            previous = {}
            for key, (box, lm) in zip(ids, found):
                previous[key] = box
                indices.append((frame, key))
                boxes.append(box)
                landmarks.append(lm)
            frame += 1
    finally:
        cap.release()
    return dict(index=np.asarray(indices,np.int32).reshape(-1,2),
                boxes=np.asarray(boxes,np.int32).reshape(-1,4),
                landmarks=np.asarray(landmarks,np.int32).reshape(-1,106,2),
                shots=np.asarray(shots,np.int32))


def cached_tracks(video, n, detector, args, iou):
    dest = Path(getattr(args, 'asd_cache', None) or args.work)
    dest.mkdir(exist_ok=True, parents=True)
    path = dest/'face_tracks.npz'
    key = fingerprint(video, args.min_face_w, args.min_face_h)
    if path.exists():
        import zipfile
        try:
            with np.load(path, allow_pickle=False) as data:
                if str(data['key']) == key and len(data['shots']) >= n:
                    return {k:data[k] for k in ('index','boxes','landmarks','shots')}, True
        except (ValueError, KeyError, OSError, EOFError, zipfile.BadZipFile):
            pass
    data = track_video(video, detector, args.min_face_w, args.min_face_h, iou)
    if len(data['shots']) < n:
        raise RuntimeError("ASD input ended before the requested frame count")
    with tempfile.NamedTemporaryFile(dir=dest, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open('wb') as f:
            np.savez_compressed(f, key=key, **data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return data, False
