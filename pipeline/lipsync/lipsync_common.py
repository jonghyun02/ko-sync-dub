"""LatentSync 실행기(run_long.py)와 얼굴 전처리(prep_faces.py)가 공유하는 도우미."""

from __future__ import annotations

import json
import os
import subprocess
import sys

FACE_CACHE_FORMAT = 1


def latentsync_repo() -> str:
    return os.environ.get("LATENTSYNC_DIR") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "third_party", "LatentSync"
    )


def enter_latentsync_repo() -> str:
    """LatentSync 저장소로 작업 디렉터리를 옮기고 sys.path 맨 앞에 올린다."""
    repo = latentsync_repo()
    os.chdir(repo)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    return repo


def patch_face_size(min_w: int, min_h: int) -> None:
    """FaceDetector 의 고정 기준(너비 50·높이 80 픽셀)을 바꾼다. 나머지 판정은 원본과 같다."""
    import numpy as np
    import latentsync.utils.face_detector as fdm

    def __call__(self, frame, threshold=0.5):
        best, max_size = None, 0
        for face in self.app.get(frame):
            x1, y1, x2, y2 = face.bbox.astype(np.int_).tolist()
            w, h = x2 - x1, y2 - y1
            if h <= 0 or w < min_w or h < min_h:
                continue
            if w / h > 1.5 or w / h < 0.2:
                continue
            if face.det_score < threshold:
                continue
            if w * h > max_size:
                max_size, best = w * h, face
        if best is None:
            return None, None
        # affine_transform 은 bbox 가 None 인지만 보고 106점 랜드마크만 쓴다
        return tuple(best.bbox.astype(np.int_).tolist()), np.round(best.landmark_2d_106).astype(np.int_)

    fdm.FaceDetector.__call__ = __call__


def run(cmd: list) -> None:
    print(" ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True)


def probe_frames(path: str) -> tuple[int, int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_packets,width,height", "-of", "json", path],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
    ).stdout
    s = json.loads(out)["streams"][0]
    return int(s["nb_read_packets"]), int(s["width"]), int(s["height"])


def trim_args(start: float, duration: float) -> list[str]:
    trim: list[str] = []
    if start > 0:
        trim += ["-ss", f"{start}"]
    if duration > 0:
        trim += ["-t", f"{duration}"]
    return trim


def make_video25(video: str, out_path: str, start: float = 0.0, duration: float = 0.0) -> None:
    """run_long.py 와 prep_faces.py 가 비트 단위로 같은 25fps 입력 영상을 만든다."""
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-nostdin", *trim_args(start, duration),
         "-i", video, "-an", "-r", "25", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", out_path])
