"""립싱크 결과마다 SyncNet 점수(LSE-C, 높을수록 입과 소리가 맞음)와 어긋남(프레임)을 잰다.

LatentSync 저장소의 eval 코드(eval/eval_sync_conf.py 와 같은 계산)를 그 가상환경으로 돌린다.
실행: D:\\latensync\\LatentSync\\.venv\\Scripts\\python.exe sync_eval.py <작업 목록 json> <결과 csv>
작업 목록: [{"name": "...", "video": "영상 경로", "audio": "소리 경로(없으면 영상 소리)"}, ...]
audio 를 주면 영상에 그 소리를 입혀 잰다(대조군: 원본 입 + 다른 소리).
"""
import csv
import json
import os
import subprocess
import sys

REPO = r"D:\latensync\LatentSync"
os.chdir(REPO)
sys.path.insert(0, REPO)

import torch  # noqa: E402
from eval.syncnet import SyncNetEval  # noqa: E402
from eval.syncnet_detect import SyncNetDetector  # noqa: E402
from eval.eval_sync_conf import syncnet_eval  # noqa: E402

jobs = json.load(open(sys.argv[1], encoding="utf-8"))
out_csv = sys.argv[2]
tmp = os.path.join(os.path.dirname(os.path.abspath(out_csv)), "sync_tmp")
os.makedirs(tmp, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
syncnet = SyncNetEval(device=device)
syncnet.loadParameters("checkpoints/auxiliary/syncnet_v2.model")
detector = SyncNetDetector(device=device, detect_results_dir=os.path.join(tmp, "detect"))

rows = []
for i, job in enumerate(jobs):
    video = job["video"]
    if job.get("audio"):
        mixed = os.path.join(tmp, f"mix_{i}.mp4").replace("\\", "/")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-i", job["audio"], "-map", "0:v", "-map", "1:a",
                        "-c:v", "copy", "-c:a", "aac", "-shortest", mixed], check=True)
        video = mixed
    try:
        offset, conf = syncnet_eval(syncnet, detector, video, os.path.join(tmp, "eval"),
                                    detect_results_dir=os.path.join(tmp, "detect"))
        rows.append({"name": job["name"], "LSE-C": round(conf, 2), "offset_frames": offset})
    except Exception as e:  # 얼굴을 못 찾는 등
        rows.append({"name": job["name"], "LSE-C": None, "offset_frames": None, "error": str(e)[:200]})
    print(rows[-1], flush=True)

with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["name", "LSE-C", "offset_frames", "error"])
    w.writeheader()
    w.writerows(rows)
