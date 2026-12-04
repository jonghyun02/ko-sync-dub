"""Test stand-in for MuseTalk scripts/inference.py: same CLI, same output paths and coord pickle.

Output video = input frames cut to floor(audio_sec * 25) frames, muxed with the given audio.
Coords come from ted_faces.csv (real face boxes of ted.mp4) so the crop step is realistic.
"""
import argparse
import csv
import math
import os
import pickle
import subprocess
import wave

import numpy as np

SEG_START = {"front": 193.40, "side": 277.50}

p = argparse.ArgumentParser()
p.add_argument("--inference_config")
p.add_argument("--result_dir")
p.add_argument("--unet_model_path")
p.add_argument("--unet_config")
p.add_argument("--version")
p.add_argument("--batch_size", type=int)
p.add_argument("--saved_coord", action="store_true")
p.add_argument("--use_saved_coord", action="store_true")
p.add_argument("--use_float16", action="store_true")
args = p.parse_args()

tasks, cur = {}, None
for line in open(args.inference_config):
    if line.strip() and not line.startswith(" "):
        cur = line.strip().rstrip(":")
        tasks[cur] = {}
    elif line.strip():
        k, v = line.strip().split(":", 1)
        tasks[cur][k] = v.strip().strip('"')

faces = {}
for r in csv.DictReader(open("/test/ted_faces.csv", encoding="utf-8")):
    if float(r["score"]) > 0.5:
        faces.setdefault(int(r["frame"]), (int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])))

for tid, t in tasks.items():
    try:
        video, audio = t["video_path"], t["audio_path"]
        base = os.path.basename(video).split(".")[0]
        temp_dir = os.path.join(args.result_dir, args.version)
        os.makedirs(temp_dir, exist_ok=True)
        pkl = os.path.join(args.result_dir, "../", base + ".pkl")
        n_in = int(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                                   "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", video],
                                  capture_output=True, text=True, check=True).stdout.strip())
        if args.use_saved_coord and os.path.exists(pkl):
            print("Using saved coordinates")
            coords = pickle.load(open(pkl, "rb"))
        else:
            print("Extracting landmarks... (fake)")
            coords = []
            for i in range(n_in):
                b = faces.get(int(round((SEG_START[base] + i / 25) * 30)))
                coords.append(tuple(np.int64(v) for v in b) if b else (0.0, 0.0, 0.0, 0.0))
            pickle.dump(coords, open(pkl, "wb"))
        with wave.open(audio) as w:
            n_out = math.floor(w.getnframes() / w.getframerate() * 25)
        out = os.path.join(temp_dir, t["result_name"])
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video, "-i", audio, "-map", "0:v", "-map", "1:a",
                        "-frames:v", str(n_out), "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", out], check=True)
        if not args.saved_coord:
            os.remove(pkl)
        print(f"Results saved to {out}  ({n_in} in -> {n_out} out frames)")
    except Exception as e:
        print("Error occurred during processing:", e)
