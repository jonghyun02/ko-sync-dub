"""Mel-Band RoFormer(audio-separator): 영상의 소리를 보컬과 반주로 나눈다.

python pipeline/front/separate_roformer.py <영상> [결과 폴더]
"""
import glob
import os
import subprocess
import sys

VIDEO = sys.argv[1]
OUT   = sys.argv[2] if len(sys.argv) > 2 else "out"
MODEL = "vocals_mel_band_roformer.ckpt"   # Kim 원본 모델

os.makedirs(OUT, exist_ok=True)
WAV = os.path.join(OUT, os.path.splitext(os.path.basename(VIDEO))[0] + ".wav")

# 1) 영상에서 소리만 뽑아 wav로 저장
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", VIDEO,
                "-vn", "-ac", "2", "-ar", "44100", WAV], check=True)

# 2) 분리 실행
subprocess.run(["audio-separator", WAV, "--model_filename", MODEL,
                "--output_dir", OUT, "--output_format", "WAV"], check=True)

# 3) 결과 확인
outs = sorted(f for f in glob.glob(f"{OUT}/*") if f != WAV)
print("\n".join(outs))