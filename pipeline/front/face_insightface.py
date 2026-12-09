"""InsightFace(buffalo_l): 프레임마다 얼굴을 검출해 상자 그린 영상·CSV·특징 벡터를 남긴다.

python pipeline/front/face_insightface.py <영상> [결과 폴더]
"""
import csv
import os
import subprocess
import sys

import cv2
import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis
from tqdm import tqdm

# ===== 설정 =====
SRC       = sys.argv[1]                                # 입력 영상
OUT_DIR   = sys.argv[2] if len(sys.argv) > 2 else '.'  # 결과 폴더
STEP      = 1                    # N프레임마다 한 번 검출 (2~3이면 그만큼 빨라짐)
LIMIT_SEC = None                 # 처음엔 30초만 시험. 전체를 돌릴 땐 None
DET_SIZE  = (640, 640)           # 작은 얼굴을 놓치면 (1024, 1024)
MODULES   = None                 # None이면 전부 실행. 위치·특징 벡터만 필요하면 ['detection', 'recognition'] (빨라짐, 나이·성별 빠짐)

# ===== 1. 모델 불러오기 =====
try:
    ort.preload_dlls()           # torch와 함께 깔린 CUDA·cuDNN을 미리 불러옴
except Exception:
    pass

app = FaceAnalysis(name='buffalo_l', allowed_modules=MODULES,
                   providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=DET_SIZE)
prov = app.models['detection'].session.get_providers()
print('실행 장치:', prov[0])
if prov[0] != 'CUDAExecutionProvider':
    raise SystemExit('GPU가 안 잡혀서 멈춤 → onnxruntime-gpu 설치와 CUDA·cuDNN 경로 확인')

# ===== 2. 영상 처리 =====
os.makedirs(OUT_DIR, exist_ok=True)
NAME = os.path.splitext(os.path.basename(SRC))[0]
RAW = os.path.join(OUT_DIR, f'{NAME}_faces_raw.mp4')   # OpenCV가 쓰는 임시 파일 (소리 없음)
OUT = os.path.join(OUT_DIR, f'{NAME}_faces.mp4')       # 최종 결과 (소리 있음, H.264)
CSV = os.path.join(OUT_DIR, f'{NAME}_faces.csv')
NPY = os.path.join(OUT_DIR, f'{NAME}_embeddings.npy')

cap = cv2.VideoCapture(SRC)
assert cap.isOpened(), f'영상을 못 열었음: {os.path.abspath(SRC)} 에 파일이 있는지 확인'
fps = cap.get(cv2.CAP_PROP_FPS)
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if LIMIT_SEC:
    N = min(N, int(fps * LIMIT_SEC))
print(f'{W}x{H}, {fps:.2f}fps, 처리할 프레임 {N}개 ({N/fps:.1f}초)')

writer = cv2.VideoWriter(RAW, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
rows, embs, faces = [], [], []
for i in tqdm(range(N)):
    ok, frame = cap.read()
    if not ok:
        break
    if i % STEP == 0:                     # 검출 안 하는 프레임엔 직전 결과를 그대로 그림
        faces = app.get(frame)
        for j, f in enumerate(faces):
            x1, y1, x2, y2 = f.bbox.astype(int)
            rows.append([i, round(i / fps, 3), j, x1, y1, x2, y2,
                         round(float(f.det_score), 3), f.sex, f.age])
            embs.append(f.normed_embedding)
    writer.write(app.draw_on(frame, faces))
cap.release(); writer.release()

# ===== 3. 원본 소리 붙이기 + 브라우저에서 재생되는 형식으로 다시 인코딩 =====
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', RAW, '-i', SRC,
                '-map', '0:v', '-map', '1:a?',
                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac',
                '-shortest', OUT], check=True)
os.remove(RAW)

# ===== 4. 프레임별 결과 저장 =====
with open(CSV, 'w', newline='') as fp:
    w = csv.writer(fp)
    w.writerow(['frame', 'time_s', 'face_idx', 'x1', 'y1', 'x2', 'y2', 'score', 'sex', 'age'])
    w.writerows(rows)
np.save(NPY, np.array(embs))   # 512차원 벡터, CSV와 행 순서가 같음
print(f'얼굴 검출 {len(rows)}건 | 결과: {OUT}, {CSV}, {NPY}')
