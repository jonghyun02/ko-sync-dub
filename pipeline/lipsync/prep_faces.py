"""립싱크 전에 얼굴 전처리(InsightFace 검출·랜드마크·정렬 잘라내기)만 미리 해 두는 도구.

더빙 대본을 사람이 보는 동안 뒤에서 돌려 두면, 나중에 run_long.py --face-cache 가
얼굴을 다시 찾지 않고 이 결과를 그대로 쓴다. UNet·VAE·Whisper 는 올리지 않는다.

쓰는 법(LatentSync 가상환경 파이썬으로. 저장소 위치는 환경변수 LATENTSYNC_DIR(서버가 넘겨 줌), 없으면 이 저장소의 third_party\\LatentSync. 도구가 그 폴더로 옮겨 가서 돌므로 파일 경로는 절대 경로로 준다)
    <LatentSync>\\.venv\\Scripts\\python.exe pipeline\\lipsync\\prep_faces.py --video 원본.mp4 --work 캐시폴더 \\
        [--min-face-w 24 --min-face-h 36] [--start 초 --duration 초]
    <LatentSync>\\.venv\\Scripts\\python.exe pipeline\\lipsync\\run_long.py --video 원본.mp4 --audio 더빙.wav \\
        --out 결과.mp4 --work 작업폴더 --face-cache 캐시폴더

캐시가 쓰이려면 립싱크 쪽과 다음이 같아야 한다: --video(절대 경로·파일 크기·수정 시각), --start,
--duration, --min-face-w, --min-face-h, --config 의 해상도(data.resolution), 형식 번호.
--skip-frames 를 주면 평활 상태가 달라지므로 캐시를 쓰지 않는다. 하나라도 다르면 원래대로 바로 계산한다.

캐시 폴더 내용(형식 1)
    video25.mp4    run_long.py 와 같은 ffmpeg 명령으로 만든 25fps 영상(립싱크가 이 파일을 그대로 읽음)
    faces.bin      얼굴이 잡힌 프레임마다 정렬된 얼굴(해상도×해상도×3, uint8, RGB)을 PNG 로 이어 붙인 것(무손실)
    index.npz      프레임별 배열(길이 = 읽은 프레임 수)
                     has_face uint8   1=얼굴 있음, 0=없음(이 프레임에서 평활 상태 초기화)
                     offset   int64   faces.bin 안 PNG 시작 위치, length int32 바이트 수
                     affine   float16 [2,3] 정렬 행렬(평활 적용 뒤, 원본이 쓰는 float16 그대로)
                     box      int32   [4] 잘라낸 얼굴 크기 [0,0,너비,높이]
    progress.json  {frames_total, frames_done, faces, eta_s, elapsed_s, done, error} 를 25프레임마다 갱신
    done.json      맨 마지막에 원자적으로 씀. 있으면 완료. 형식 번호·프레임 수·W·H·원본 경로·크기·mtime·
                   start·duration·min-face·해상도·video25.mp4/faces.bin 크기가 들어 있다.
                   시작할 때 지우므로, 없으면 진행 중이거나 실패(또는 중간에 죽음).

평활(정렬 행렬의 p_bias)은 립싱크 실행과 똑같이 0번 프레임부터 이어 가며, 얼굴이 없는 프레임에서
초기화한다. 그래서 저장된 affine·얼굴은 run_long.py 가 그 자리에서 계산하는 값과 비트 단위로 같다.
실패하면 progress.json 의 error 에 이유를 적고 0 이 아닌 코드로 끝난다(done.json 없음).

주의: 캐시 폴더는 립싱크 --work 와 따로 둘 것(서버가 --work 를 지우고 시작함). 립싱크가 읽는 중인 캐시
폴더에 prep 을 다시 돌리지 말 것(faces.bin 을 새로 씀). VRAM 은 약 0.5GB(InsightFace + 정렬기).
크기: 얼굴 프레임당 약 85~95KB(해상도 256 기준), 얼굴이 계속 나오면 1분에 약 130~160MB(video25 포함).
"""

import argparse
import io
import json
import os
import subprocess
import sys
import time

_ORIG_CWD = os.getcwd()
REPO = os.environ.get("LATENTSYNC_DIR") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "third_party", "LatentSync")


def _resolve_user_path(p):
    return p if not p or os.path.isabs(p) else os.path.abspath(os.path.join(_ORIG_CWD, p))


def _enter_repo():
    if not os.path.isdir(REPO):
        raise FileNotFoundError(f"LatentSync 저장소 폴더가 없습니다: {REPO}")
    os.chdir(REPO)
    if REPO not in sys.path:
        sys.path.insert(0, REPO)


FORMAT_VERSION = 1


def patch_face_size(min_w, min_h):
    """run_long.py 의 같은 함수 그대로(검출 기준 크기만 바꿈)."""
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
        return tuple(best.bbox.astype(np.int_).tolist()), np.round(best.landmark_2d_106).astype(np.int_)

    fdm.FaceDetector.__call__ = __call__


def _write_json_atomic(path, data):
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        for _ in range(40):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                time.sleep(0.05)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def run(cmd):
    print(" ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True)


def _configure_console():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def probe_frames(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_packets,width,height", "-of", "json", path],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
    ).stdout
    streams = json.loads(out).get("streams") or []
    if not streams:
        raise RuntimeError(f"비디오 스트림을 찾지 못했습니다: {path}")
    s = streams[0]
    return int(s["nb_read_packets"]), int(s["width"]), int(s["height"])


def main():
    _configure_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--work", required=True, help="캐시 폴더(립싱크 --work 와 다른 폴더로)")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--config", default="configs/unet/stage2.yaml", help="립싱크와 같은 설정(해상도만 씀)")
    ap.add_argument("--min-face-w", type=int, default=50)
    ap.add_argument("--min-face-h", type=int, default=80)
    args = ap.parse_args()
    args.video = _resolve_user_path(args.video)
    args.work = _resolve_user_path(args.work)
    _enter_repo()
    import cv2
    import numpy as np
    from omegaconf import OmegaConf

    from latentsync.utils.image_processor import ImageProcessor, load_fixed_mask

    if (args.min_face_w, args.min_face_h) != (50, 80):
        patch_face_size(args.min_face_w, args.min_face_h)

    os.makedirs(args.work, exist_ok=True)
    done_path = os.path.join(args.work, "done.json")
    if os.path.exists(done_path):
        os.remove(done_path)
    progress_path = os.path.join(args.work, "progress.json")
    t_start = time.time()
    prog = {"frames_total": None, "frames_done": 0, "faces": 0, "eta_s": None, "done": False, "error": None}

    def write_progress(t_loop=None):
        prog["elapsed_s"] = round(time.time() - t_start, 1)
        d, n = prog["frames_done"], prog["frames_total"]
        if t_loop is not None and d and n:
            prog["eta_s"] = round((time.time() - t_loop) / d * (n - d), 1)
        try:
            _write_json_atomic(progress_path, prog)
        except OSError:
            pass

    write_progress()
    try:
        src = os.path.abspath(args.video)
        st = os.stat(src)

        # 1. 25fps 영상(run_long.py 와 같은 명령)
        trim = []
        if args.start > 0:
            trim += ["-ss", f"{args.start}"]
        if args.duration > 0:
            trim += ["-t", f"{args.duration}"]
        video25 = os.path.join(args.work, "video25.mp4")
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-nostdin", *trim, "-i", args.video,
             "-an", "-r", "25", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
             "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", video25])
        n_video, W, H = probe_frames(video25)
        if n_video <= 0:
            raise RuntimeError(f"25fps 영상 프레임 수가 0입니다: {video25}")
        prog["frames_total"] = n_video
        write_progress()

        # 2. 얼굴 검출기·정렬기만(run_long.py 와 같은 생성 방식)
        config = OmegaConf.load(args.config)
        res = config.data.resolution
        mask_image = load_fixed_mask(res, config.data.mask_image_path)
        ip = ImageProcessor(res, device="cuda", mask_image=mask_image)
        restorer = ip.restorer

        # 3. 프레임마다 run_long.py 의 반복문과 같은 순서로 정렬·평활
        has_face, offset, length, affine, box = [], [], [], [], []
        pos = 0
        cap = cv2.VideoCapture(video25)
        if not cap.isOpened():
            raise RuntimeError(f"25fps 영상을 열 수 없습니다: {video25}")
        t_loop = time.time()
        try:
            with open(os.path.join(args.work, "faces.bin"), "wb") as fb:
                for gi in range(n_video):
                    ok, bgr = cap.read()
                    if not ok:
                        print(f"프레임 {gi} 에서 읽기 끝", flush=True)
                        break
                    frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    try:
                        face, bx, aff = ip.affine_transform(frame)
                    except RuntimeError as e:
                        if str(e) != "Face not detected":
                            raise  # 메모리 부족 등은 '얼굴 없음'으로 굳히지 않고 실패 처리
                        face = None
                    if face is None:
                        restorer.p_bias = None  # run_long.py 와 같이 평활 초기화
                        has_face.append(0)
                        offset.append(pos)
                        length.append(0)
                        affine.append(np.zeros((2, 3), np.float16))
                        box.append([0, 0, 0, 0])
                    else:
                        hwc = np.ascontiguousarray(face.permute(1, 2, 0).numpy())
                        ok_enc, png = cv2.imencode(".png", hwc, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                        if not ok_enc:
                            raise RuntimeError(f"PNG 인코딩 실패: 프레임 {gi}")
                        fb.write(png.tobytes())
                        has_face.append(1)
                        offset.append(pos)
                        length.append(len(png))
                        pos += len(png)
                        affine.append(aff.squeeze(0).cpu().numpy().astype(np.float16))
                        box.append([int(v) for v in bx])
                        prog["faces"] += 1
                    prog["frames_done"] = gi + 1
                    if (gi + 1) % 25 == 0:
                        write_progress(t_loop)
        finally:
            cap.release()

        if not has_face:
            raise RuntimeError("영상에서 프레임을 읽지 못했습니다.")

        buf = io.BytesIO()
        np.savez(buf, has_face=np.array(has_face, np.uint8), offset=np.array(offset, np.int64),
                 length=np.array(length, np.int32), affine=np.stack(affine).astype(np.float16),
                 box=np.array(box, np.int32))
        index_path = os.path.join(args.work, "index.npz")
        tmp_index = f"{index_path}.{os.getpid()}.tmp"
        try:
            with open(tmp_index, "wb") as f:
                f.write(buf.getvalue())
            for _ in range(40):
                try:
                    os.replace(tmp_index, index_path)
                    break
                except PermissionError:
                    time.sleep(0.05)
            else:
                os.replace(tmp_index, index_path)
        except BaseException:
            try:
                os.unlink(tmp_index)
            except OSError:
                pass
            raise

        # 4. 완료 표시(마지막에 원자적으로)
        meta = {
            "format": FORMAT_VERSION, "n_frames": n_video, "n_cached": len(has_face), "n_faces": prog["faces"],
            "W": W, "H": H, "resolution": int(res),
            "video": src, "video_size": st.st_size, "video_mtime_ns": st.st_mtime_ns,
            "start": args.start, "duration": args.duration,
            "min_face_w": args.min_face_w, "min_face_h": args.min_face_h,
            "faces_bin_bytes": pos, "video25_bytes": os.path.getsize(video25),
            "index_npz_bytes": os.path.getsize(index_path),
            "prep_s": round(time.time() - t_start, 1),
        }
        _write_json_atomic(done_path, meta)
        prog["done"], prog["eta_s"] = True, 0
        write_progress()
        print("끝", json.dumps(meta, ensure_ascii=False), flush=True)
    except BaseException as e:
        prog["error"] = f"{type(e).__name__}: {e}"
        write_progress()
        raise


if __name__ == "__main__":
    main()
