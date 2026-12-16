"""VidDub 립싱크 실행기입니다(서버 stage_lipsync 전용, conda 환경 viddub 에서 실행).


<처리 순서 정리>
원본 영상을 25fps 고정 프레임률로 맞춘 뒤 장면 전환(hard cut)마다 구간을 나누고,
81프레임 미만 장면은 앞뒤 가장자리 프레임·무음으로 패딩해 VidDub 2-step 전구간 모델로 합성합니다.
얼굴이 잡히지 않는 장면(슬라이드·청중 등)은 원본 프레임을 그대로 통과시키며,
진행 상황은 work/progress.json 에 원자적으로 기록합니다.


<합성 모드 정리>
합성 모드(--mode):
  profile : (기본, V2) 턱 바깥을 보호하면서 측면 시선에서도 보이는 입술 움직임 유지
  jaw     : (V1) 턱 움직임까지 포함하되 목·옷 경계를 부드럽게 보호
  mouth   : 입술 주변만 좁게 합성(infer_shots.py 기본)
  raw     : VidDub 사각 박스+색 보정 출력을 그대로 사용
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

VALID_MODES = ("profile", "mouth", "jaw", "raw")


def _write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        for _ in range(40):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                time.sleep(0.05)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def make_video25(src: Path, dst: Path) -> None:
    """입력을 25fps CFR H.264 영상으로 맞춥니다(오디오 제외)."""
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin", "-y",
        "-i", str(src),
        "-an", "-r", "25", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264", "-crf", "16", "-preset", "veryfast",
        "-pix_fmt", "yuv420p",
        str(dst),
    ]
    subprocess.run(cmd, check=True)


class _ProgressWriter:
    """Mp4StreamWriter 를 감싸 프레임 진행률·ETA 를 progress.json 에 기록합니다."""

    def __init__(self, inner, progress_path: Path, frames_total: int, shots_total: int, mode: str) -> None:
        self.inner = inner
        self.progress_path = progress_path
        self.frames_total = frames_total
        self.shots_total = shots_total
        self.mode = mode
        self.frames_done = 0
        self.frames_synced = 0
        self.frames_passthrough = 0
        self.shots_done = 0
        self._t0 = time.monotonic()
        self._last_flush = 0.0

    def write(self, frames, *, synced: bool = True) -> None:
        self.inner.write(frames)
        n = len(frames)
        self.frames_done += n
        if synced:
            self.frames_synced += n
        else:
            self.frames_passthrough += n
        now = time.monotonic()
        if now - self._last_flush >= 1.0 or self.frames_done >= self.frames_total:
            self.flush("render")

    def finish_shot(self) -> None:
        self.shots_done += 1
        self.flush("render")

    def flush(self, phase: str) -> None:
        elapsed = max(0.001, time.monotonic() - self._t0)
        rem = max(0, self.frames_total - self.frames_done)
        eta_s = (elapsed / self.frames_done * rem) if self.frames_done > 0 and rem > 0 else 0.0
        _write_json_atomic(
            self.progress_path,
            {
                "phase": phase,
                "mode": self.mode,
                "frames_done": self.frames_done,
                "frames_total": self.frames_total,
                "frames_synced": self.frames_synced,
                "frames_passthrough": self.frames_passthrough,
                "shots_done": self.shots_done,
                "shots_total": self.shots_total,
                "eta_s": round(eta_s, 1),
            },
        )
        self._last_flush = time.monotonic()


class _CompositeWriter:
    """장면별 VidDub 생성 프레임에 선택한 보호 합성(profile·jaw·mouth·raw)을 적용합니다."""

    def __init__(self, writer: _ProgressWriter, source, landmarks, mode: str, paste_mouth_fn, detect_lm_fn) -> None:
        self.writer = writer
        self.source = iter(source)
        self.lm = landmarks
        self.mode = mode
        self.paste_mouth = paste_mouth_fn
        self.detect_landmarks = detect_lm_fn
        self.count = 0

    def write(self, frames) -> None:
        if self.mode == "raw":
            for _ in range(len(frames)):
                next(self.source)
            self.count += len(frames)
            self.writer.write(frames, synced=True)
            return
        predicted = self.detect_landmarks(frames)[0] if self.mode == "mouth" else None
        out = []
        for k, frame in enumerate(frames):
            src = next(self.source)
            lm = self.lm[self.count]
            if self.mode == "profile":
                blended = self.paste_mouth(src, frame, lm, keep_profile=True)
            elif self.mode == "jaw":
                blended = self.paste_mouth(src, frame, lm, keep_jaw=True)
            else:
                blended = self.paste_mouth(src, frame, lm, predicted[k], keep_jaw=False)
            out.append(blended)
            self.count += 1
        self.writer.write(out, synced=True)


def run_viddub(
    *,
    viddub_dir: Path,
    model_dir: Path,
    weight_root: Path,
    video: Path,
    audio: Path,
    out: Path,
    work: Path,
    mode: str = "profile",
    cut_threshold: float = 10.0,
    seed: int = 0,
    single_speaker: bool = True,
) -> dict:
    if mode not in VALID_MODES:
        raise ValueError(f"지원하지 않는 VidDub 합성 모드: {mode!r} (가능: {', '.join(VALID_MODES)})")
    viddub_dir = viddub_dir.resolve()
    work = work.resolve()
    out = out.resolve()
    work.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    progress_path = work / "progress.json"

    _write_json_atomic(progress_path, {"phase": "prepare", "mode": mode, "frames_done": 0, "frames_total": 0})
    video25 = work / "video25.mp4"
    print(f"[VidDub] 25fps 영상 준비 중: {video.name}", flush=True)
    make_video25(video, video25)

    # VidDub 저장소를 sys.path 맨 앞에 올립니다(torch → mediapipe → decord 순서는 load_inference_runtime 이 보장)
    if str(viddub_dir) not in sys.path:
        sys.path.insert(0, str(viddub_dir))

    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    from scripts import infer, infer_shots
    from viddub.full_context import inference as v_inf
    from viddub.full_context.shot_composite import paste_mouth, shot_boundaries

    _write_json_atomic(progress_path, {"phase": "load", "mode": mode, "frames_done": 0, "frames_total": 0})
    print(f"[VidDub] 모델 불러오는 중 (mode={mode}, weights={weight_root})", flush=True)
    rt = infer.load_inference_runtime(model_dir, weight_root)

    reader = infer.decord.VideoReader(str(video25), num_threads=2)
    fps = float(reader.get_avg_fps())
    n = len(reader)
    if n < 1 or not np.isfinite(fps) or fps <= 0:
        raise RuntimeError(f"25fps 영상을 읽지 못했습니다: {video25}")

    samples = infer.librosa.load(str(audio), sr=16000, mono=True)[0]
    length = round(n * 16000 / fps)
    samples = np.pad(samples[:length], (0, max(0, length - len(samples))))

    whole = infer_shots.Shot(reader, 0, n)
    cuts = shot_boundaries(whole, cut_threshold)
    shots_total = max(1, len(cuts) - 1)
    print(f"[VidDub] 총 {n}프레임({fps:.2f}fps), 장면 {shots_total}개: {cuts}", flush=True)

    report = {
        "engine": "viddub",
        "mode": mode,
        "frames": n,
        "fps": fps,
        "cuts": cuts,
        "shots": [],
    }

    with infer.Mp4StreamWriter(out, whole.width, whole.height, audio=samples, fps=fps) as raw_writer:
        prog_writer = _ProgressWriter(raw_writer, progress_path, n, shots_total, mode)
        prog_writer.flush("render")
        for idx, (start, stop) in enumerate(zip(cuts, cuts[1:]), 1):
            shot = infer_shots.Shot(reader, start, stop)
            lm, count = v_inf.detect_landmarks_iter(
                shot.iter_chunks(), shot.num_frames, shot.height, shot.width
            )
            lm, rejected = v_inf.clean_landmark_track(lm, shot.height, shot.width)
            if not single_speaker:
                lm[count != 1] = np.nan
            valid = np.isfinite(lm).all(axis=(1, 2))
            item = {
                "shot": idx,
                "start": start,
                "stop": stop,
                "valid": int(valid.sum()),
                "rejected": int(rejected),
            }
            report["shots"].append(item)
            if not valid.any():
                item["mode"] = "passthrough"
                print(f"[VidDub] 장면 {idx}/{shots_total} ({start}..{stop}): 얼굴 없음 → 원본 통과", flush=True)
                for chunk in shot.iter_chunks():
                    prog_writer.write(chunk, synced=False)
                prog_writer.finish_shot()
                continue

            part, part_samples, skip = infer_shots.pad_shot(shot, samples, start, stop, fps)
            comp_writer = _CompositeWriter(
                prog_writer, shot, lm, mode, paste_mouth, v_inf.detect_landmarks
            )
            trim_writer = infer.TrimmingFrameWriter(
                comp_writer, skip_start=skip, keep_frames=shot.num_frames
            )
            item["mode"] = "render"
            item["padding"] = part.num_frames - shot.num_frames
            print(
                f"[VidDub] 장면 {idx}/{shots_total} ({start}..{stop}, {shot.num_frames}f, pad={item['padding']}f) 합성 중",
                flush=True,
            )
            comp_mask = "tight" if mode == "mouth" else "box"
            v_inf.dub_video_stream(
                rt["models"],
                part,
                part_samples,
                trim_writer,
                steps=rt["steps"],
                audio_cfg=rt["audio_cfg"],
                seed=seed,
                sample_fn=rt["sample_fn"],
                fps=fps,
                mode="auto",
                overlap=17,
                composite_mask=comp_mask,
                harmonize=True,
                log=lambda m: print(f"[VidDub] {m}", flush=True),
            )
            if comp_writer.count != shot.num_frames:
                raise RuntimeError(
                    f"장면 {idx} 프레임 수 불일치: 기대 {shot.num_frames}, 실제 {comp_writer.count}"
                )
            prog_writer.finish_shot()
        prog_writer.flush("done")
        report["frames_synced"] = prog_writer.frames_synced
        report["frames_passthrough"] = prog_writer.frames_passthrough

    _write_json_atomic(work / "shots.json", report)
    print(
        f"[VidDub] 완료: {out} (합성 {report['frames_synced']}f, 통과 {report['frames_passthrough']}f)",
        flush=True,
    )
    return report


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    default_viddub = Path(os.environ.get("VIDDUB_DIR") or "/opt/VidDub")
    default_weights = Path(os.environ.get("VIDDUB_WEIGHT_ROOT") or (default_viddub / "weights"))

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", required=True, type=Path)
    p.add_argument("--audio", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--viddub-dir", type=Path, default=default_viddub)
    p.add_argument("--weight-root", type=Path, default=default_weights)
    p.add_argument("--model", type=Path, default=None, help="기본값: <weight-root>/VidDub")
    p.add_argument("--mode", choices=VALID_MODES, default="profile")
    p.add_argument("--cut-threshold", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--multi-face-skip", action="store_true", help="얼굴이 2명 이상 잡힌 프레임은 합성을 건너뜀")
    args = p.parse_args()

    model_dir = args.model or (args.weight_root / "VidDub")
    run_viddub(
        viddub_dir=args.viddub_dir,
        model_dir=model_dir,
        weight_root=args.weight_root,
        video=args.video,
        audio=args.audio,
        out=args.out,
        work=args.work,
        mode=args.mode,
        cut_threshold=args.cut_threshold,
        seed=args.seed,
        single_speaker=not args.multi_face_skip,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
