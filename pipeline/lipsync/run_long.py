"""LatentSync 1.5 를 긴 영상에 12GB 그래픽카드로 돌리는 실행기.

원본 scripts/inference.py 와 같은 모델·설정(stage2, 20단계, guidance 1.5, DeepCache)을 쓰되
- 영상 전체를 메모리에 올리지 않고 프레임을 흘려 보내며 16프레임씩 처리해 바로 파일에 씀
- 결과 얼굴을 GPU 에 쌓지 않음, VAE 는 한 장씩(slicing)
- 얼굴이 안 잡힌 프레임(청중·슬라이드·작은 얼굴)은 원본 프레임을 그대로 씀(원본은 여기서 멈춤)
- 얼굴이 끊겼다 다시 잡히면 얼굴 정렬 평활 상태를 초기화

--face-cache: prep_faces.py 가 미리 만든 캐시(done.json)가 이 실행과 맞으면 그 video25.mp4 와 정렬된 얼굴을
그대로 쓰고(InsightFace 를 올리지도 부르지도 않음), 안 맞거나 안 주면 그 자리에서 계산한다. 결과는 어느 쪽이든
같다. 어느 쪽인지 한 줄 출력하고 progress.json 에 "face_cache": "hit"|"miss" 를 적는다.

LatentSync 저장소 위치는 환경변수 LATENTSYNC_DIR(서버가 넘겨 줌), 없으면 이 저장소의 third_party\\LatentSync.
"""

import argparse
import json
import math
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


def patch_face_size(min_w, min_h):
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


def _replace_file(tmp, dest):
    for _ in range(40):
        try:
            os.replace(tmp, dest)
            return
        except PermissionError:
            time.sleep(0.05)
    os.replace(tmp, dest)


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


FACE_CACHE_FORMAT = 1  # prep_faces.py 의 FORMAT_VERSION


def check_face_cache(cache_dir, args, res):
    """prep_faces.py 캐시가 이 실행에 맞으면 (done, None), 아니면 (None, 이유)."""
    done_path = os.path.join(cache_dir, "done.json")
    if not os.path.isfile(done_path):
        return None, "done.json 없음(준비 중이거나 실패)"
    try:
        with open(done_path, encoding="utf-8") as f:
            done = json.load(f)
    except Exception as e:  # noqa: BLE001
        return None, f"done.json 읽기 실패 {e}"
    st = os.stat(args.video)
    want = {"format": FACE_CACHE_FORMAT, "video_size": st.st_size, "video_mtime_ns": st.st_mtime_ns,
            "start": args.start, "duration": args.duration, "min_face_w": args.min_face_w,
            "min_face_h": args.min_face_h, "resolution": int(res)}
    for k, v in want.items():
        if done.get(k) != v:
            return None, f"{k} 다름(캐시 {done.get(k)!r}, 지금 {v!r})"
    if os.path.normcase(str(done.get("video"))) != os.path.normcase(os.path.abspath(args.video)):
        return None, f"원본 경로 다름(캐시 {done.get('video')!r})"
    if args.skip_frames:
        return None, "--skip-frames 사용(평활 상태가 캐시와 달라짐)"
    for name in ("video25.mp4", "faces.bin", "index.npz"):
        if not os.path.isfile(os.path.join(cache_dir, name)):
            return None, f"{name} 없음"
    for name, key in (("faces.bin", "faces_bin_bytes"), ("video25.mp4", "video25_bytes")):
        if os.path.getsize(os.path.join(cache_dir, name)) != done.get(key):
            return None, f"{name} 크기 다름"
    if done.get("index_npz_bytes") is not None:
        if os.path.getsize(os.path.join(cache_dir, "index.npz")) != done.get("index_npz_bytes"):
            return None, "index.npz 크기 다름"
    n_cached = done.get("n_cached")
    if not isinstance(n_cached, int) or n_cached <= 0 or n_cached != done.get("n_frames"):
        return None, f"캐시 프레임 수 불일치(n_cached={n_cached!r}, n_frames={done.get('n_frames')!r})"
    import numpy as np

    try:
        with np.load(os.path.join(cache_dir, "index.npz")) as idx:
            for k in ("has_face", "offset", "length", "affine", "box"):
                if k not in idx or len(idx[k]) != n_cached:
                    return None, f"index.npz 항목({k}) 누락 또는 길이 불일치"
    except Exception as e:  # noqa: BLE001
        return None, f"index.npz 읽기 실패 {e}"
    return done, None


def open_face_cache(cache_dir):
    """ImageProcessor.affine_transform(frame) 대신 쓰는 함수. 같은 (얼굴, box, affine) 을 돌려준다."""
    import cv2
    import numpy as np
    import torch

    with np.load(os.path.join(cache_dir, "index.npz")) as idx:
        has_face = np.array(idx["has_face"], copy=True)
        offset = np.array(idx["offset"], copy=True)
        length = np.array(idx["length"], copy=True)
        affine = np.array(idx["affine"], copy=True)
        boxes = np.array(idx["box"], copy=True)
    fb = open(os.path.join(cache_dir, "faces.bin"), "rb")

    def get(gi):
        if gi >= len(has_face):
            raise SystemExit(f"얼굴 캐시에 프레임 {gi} 가 없음(캐시 {len(has_face)} 프레임)")
        if not has_face[gi]:
            raise RuntimeError("Face not detected")
        fb.seek(int(offset[gi]))
        face = cv2.imdecode(np.frombuffer(fb.read(int(length[gi])), np.uint8), cv2.IMREAD_UNCHANGED)
        if face is None:
            raise RuntimeError(f"얼굴 캐시 PNG 디코딩 실패: 프레임 {gi}")
        face = torch.from_numpy(face).permute(2, 0, 1)  # affine_transform 과 같은 h w c -> c h w
        aff = torch.from_numpy(affine[gi]).to(device="cuda", dtype=torch.float16).unsqueeze(0)
        return face, [int(v) for v in boxes[gi]], aff

    return get, fb.close


def main():
    _configure_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--start", type=float, default=0.0, help="시험용: 시작 초")
    ap.add_argument("--duration", type=float, default=0.0, help="시험용: 길이 초(0=끝까지)")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=1247)
    ap.add_argument("--no-deepcache", action="store_true")
    ap.add_argument("--config", default="configs/unet/stage2.yaml")
    ap.add_argument("--ckpt", default="checkpoints_v15/latentsync_unet.pt")
    ap.add_argument("--min-face-w", type=int, default=50, help="원본 기준 50")
    ap.add_argument("--min-face-h", type=int, default=80, help="원본 기준 80")
    ap.add_argument("--skip-frames", type=int, default=0, help="이어 하기: 앞 N 프레임은 이미 처리됨")
    ap.add_argument("--prepend", default="", help="이어 하기: 앞부분 결과 영상(이 뒤에 이어 붙임)")
    ap.add_argument("--synced-name", default="video_synced.mp4")
    ap.add_argument("--frame-log", default="", help="분석용: 입을 합성한 프레임 번호를 json 으로 남김(비우면 안 남김)")
    ap.add_argument("--face-cache", default="", help="prep_faces.py 캐시 폴더(맞으면 얼굴 검출을 건너뜀)")
    args = ap.parse_args()
    if args.skip_frames < 0:
        ap.error("--skip-frames 는 0 이상이어야 합니다")
    if args.prepend and args.skip_frames <= 0:
        ap.error("--prepend 사용 시 --skip-frames 는 1 이상이어야 합니다")
    args.video = _resolve_user_path(args.video)
    args.audio = _resolve_user_path(args.audio)
    args.out = _resolve_user_path(args.out)
    args.work = _resolve_user_path(args.work)
    if args.face_cache:
        args.face_cache = _resolve_user_path(args.face_cache)
    if args.prepend:
        args.prepend = _resolve_user_path(args.prepend)
    if args.frame_log:
        args.frame_log = _resolve_user_path(args.frame_log)

    _enter_repo()
    import cv2
    import numpy as np
    import torch
    import torchvision
    from accelerate.utils import set_seed
    from diffusers import AutoencoderKL, DDIMScheduler
    from omegaconf import OmegaConf
    from torchvision import transforms

    from latentsync.models.unet import UNet3DConditionModel
    from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
    from latentsync.utils.image_processor import ImageProcessor, load_fixed_mask
    from latentsync.whisper.audio2feature import Audio2Feature

    if (args.min_face_w, args.min_face_h) != (50, 80):
        patch_face_size(args.min_face_w, args.min_face_h)

    config = OmegaConf.load(args.config)
    face_cache, why = (None, "--face-cache 없음")
    if args.face_cache:
        face_cache, why = check_face_cache(args.face_cache, args, config.data.resolution)
    if face_cache is not None:
        print(f"face cache: hit ({os.path.abspath(args.face_cache)}, 얼굴 {face_cache.get('n_faces')}"
              f"/{face_cache.get('n_cached')} 프레임)", flush=True)
    else:
        print(f"face cache: miss ({why}) -> 얼굴을 그 자리에서 계산", flush=True)

    os.makedirs(args.work, exist_ok=True)
    progress_path = os.path.join(args.work, "progress.json")
    t_start = time.time()
    stats = {"frames_total": 0, "frames_done": 0, "frames_synced": 0, "frames_passthrough": 0,
             "runs": 0, "chunks": 0}

    try:
        # 1. 25fps 영상·16kHz 소리 준비(원본 파이프라인도 25fps 로 바꿔 씀)
        trim = []
        if args.start > 0:
            trim += ["-ss", f"{args.start}"]
        if args.duration > 0:
            trim += ["-t", f"{args.duration}"]
        video25 = os.path.join(args.work, "video25.mp4")
        audio16 = os.path.join(args.work, "audio16k.wav")
        if face_cache is not None:
            cached_v25 = os.path.join(args.face_cache, "video25.mp4")
            try:
                n_video, W, H = probe_frames(cached_v25)
                if (n_video, W, H) == (face_cache.get("n_frames"), face_cache.get("W"), face_cache.get("H")):
                    video25 = cached_v25  # 캐시와 같은 명령으로 만든 파일
                else:
                    print(f"face cache: video25.mp4 불일치({(n_video, W, H)}) -> 그 자리에서 재계산", flush=True)
                    face_cache = None
            except Exception as e:  # noqa: BLE001
                print(f"face cache: video25.mp4 검사 실패({e}) -> 그 자리에서 재계산", flush=True)
                face_cache = None
        if face_cache is None:
            run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-nostdin", *trim, "-i", args.video,
                 "-an", "-r", "25", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                 "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", video25])
            n_video, W, H = probe_frames(video25)
        if args.skip_frames >= n_video:
            raise RuntimeError(f"--skip-frames({args.skip_frames}) 가 영상 프레임 수({n_video}) 이상입니다")
        if args.prepend:
            p_frames, p_W, p_H = probe_frames(args.prepend)
            if (p_frames, p_W, p_H) != (args.skip_frames, W, H):
                raise RuntimeError(
                    f"--prepend({p_frames}f, {p_W}x{p_H}) 가 --skip-frames({args.skip_frames}f, {W}x{H}) 와 다릅니다"
                )
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-nostdin", *trim, "-i", args.audio,
             "-vn", "-ac", "1", "-ar", "16000", audio16])

        # 2. 모델(scripts/inference.py 와 같음)
        dtype = torch.float16
        scheduler = DDIMScheduler.from_pretrained("configs")
        audio_encoder = Audio2Feature(
            model_path="checkpoints/whisper/tiny.pt", device="cuda",
            num_frames=config.data.num_frames, audio_feat_length=config.data.audio_feat_length,
        )
        # setup 이 고정 커밋으로 받아 둔 VAE 가 있으면 그것을(HF 에 묻지 않음), 없으면 HF 의 stabilityai/sd-vae-ft-mse
        vae_local = os.path.join(REPO, "checkpoints", "sd-vae-ft-mse")
        vae_src = vae_local if os.path.isfile(os.path.join(vae_local, "config.json")) else "stabilityai/sd-vae-ft-mse"
        vae_rev = (os.environ.get("DUBAPP_VAE_REVISION") or "").strip()
        vae_kwargs = {"torch_dtype": dtype}
        if vae_rev and vae_src != vae_local:
            vae_kwargs["revision"] = vae_rev
        print(f"VAE: {vae_src}" + (f" (rev={vae_rev})" if "revision" in vae_kwargs else ""), flush=True)
        try:
            vae = AutoencoderKL.from_pretrained(vae_src, local_files_only=True, **vae_kwargs)
        except Exception:  # noqa: BLE001
            vae = AutoencoderKL.from_pretrained(vae_src, **vae_kwargs)
        vae.config.scaling_factor = 0.18215
        vae.config.shift_factor = 0
        unet, _ = UNet3DConditionModel.from_pretrained(OmegaConf.to_container(config.model), args.ckpt, device="cpu")
        unet = unet.to(dtype=dtype)
        pipe = LipsyncPipeline(vae=vae, audio_encoder=audio_encoder, unet=unet, scheduler=scheduler).to("cuda")
        pipe.enable_vae_slicing()
        pipe.unet.eval()
        helper = None
        if not args.no_deepcache:
            from DeepCache import DeepCacheSDHelper
            helper = DeepCacheSDHelper(pipe=pipe)
            helper.set_params(cache_interval=3, cache_branch_id=0)
            helper.enable()

        set_seed(args.seed)
        device = torch.device("cuda")
        res = config.data.resolution
        num_frames = config.data.num_frames
        mask_image = load_fixed_mask(res, config.data.mask_image_path)
        if face_cache is not None:
            import latentsync.utils.image_processor as ipm
            ipm.FaceDetector = lambda device: None  # 캐시 적중: InsightFace 를 올리지 않음(되돌림 정렬기만 씀)
        ip = ImageProcessor(res, device="cuda", mask_image=mask_image)
        restorer = ip.restorer
        affine_transform, close_face_cache = (None, None)
        writer = None
        cap = None
        completed = False
        writer_rc = 0
        synced_video = os.path.join(args.work, args.synced_name)
        synced_idx = []  # --frame-log 용
        n_total = 0

        t_loop = None

        def write_progress(final=False, error=None):
            el = time.time() - t_start
            d = stats["frames_done"]
            proc_d = max(0, d - args.skip_frames)
            eta = None
            if not final and t_loop is not None and proc_d > 0 and n_total > d:
                eta = (time.time() - t_loop) / proc_d * (n_total - d)
            elif final:
                eta = 0.0
            info = dict(stats, elapsed_s=round(el, 1), eta_s=round(eta, 1) if eta is not None else None, done=final,
                        error=error,
                        max_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.0,
                        face_cache="hit" if face_cache is not None else "miss")
            try:
                _write_json_atomic(progress_path, info)
            except OSError:
                pass

        try:
            if face_cache is not None:
                affine_transform, close_face_cache = open_face_cache(args.face_cache)

            # 3. 소리 특징
            print("whisper 특징 뽑는 중...", flush=True)
            feat = audio_encoder.audio2feat(audio16)
            chunks = audio_encoder.feature2chunks(feature_array=feat, fps=25)
            n_total = min(n_video, len(chunks))
            if n_total <= 0:
                raise RuntimeError(f"처리할 프레임이 없습니다(영상 {n_video}, 소리 조각 {len(chunks)})")
            if args.skip_frames >= n_total:
                raise RuntimeError(f"--skip-frames({args.skip_frames}) 가 처리 가능 프레임 수({n_total}) 이상입니다")
            stats["frames_total"] = n_total
            print(f"영상 프레임 {n_video}, 소리 조각 {len(chunks)}, 처리 {n_total}", flush=True)

            scheduler.set_timesteps(args.steps, device=device)
            timesteps = scheduler.timesteps
            do_cfg = args.guidance > 1.0
            extra = pipe.prepare_extra_step_kwargs(None, 0.0)
            # 원본과 같이 노이즈 한 장을 모든 프레임에 되풀이
            base_noise = torch.randn((1, vae.config.latent_channels, 1, res // 8, res // 8), device=device, dtype=dtype)

            # 4. 출력 파이프
            if args.prepend and os.path.abspath(args.prepend) == os.path.abspath(synced_video):
                raise SystemExit("--prepend 와 --synced-name 이 같은 파일")
            writer = subprocess.Popen(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{W}x{H}", "-r", "25", "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "medium",
                 "-pix_fmt", "yuv420p", synced_video],
                stdin=subprocess.PIPE,
            )

            buf = []  # (global_idx, frame_rgb, face_uint8_chw, box, affine)

            @torch.no_grad()
            def flush():
                if not buf:
                    return
                idxs = [b[0] for b in buf]
                faces = torch.stack([b[2] for b in buf])
                n = len(buf)
                audio = torch.stack([chunks[min(i, len(chunks) - 1)] for i in idxs]).to(device, dtype=dtype)
                if do_cfg:
                    audio = torch.cat([torch.zeros_like(audio), audio])
                ref_pv, masked_pv, masks = ip.prepare_masks_and_masked_images(faces, affine_transform=False)
                mask_lat, masked_lat = pipe.prepare_mask_latents(masks, masked_pv, res, res, dtype, device, None, do_cfg)
                ref_lat = pipe.prepare_image_latents(ref_pv, device, dtype, None, do_cfg)
                latents = base_noise.repeat(1, 1, n, 1, 1) * scheduler.init_noise_sigma
                for t in timesteps:
                    x = torch.cat([latents] * 2) if do_cfg else latents
                    x = scheduler.scale_model_input(x, t)
                    x = torch.cat([x, mask_lat, masked_lat, ref_lat], dim=1)
                    noise = pipe.unet(x, t, encoder_hidden_states=audio).sample
                    if do_cfg:
                        u, a = noise.chunk(2)
                        noise = u + args.guidance * (a - u)
                    latents = scheduler.step(noise, t, latents, **extra).prev_sample
                decoded = pipe.decode_latents(latents)
                decoded = pipe.paste_surrounding_pixels_back(decoded, ref_pv, 1 - masks, device, dtype)
                for k, (gi, frame, _face, box, aff) in enumerate(buf):
                    x1, y1, x2, y2 = box
                    face = torchvision.transforms.functional.resize(
                        decoded[k], size=(int(y2 - y1), int(x2 - x1)),
                        interpolation=transforms.InterpolationMode.BICUBIC, antialias=True)
                    out = restorer.restore_img(frame, face, aff)
                    writer.stdin.write(np.ascontiguousarray(out).tobytes())
                synced_idx.extend(idxs)
                stats["frames_synced"] += n
                stats["frames_done"] += n
                stats["chunks"] += 1
                buf.clear()
                write_progress()

            cap = cv2.VideoCapture(video25)
            if not cap.isOpened():
                raise RuntimeError(f"25fps 영상을 열 수 없습니다: {video25}")
            t_loop = time.time()
            in_run = False
            for gi in range(n_total):
                ok, bgr = cap.read()
                if not ok:
                    print(f"프레임 {gi} 에서 읽기 끝", flush=True)
                    break
                if gi < args.skip_frames:
                    stats["frames_done"] += 1
                    continue
                frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                try:
                    face, box, aff = affine_transform(gi) if affine_transform else ip.affine_transform(frame)
                except RuntimeError as e:
                    if str(e) != "Face not detected":
                        raise
                    face = None
                if face is None:
                    flush()
                    in_run = False
                    restorer.p_bias = None  # 얼굴이 다시 잡히면 평활을 새로 시작
                    writer.stdin.write(np.ascontiguousarray(frame).tobytes())
                    stats["frames_passthrough"] += 1
                    stats["frames_done"] += 1
                    if stats["frames_done"] % 25 == 0:
                        write_progress()
                    continue
                if not in_run:
                    in_run = True
                    stats["runs"] += 1
                buf.append((gi, frame, face, box, aff))
                if len(buf) == num_frames:
                    flush()
                if gi % 200 == 0:
                    print(f"{gi}/{n_total} {json.dumps(stats, ensure_ascii=False)}", flush=True)
            flush()
            completed = True
        finally:
            if cap is not None:
                cap.release()
            if close_face_cache is not None:
                close_face_cache()
            if writer is not None:
                try:
                    if writer.stdin:
                        writer.stdin.close()
                except OSError:
                    pass
                if completed:
                    # 정상 완료 시에는 libx264 버퍼 플러시·moov 기록이 끝날 때까지 넉넉히 기다린다
                    try:
                        writer_rc = writer.wait(timeout=300)
                    except subprocess.TimeoutExpired:
                        writer.kill()
                        writer_rc = writer.wait(timeout=15)
                else:
                    if writer.poll() is None:
                        writer.terminate()
                    try:
                        writer_rc = writer.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        writer.kill()
                        try:
                            writer_rc = writer.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            writer_rc = -1
        if writer_rc != 0:
            raise RuntimeError(f"FFmpeg 립싱크 영상 인코딩 실패(exit {writer_rc})")

        # 5. 이어 하기면 앞부분과 붙임(같은 인코딩 설정이라 다시 인코딩 없이)
        final_video = synced_video
        if args.prepend:
            lst = os.path.join(args.work, "concat.txt")
            with open(lst, "w", encoding="utf-8") as f:
                for p in (args.prepend, synced_video):
                    escaped = os.path.abspath(p).replace("\\", "/").replace("'", "'\\''")
                    f.write(f"file '{escaped}'\n")
            final_video = os.path.join(args.work, "video_synced_all.mp4")
            run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-nostdin", "-f", "concat", "-safe", "0",
                 "-i", lst, "-c", "copy", final_video])

        # 6. 소리 붙이기(원래 더빙 소리 그대로, 처리한 길이만큼, 원자적 출력 교체)
        if args.prepend:
            seconds = stats["frames_done"] / 25.0
            audio_start = args.start
        else:
            seconds = max(0, stats["frames_done"] - args.skip_frames) / 25.0
            audio_start = args.start + (args.skip_frames / 25.0 if args.skip_frames > 0 else 0.0)
        out_dir = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(out_dir, exist_ok=True)
        tmp_out = f"{args.out}.{os.getpid()}.tmp.mp4"
        try:
            run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-nostdin", "-i", final_video,
                 *(["-ss", f"{audio_start:.3f}"] if audio_start > 0 else []), "-i", args.audio,
                 "-map", "0:v", "-map", "1:a", "-t", f"{seconds:.3f}", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                 "-metadata", "comment=AI-generated voice (dubfit) + AI lip sync (LatentSync 1.5)",
                 "-movflags", "+faststart", tmp_out])
            _replace_file(tmp_out, args.out)
        except BaseException:
            try:
                os.unlink(tmp_out)
            except OSError:
                pass
            raise
        if args.frame_log:
            _write_json_atomic(args.frame_log, {"n_total": n_total, "skip_frames": args.skip_frames, "synced": synced_idx})
        write_progress(final=True)
        print("끝", json.dumps(stats, ensure_ascii=False), flush=True)
    except BaseException as e:
        try:
            _write_json_atomic(progress_path, dict(
                stats,
                elapsed_s=round(time.time() - t_start, 1),
                eta_s=None,
                done=False,
                error=f"{type(e).__name__}: {e}",
                face_cache="hit" if face_cache is not None else "miss",
            ))
        except OSError:
            pass
        raise


if __name__ == "__main__":
    main()
