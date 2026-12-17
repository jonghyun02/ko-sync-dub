"""화자 분리: NVIDIA Nemotron 3 Diarization(Sortformer, 최대 8명)으로 '누가 언제 말했나'를 구합니다.

diar 환경(docker/conda/diar-requirements.txt, Python 3.12 + NeMo Speech 고정 커밋)에서 실행기(server/worker.py)가 띄웁니다.
PyPI 의 NeMo 3.0.0 은 이 체크포인트의 RoPE attention·10ms 출력을 지원하지 않아 NeMo Speech 저장소 커밋을 고정해 씁니다
(NVIDIA labs-Voice-Agent 문서 'NeMo Version for Nemotron-3-Diarization').


<실행 방법 정리>
    python pipeline/diarize.py --audio work/s1_preprocess/roformer/vocals.wav --out work/s2_asr/diar.json [--device cuda]


<이렇게 하는 이유 정리>
- 입력은 파일 전체를 한 번에 넣습니다. 채널(화자 번호)은 '처음 말한 순서'라서 파일을 잘라 따로 돌리면 번호가 뒤바뀔 수 있습니다.
  긴 파일은 모델이 안에서 조각(27.2초 + 오른쪽 문맥 3.2초)으로 나눠 돌고 화자 캐시로 번호를 이어 갑니다(공식 오프라인 설정).
- 앞뒤 무음을 자르지 않습니다. 받아쓰기(WhisperX) 시각과 같은 0초 기준을 지켜야 낱말에 화자를 붙일 수 있습니다.
- 여기서는 화자 수를 줄이지 않습니다. 8채널 원래 결과를 그대로 적고, 몇 명을 남길지는 낱말 시각과 맞춰 본 뒤
  pipeline/speakers.py 가 정합니다(잡음·웃음이 만든 가짜 화자, 한 사람이 두 채널로 갈린 경우를 시간만으로는 못 가리기 때문).


<결과 파일 정리>
<out> = diar.json {"engine", "model", "audio", "duration_sec", "frame_sec",
                   "segments": [{"start", "end", "speaker": "spk0".."spk7"}]}
<out 과 같은 폴더>/diar_probs.npy  프레임마다 8채널 말하는 확률(float16, [프레임, 8]) — 분석·조정용
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = str(Path(__file__).resolve().parents[1])
if sys.path and Path(sys.path[0] or ".").resolve() == Path(__file__).resolve().parent:
    sys.path[0] = _REPO
elif _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from typing import Any  # noqa: E402

from pipeline.config import DIAR_MODEL, DIAR_OFFLINE  # noqa: E402
from pipeline.utils import configure_windows_console  # noqa: E402

SR = 16000


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def load_16k_mono(path: Path):
    """wav → 16kHz 모노 float32. 길이·시작점은 그대로(자르지 않음)."""
    import numpy as np
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio.functional as AF

        x = AF.resample(torch.from_numpy(x), sr, SR).numpy()
    return np.ascontiguousarray(x, dtype=np.float32), len(x) / float(SR)


_SEG_RE = re.compile(r"^\s*([0-9.]+)[\s,]+([0-9.]+)[\s,]+\D*(\d+)\s*$")


def parse_segment(item: Any) -> tuple[float, float, int] | None:
    """NeMo 출력 한 줄('시작 끝 speaker_N' 문자열, 또는 같은 순서의 목록) → (시작, 끝, 채널)."""
    if isinstance(item, (list, tuple)) and len(item) >= 3:
        try:
            spk = int(re.sub(r"\D", "", str(item[2])) or "x")
            return float(item[0]), float(item[1]), spk
        except ValueError:
            return None
    m = _SEG_RE.match(str(item))
    if not m:
        return None
    return float(m.group(1)), float(m.group(2)), int(m.group(3))


def resolve_checkpoint(model_id: str) -> Path:
    """.nemo 경로면 그대로(없으면 실패), HF 이름이면 고정 판(DIAR_REVISION)의 .nemo 를 HF 캐시에 받아 그 경로를.
    from_pretrained 는 판을 고정하지 못해 쓰지 않습니다."""
    p = Path(model_id)
    if p.suffix == ".nemo" or p.is_absolute() or model_id.startswith("."):
        if not p.is_file():
            raise FileNotFoundError(f"화자 분리 모델 파일이 없습니다: {p}")
        return p
    from huggingface_hub import hf_hub_download

    from pipeline.config import DIAR_NEMO_FILE, DIAR_REVISION

    try:
        return Path(hf_hub_download(model_id, DIAR_NEMO_FILE, revision=DIAR_REVISION, local_files_only=True))
    except Exception:  # noqa: BLE001
        log(f"{model_id}@{DIAR_REVISION[:12]} 받는 중")
        return Path(hf_hub_download(model_id, DIAR_NEMO_FILE, revision=DIAR_REVISION))


def load_model(model_id: str, device: str):
    from nemo.collections.asr.models import SortformerEncLabelModel

    ckpt = resolve_checkpoint(model_id)
    model = SortformerEncLabelModel.restore_from(restore_path=str(ckpt), map_location=device, strict=False)
    model.eval()
    m = model.sortformer_modules
    for k, v in DIAR_OFFLINE.items():  # 모델 카드·diarization_evaluation.md 의 오프라인(30.4초 버퍼) 설정
        setattr(m, k, v)
    model._check_streaming_parameters()
    return model


def diarize(audio_path: Path, model_id: str, device: str) -> dict[str, Any]:
    import numpy as np
    import torch

    audio, dur = load_16k_mono(audio_path)
    try:
        import nemo

        nemo_ver = getattr(nemo, "__version__", "?")
    except Exception:  # noqa: BLE001
        nemo_ver = "?"
    log(f"화자 분리 모델 {model_id} 불러오는 중({device}, NeMo {nemo_ver})")
    model = load_model(model_id, device)
    log(f"화자 분리 시작: {audio_path.name} ({dur:.1f}초)")
    with torch.inference_mode():
        out = model.diarize(audio=[audio], sample_rate=SR, batch_size=1, include_tensor_outputs=True)
    segs_raw, probs = (out if isinstance(out, tuple) and len(out) == 2 else (out, None))
    segs: list[dict[str, Any]] = []
    for item in (segs_raw[0] if segs_raw else []):
        p = parse_segment(item)
        if p is None:
            log(f"  알 수 없는 출력 줄 건너뜀: {item!r}")
            continue
        a, b, spk = p
        a, b = max(0.0, min(a, dur)), max(0.0, min(b, dur))
        if b > a:
            segs.append({"start": round(a, 3), "end": round(b, 3), "speaker": f"spk{spk}"})
    segs.sort(key=lambda s: (s["start"], s["end"]))
    prob_arr = None
    frame_sec = None
    if probs is not None:
        t = probs[0] if isinstance(probs, (list, tuple)) else probs
        if hasattr(t, "detach"):
            t = t.detach().float().cpu().numpy()
        prob_arr = np.asarray(t, dtype=np.float32).reshape(-1, np.asarray(t).shape[-1])
        # NeMo 가 구간 시각을 낼 때 쓰는 프레임 간격(0.01 x output_subsampling_factor)
        sub = getattr(model, "output_subsampling_factor", None) or getattr(
            getattr(model, "sortformer_modules", None), "subsampling_factor", None)
        frame_sec = round(0.01 * float(sub), 5) if sub else round(dur / max(1, prob_arr.shape[0]), 5)
    return {"segments": segs, "duration_sec": round(dur, 3), "probs": prob_arr, "frame_sec": frame_sec}


def _write_json_atomic(path: Path, data: Any) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def main() -> int:
    configure_windows_console()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--audio", type=Path, required=True, help="화자를 나눌 소리(기본: RoFormer 로 분리한 목소리)")
    ap.add_argument("--out", type=Path, required=True, help="결과 diar.json")
    ap.add_argument("--model", default=os.environ.get("DUBAPP_DIAR_MODEL") or DIAR_MODEL,
                    help="HF 이름 또는 .nemo 파일 경로")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()

    import numpy as np

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.unlink(missing_ok=True)  # 지난 결과가 남아 성공처럼 보이지 않게
    t0 = time.time()
    res = diarize(args.audio, args.model, args.device)
    probs_path = args.out.with_name("diar_probs.npy")
    if res["probs"] is not None:
        np.save(probs_path, res["probs"].astype(np.float16))
    data = {"engine": "NVIDIA Nemotron 3 Diarization (Sortformer, offline 30.4s buffer)", "model": args.model,
            "audio": str(args.audio.resolve()), "duration_sec": res["duration_sec"], "frame_sec": res["frame_sec"],
            "probs": str(probs_path.resolve()) if res["probs"] is not None else None,
            "secs": round(time.time() - t0, 1), "segments": res["segments"]}
    _write_json_atomic(args.out, data)
    by: dict[str, float] = {}
    for s in res["segments"]:
        by[s["speaker"]] = by.get(s["speaker"], 0.0) + s["end"] - s["start"]
    log(f"화자 분리 끝 {data['secs']}초: 구간 {len(res['segments'])}개, 채널별 말한 시간 "
        + ", ".join(f"{k} {v:.1f}s" for k, v in sorted(by.items())))
    return 0 if res["segments"] else 4


if __name__ == "__main__":
    sys.exit(main())
