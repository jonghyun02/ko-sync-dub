"""1단계: 목소리와 배경음을 나눈다(audio-separator). 방식은 둘 중 하나다.

- roformer(기본): Mel-Band RoFormer(Kim, vocals_mel_band_roformer.ckpt), 목소리/나머지 두 갈래.
- htdemucs: Demucs v4(htdemucs.yaml), 목소리·드럼·베이스·나머지 네 갈래. 목소리를 뺀 셋을 더해 배경음으로 쓴다
  (dubsel 의 demucs_sep.py 와 같은 모델·같은 배경음 만들기, shifts 1·overlap 0.25).

앞단 환경(docker/conda/front-requirements.txt)에서 실행기(server/worker.py)가 띄운다.

    python pipeline/separate.py --input work/input/raw_44k.wav --out work/s1_preprocess/roformer
                                [--engine roformer|htdemucs] [--model 파일이름] [--model-dir models/audio-separator]

- 목소리(vocals.wav)는 참고 목소리 고르기와 MOSS-TTS 의 줄별 참고 음성에, 배경음(no_vocals.wav)은 더빙 소리와 섞는 데 쓴다.
- 모델 파일은 처음 쓸 때 --model-dir 에 받는다(약 0.9GB, 그 뒤로는 그대로 씀).
결과: <out>/vocals.wav, <out>/no_vocals.wav (44.1kHz 스테레오), <out>/result.json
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
import time  # noqa: E402

from pipeline.config import DEFAULT_SEPARATOR, SEPARATORS  # noqa: E402

# RoFormer 의 두 갈래 이름(판에 따라 Instrumental 이나 Other)을 고정 파일 이름으로
STEM_NAMES = {"Vocals": "vocals", "Instrumental": "no_vocals", "Other": "no_vocals"}
# htdemucs 네 갈래: 목소리 말고는 잠시 따로 쓰고, 더해서 no_vocals.wav 를 만든 뒤 지운다
DEMUCS_STEM_NAMES = {"Vocals": "vocals", "Drums": "stem_drums", "Bass": "stem_bass", "Other": "stem_other"}
# dubsel(pipeline/dubsel/dubsel_frontend_v2/configs/frontend.yaml)과 같은 설정
DEMUCS_PARAMS = {"segment_size": "Default", "shifts": 1, "overlap": 0.25, "segments_enabled": True}


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def _sum_stems(parts: list[Path], dst: Path) -> None:
    """htdemucs 의 목소리 아닌 갈래를 더해 배경음 하나로(16비트 wav, 넘치는 곳은 자름)."""
    import numpy as np
    import soundfile as sf

    total, sr = None, None
    for p in parts:
        a, r = sf.read(str(p), dtype="float32", always_2d=True)
        if total is None:
            total, sr = a, r
        else:
            if r != sr:
                raise RuntimeError(f"갈래마다 샘플레이트가 다릅니다: {p.name} {r} != {sr}")
            n = max(len(total), len(a))
            total = np.pad(total, ((0, n - len(total)), (0, 0))) + np.pad(a, ((0, n - len(a)), (0, 0)))
    sf.write(str(dst), np.clip(total, -1.0, 1.0), sr, subtype="PCM_16")


def separate(input_wav: Path, out_dir: Path, model: str, model_dir: Path,
             engine: str = DEFAULT_SEPARATOR) -> tuple[Path, Path]:
    import torch  # noqa: F401  (윈도에서 cuDNN 을 먼저 올림)
    from audio_separator.separator import Separator

    demucs = engine == "htdemucs"
    names = DEMUCS_STEM_NAMES if demucs else STEM_NAMES
    parts = [out_dir / f"{v}.wav" for k, v in names.items() if k != "Vocals"] if demucs else []
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    for p in [out_dir / "vocals.wav", out_dir / "no_vocals.wav", *parts]:
        p.unlink(missing_ok=True)  # 지난 결과가 남아 성공처럼 보이지 않게
    # use_soundfile: 기본 pydub 쓰기는 한 시간 넘는 소리에서 메모리가 모자란다(audio-separator 안내). 결과는 같은 16비트 wav
    sep = Separator(output_dir=str(out_dir), model_file_dir=str(model_dir), output_format="WAV", sample_rate=44100,
                    use_soundfile=True, demucs_params=DEMUCS_PARAMS)
    log(f"{SEPARATORS[engine][1]} ({model}) 불러오는 중, 모델 폴더 {model_dir}")
    sep.load_model(model_filename=model)
    log(f"분리 시작: {input_wav.name}")
    files = sep.separate(str(input_wav), custom_output_names=names)
    vocals, bgm = out_dir / "vocals.wav", out_dir / "no_vocals.wav"
    if demucs:
        missing = [p.name for p in parts if not p.is_file()]
        if missing:
            raise RuntimeError(f"htdemucs 갈래 파일이 없습니다 {missing}: {files}")
        log("목소리 아닌 갈래(드럼·베이스·나머지)를 더해 배경음 만드는 중")
        _sum_stems(parts, bgm)
        for p in parts:
            p.unlink(missing_ok=True)
    if not (vocals.is_file() and bgm.is_file()):
        raise RuntimeError(f"분리 결과 파일이 예상과 다릅니다: {files}")
    return vocals, bgm


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, required=True, help="원본 소리(44.1kHz wav)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--engine", default=DEFAULT_SEPARATOR, choices=sorted(SEPARATORS))
    ap.add_argument("--model", default=None, help="모델 파일(기본: 방식마다 pipeline/config.py 의 SEPARATORS)")
    ap.add_argument("--model-dir", type=Path, default=Path(_REPO) / "models" / "audio-separator")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cpu 면 실행기가 GPU 를 가린 채 띄움")
    args = ap.parse_args()

    model = args.model or SEPARATORS[args.engine][0]
    t0 = time.time()
    vocals, bgm = separate(args.input, args.out, model, args.model_dir, args.engine)
    res = {"engine": f"{SEPARATORS[args.engine][1]} ({model})", "separator": args.engine, "vocals": str(vocals.resolve()), "no_vocals": str(bgm.resolve()),
           "secs": round(time.time() - t0, 1)}
    tmp = args.out / "result.json.tmp"
    tmp.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(args.out / "result.json")
    log(f"분리 끝 {res['secs']}초: 목소리 {vocals}, 배경음 {bgm}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
