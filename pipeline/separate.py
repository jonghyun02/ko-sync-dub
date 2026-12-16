"""1단계: Mel-Band RoFormer(Kim, vocals_mel_band_roformer.ckpt) 로 목소리와 배경음을 나눕니다(audio-separator).

앞단 환경(docker/conda/front-requirements.txt)에서 실행기(server/worker.py)가 띄웁니다.


<실행 방법 정리>
    python pipeline/separate.py --input work/input/raw_44k.wav --out work/s1_preprocess/roformer
                                [--model vocals_mel_band_roformer.ckpt] [--model-dir models/audio-separator]


<결과를 쓰는 곳 정리>
- 목소리(vocals.wav)는 참고 목소리 고르기와 MOSS-TTS 의 줄별 참고 음성에, 배경음(no_vocals.wav)은 더빙 소리와 섞는 데 씁니다.
- 모델 파일은 처음 쓸 때 --model-dir 에 받습니다(약 0.9GB, 그 뒤로는 그대로 씀).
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
import os  # noqa: E402
import time  # noqa: E402

from pipeline.config import SEPARATOR_MODEL  # noqa: E402
from pipeline.utils import configure_windows_console  # noqa: E402

# 이 모델의 두 갈래 이름(판에 따라 Instrumental 이나 Other)을 고정 파일 이름으로
STEM_NAMES = {"Vocals": "vocals", "Instrumental": "no_vocals", "Other": "no_vocals"}


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def separate(input_wav: Path, out_dir: Path, model: str, model_dir: Path, *, device: str = "cuda",
             vocals_only: bool = False) -> tuple[Path, Path | None]:
    """vocals_only 면 목소리 한 갈래만 남깁니다(dubsel 용 htdemucs: 4갈래 중 Vocals 만, 배경음 없음)."""
    if not input_wav.is_file():
        raise FileNotFoundError(f"입력 오디오 파일이 없습니다: {input_wav}")
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from audio_separator.separator import Separator

    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in ("vocals.wav", "no_vocals.wav", "result.json"):
        (out_dir / name).unlink(missing_ok=True)  # 지난 결과가 남아 성공처럼 보이지 않게
    # use_soundfile: 기본 pydub 쓰기는 한 시간 넘는 소리에서 메모리가 모자랍니다(audio-separator 안내). 결과는 같은 16비트 wav
    sep = Separator(output_dir=str(out_dir), model_file_dir=str(model_dir), output_format="WAV", sample_rate=44100,
                    use_soundfile=True, output_single_stem="Vocals" if vocals_only else None)
    log(f"분리 모델 {model} 불러오는 중, 모델 폴더 {model_dir}")
    sep.load_model(model_filename=model)
    log(f"분리 시작: {input_wav.name}")
    files = sep.separate(str(input_wav), custom_output_names={"Vocals": "vocals"} if vocals_only else STEM_NAMES)
    vocals, bgm = out_dir / "vocals.wav", out_dir / "no_vocals.wav"
    if not vocals.is_file() or (not vocals_only and not bgm.is_file()):
        raise RuntimeError(f"분리 결과 파일이 예상과 다릅니다: {files}")
    return vocals, (None if vocals_only else bgm)


def main() -> int:
    configure_windows_console()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, required=True, help="원본 소리(44.1kHz wav)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=SEPARATOR_MODEL)
    ap.add_argument("--model-dir", type=Path, default=Path(_REPO) / "models" / "audio-separator")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cpu 면 실행기가 GPU 를 가린 채 띄움")
    ap.add_argument("--vocals-only", action="store_true", help="목소리 한 갈래만(dubsel 용 htdemucs)")
    args = ap.parse_args()

    t0 = time.time()
    vocals, bgm = separate(args.input, args.out, args.model, args.model_dir, device=args.device,
                           vocals_only=args.vocals_only)
    engine = f"Mel-Band RoFormer ({args.model})" if args.model == SEPARATOR_MODEL else args.model
    res = {"engine": engine, "vocals": str(vocals.resolve()), "no_vocals": str(bgm.resolve()) if bgm else None,
           "secs": round(time.time() - t0, 1)}
    tmp = args.out / f"result.json.{os.getpid()}.tmp"
    dest = args.out / "result.json"
    try:
        tmp.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        for _ in range(40):
            try:
                os.replace(tmp, dest)
                break
            except PermissionError:
                time.sleep(0.05)
        else:
            os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    log(f"분리 끝 {res['secs']}초: 목소리 {vocals}, 배경음 {bgm}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
