"""TTS 단계: MOSS-TTS 4B(MOSS-TTS-Local-Transformer-v1.5)로 원본 화자 목소리를 복제해 한국어 대사를 합성한다.

MOSS 전용 가상환경(torch 2.9.1 cu128, transformers 5.0.0)의 파이썬으로 따로 실행한다. 서버 쪽 실행기(worker)가
띄우고, 진행은 <out>/progress.json 으로 알린다.

    <MOSS 파이썬> -X utf8 pipeline/tts.py --work <작업>/work --vocals 목소리.wav --ref 참고.wav \
        [--model 모델 폴더|HF id] [--codec 코덱 폴더|HF id] [--only 3,7 --out 미리듣기 폴더]

12GB 카드에 언어 모델(bf16 약 7.8GiB)과 소리 코덱(bf16)을 같이 올리지 않도록 세 번에 나눈다.
  1) 코덱만 GPU: 문장마다 참고 음성을 코드로 바꿔 둔다(ref_<줄>_<구간 지문>.pt)
  2) 언어 모델만 GPU: 한국어 대사를 코드로 생성(gen_<줄>_<지문>.pt, 지문 = 대사·길이·씨앗·참고 음성)
  3) 코덱만 GPU: 코드를 소리로 되돌린다
참고 음성: 그 문장 원래 목소리가 1.5초 이상이고 SNR 12dB 이상이면 그 구간, 아니면 전체 참고 음성(ref).
길이: 번역이 음절 수를 맞춘 자리(allowed_duration_sec)를 MOSS 길이 지정(토큰 = 초 x 12.5)으로 준다.
      다만 초당 8음절보다 빠르게는 만들지 않는다(그보다 짧은 칸은 섞기 단계의 배속으로 넘김).
--only 를 주면 그 줄만 합성해 --out 에 line_XXXX.wav 로 쓴다(대본 확인 중 줄별 미리듣기). 대본 파일은 건드리지 않는다.

캐시(work/s4_moss)는 원본 목소리·참고 음성·모델·코덱 지문(source.json)이 바뀌면 통째로 비운다. 미리듣기는 언제든
강제로 꺼질 수 있으므로 캐시·소리·기록은 모두 임시 파일에 쓴 뒤 바꿔 넣고, 줄마다 결과 기록(result.json)을 바로 고친다
(기록의 gen 이 그 소리를 만든 생성 파일, text 가 그때의 대사).
"""

from __future__ import annotations

import sys
from pathlib import Path

# 스크립트로 실행하면 pipeline/ 가 sys.path 맨 앞에 들어가 그 안 파일 이름이 다른 패키지를 가릴 수 있어서,
# 어떤 것도 부르기 전에 그 자리를 저장소 루트로 바꾼다(pipeline 패키지로만 부름).
_REPO = str(Path(__file__).resolve().parents[1])
if sys.path and Path(sys.path[0] or ".").resolve() == Path(__file__).resolve().parent:
    sys.path[0] = _REPO
elif _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import argparse  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from pipeline.config import MIN_SEG_REF_SEC, MIN_SEG_SNR_DB  # noqa: E402
from pipeline.utils import estimate_snr_db, moss_source_key  # noqa: E402

ENGINE = "MOSS-TTS-Local-Transformer-v1.5"
DEV = "cuda"           # 시험은 가짜 모델로 "cpu"
FRAME_HZ = 12.5
MAX_SYL_PER_SEC = 8.0


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _tmp(path: Path) -> Path:
    return path.with_name(f"{path.name}.{os.getpid()}.tmp")


def _replace(tmp: Path, path: Path) -> None:
    """Windows 에서는 서버가 파일을 읽는 순간 os.replace 가 PermissionError 를 내므로 잠깐씩 다시 시도한다."""
    for _ in range(40):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    os.replace(tmp, path)


def write_json_atomic(path: Path, data) -> None:
    tmp = _tmp(path)
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    _replace(tmp, path)


def read_json(path: Path) -> dict:
    for _ in range(10):
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except FileNotFoundError:
            return {}
        except (json.JSONDecodeError, PermissionError):
            time.sleep(0.05)
    return {}


def save_pt(obj, path: Path) -> None:
    tmp = _tmp(path)
    torch.save(obj, tmp)
    _replace(tmp, path)


def load_pt(path: Path):
    """캐시 읽기. 깨진 파일(예전에 끊긴 쓰기)은 지우고 None(다시 만들게)."""
    try:
        return torch.load(path)
    except FileNotFoundError:
        return None
    except Exception as e:  # noqa: BLE001
        log(f"  깨진 캐시 지움: {path.name} ({type(e).__name__})")
        path.unlink(missing_ok=True)
        return None


def write_wav_atomic(path: Path, y: np.ndarray, sr: int) -> None:
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.wav")
    sf.write(str(tmp), y.astype(np.float32), sr)
    _replace(tmp, path)


class Progress:
    """실행기가 읽는 진행 파일. 세 단계(참고 코드, 생성, 복원)를 0~1 로 합친다. 쓰기 실패가 합성을 멈추지 않게 한다."""
    WEIGHT = {"encode": (0.0, 0.2), "generate": (0.2, 0.9), "decode": (0.9, 1.0)}

    def __init__(self, path: Path) -> None:
        self.path = path

    def update(self, phase: str, done: int, total: int) -> None:
        a, b = self.WEIGHT[phase]
        frac = a + (b - a) * (done / total if total else 1.0)
        try:
            write_json_atomic(self.path, {"phase": phase, "done": done, "total": total, "fraction": round(frac, 4)})
        except OSError:
            pass


class Record:
    """out_dir/result.json: 줄마다 {segment_id, path, gen, text, start_sec, end_sec, duration_sec, ...}. 줄마다 바로 쓴다."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows = {int(r["segment_id"]): r for r in read_json(path).get("lines") or []}

    def drop(self, sid: int) -> None:
        if self.rows.pop(sid, None) is not None:
            self.save()

    def put(self, row: dict) -> None:
        self.rows[int(row["segment_id"])] = row
        self.save()

    def only(self, ids: set[int]) -> None:
        self.rows = {k: v for k, v in self.rows.items() if k in ids}
        self.save()

    def save(self) -> None:
        write_json_atomic(self.path, {"engine": ENGINE, "lines": [self.rows[k] for k in sorted(self.rows)]})


def to_mono(y: np.ndarray) -> np.ndarray:
    return y.mean(axis=1) if y.ndim > 1 else y


def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _sha(obj) -> str:
    return hashlib.sha1(json.dumps(obj, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


def check_source(cache: Path, vocals: Path, ref: Path, model: str, codec: str) -> str:
    """원본 목소리·참고 음성·모델·코덱 지문. 바뀌었으면(분리를 다시 돌림 등) 캐시를 통째로 비운다.
    지문은 생성 캐시 이름에도 들어가서, 결과 기록에 남은 옛 소리도 다시 만들게 된다."""
    key = moss_source_key(vocals, ref, model, codec)
    if read_json(cache / "source.json").get("key") == key:
        return key
    stale = [p for p in cache.iterdir() if p.is_file()]
    for p in stale:
        p.unlink(missing_ok=True)
    if stale:
        log(f"원본 소리·모델이 바뀌어 캐시 {len(stale)}개를 비움")
    write_json_atomic(cache / "source.json", {"key": key})
    return key


def ref_name(seg: dict) -> str:
    return f"ref_{seg['segment_id']:04d}_{_sha([round(seg['start_sec'], 3), round(seg['end_sec'], 3)])[:8]}.pt"


def target_tokens(seg: dict, use_duration: bool) -> int | None:
    if not use_duration:
        return None
    syl = seg.get("actual_ko_syllables") or 0
    return int(round(max(seg["allowed_duration_sec"], syl / MAX_SYL_PER_SEC) * FRAME_HZ))


def gen_name(seg: dict, target: int | None, seed: int, source: str) -> str:
    """생성 캐시 이름: 대사·길이·씨앗·참고 음성(구간과 원본 지문)이 같을 때만 예전 생성을 다시 쓴다."""
    return f"gen_{seg['segment_id']:04d}_{_sha([seg.get('translated_ko', ''), target, seed, ref_name(seg), source])}.pt"


def load_processor(model: str, codec: str):
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(model, trust_remote_code=True, codec_path=codec, codec_weight_dtype="bf16")


def load_lm(model_id: str):
    from transformers import AutoModel
    model = AutoModel.from_pretrained(model_id, trust_remote_code=True, attn_implementation="sdpa",
                                      torch_dtype=torch.bfloat16).to(DEV)
    model.eval()
    if torch.cuda.is_available():
        log(f"언어 모델 올림, VRAM {torch.cuda.memory_allocated() / 2**30:.1f}GiB")
    return model


def phase_encode(processor, segs: list[dict], vocals_wav: Path, ref_wav: Path, cache: Path, prog: Progress) -> dict:
    """문장마다 참고 음성 코드. ref_meta.json 에 고른 방식(구간·전체)과 SNR 을 남긴다(참고 파일 이름으로)."""
    meta = read_json(cache / "ref_meta.json")
    gpath = cache / "ref_global.pt"
    todo = [s for s in segs if load_pt(cache / ref_name(s)) is None]  # 못 읽는 파일은 load_pt 가 지움
    if not todo:
        prog.update("encode", 1, 1)
        return meta
    processor.audio_tokenizer = processor.audio_tokenizer.to(DEV)
    glob_codes = load_pt(gpath)
    if glob_codes is None:
        g, gsr = sf.read(str(ref_wav), dtype="float32")
        with torch.no_grad():
            glob_codes = processor.encode_audios_from_wav([torch.from_numpy(to_mono(g))], gsr)[0]
        save_pt(glob_codes, gpath)
    vocal, vsr = sf.read(str(vocals_wav), dtype="float32")
    vocal = to_mono(vocal)
    for i, s in enumerate(todo):
        a, b = max(0, int(s["start_sec"] * vsr)), min(len(vocal), int(s["end_sec"] * vsr))
        clip = vocal[a:b]
        dur, snr = len(clip) / float(vsr), estimate_snr_db(clip, vsr)
        if dur >= MIN_SEG_REF_SEC and snr >= MIN_SEG_SNR_DB:
            with torch.no_grad():
                codes = processor.encode_audios_from_wav([torch.from_numpy(clip.copy())], vsr)[0]
            mode = "FULL_SEG_REF"
        else:
            codes, mode = glob_codes, "GLOBAL_FALLBACK"
        save_pt(codes, cache / ref_name(s))
        meta[ref_name(s)] = {"ref_mode": mode, "snr_db": snr}
        write_json_atomic(cache / "ref_meta.json", meta)
        prog.update("encode", i + 1, len(todo))
    processor.audio_tokenizer = processor.audio_tokenizer.to("cpu")
    free_cuda()
    log(f"참고 코드: {len(todo)}문장")
    return meta


def phase_generate(processor, model_id: str, segs: list[dict], cache: Path, use_duration: bool, seed: int,
                   source: str, prog: Progress) -> dict[int, Path]:
    """대사를 소리 코드로. 돌려주는 것은 문장 번호 → 생성 캐시 파일."""
    plan = {}
    for s in segs:
        target = target_tokens(s, use_duration)
        plan[s["segment_id"]] = (cache / gen_name(s, target, seed, source), target)
    todo = [s for s in segs if load_pt(plan[s["segment_id"]][0]) is None]
    if not todo:
        prog.update("generate", 1, 1)
        return {sid: p for sid, (p, _) in plan.items()}
    model = load_lm(model_id)
    for i, s in enumerate(todo):
        sid = s["segment_id"]
        path, target = plan[sid]
        ref = load_pt(cache / ref_name(s))
        if ref is None:
            raise RuntimeError(f"참고 음성 코드가 없습니다: {ref_name(s)}")
        msg = processor.build_user_message(text=s["translated_ko"], reference=[ref], language="Korean", tokens=target)
        max_new = max(300, int((target or s["orig_duration_sec"] * FRAME_HZ) * 3) + 100)
        saved = {"failed": True, "target_tokens": target}
        for attempt in range(3):  # 드물게 빈 소리가 나오면 씨앗을 바꿔 다시
            torch.manual_seed(seed + sid * 10 + attempt)
            batch = processor([[msg]], mode="generation")
            with torch.no_grad():
                out = model.generate(input_ids=batch["input_ids"].to(DEV),
                                     attention_mask=batch["attention_mask"].to(DEV),
                                     max_new_tokens=max_new, do_sample=True, audio_temperature=1.7,
                                     audio_top_p=0.8, audio_top_k=25, audio_repetition_penalty=1.0)
            start_length, gen_ids = out[0]
            content = processor._parse_text_codes(int(start_length), gen_ids[:, 0])
            codes = gen_ids[:, 1:].cpu()
            non_pad = (~codes.eq(int(processor.model_config.audio_pad_token_id)).all(dim=1)).sum().item()
            if content != "" and non_pad > 0:
                saved = {"start_length": int(start_length), "codes": codes, "target_tokens": target}
                break
            log(f"  문장 {sid}: 빈 결과, 다시 ({attempt + 1}/3)")
        save_pt(saved, path)
        prog.update("generate", i + 1, len(todo))
    del model
    free_cuda()
    return {sid: p for sid, (p, _) in plan.items()}


def phase_decode(processor, segs: list[dict], gens: dict[int, Path], meta: dict, source: str, out_dir: Path,
                 name: str, rec: Record, prog: Progress) -> None:
    """코드를 소리로. 같은 생성으로 이미 만든 소리(기록의 gen 이 같고 파일이 있음)는 다시 만들지 않는다.
    줄마다: 기록에서 빼기 → 소리 바꿔 넣기 → 기록 넣기(도중에 꺼져도 기록과 소리가 어긋나지 않게)."""
    todo = [s for s in segs if (rec.rows.get(s["segment_id"]) or {}).get("gen") != gens[s["segment_id"]].name
            or not (out_dir / name.format(s["segment_id"])).is_file()]
    if not todo:
        prog.update("decode", 1, 1)
        return
    processor.audio_tokenizer = processor.audio_tokenizer.to(DEV)
    sr = int(processor.model_config.sampling_rate)
    for i, s in enumerate(todo):
        sid = s["segment_id"]
        g = load_pt(gens[sid])
        if g is None:
            raise RuntimeError(f"생성 캐시가 없습니다: {gens[sid].name}")
        failed = bool(g.get("failed"))
        if failed:
            y = np.zeros(int(0.2 * sr), dtype=np.float32)
        else:
            with torch.no_grad():
                dec = processor._parse_audio_codes(g["start_length"], g["codes"].to(DEV), return_stereo=True)
            y = torch.cat([d.float().cpu() for d in dec], dim=-1).numpy() if dec else np.zeros((2, 1), np.float32)
            y = y.mean(axis=0) if y.ndim == 2 else y
        wav = out_dir / name.format(sid)
        rec.drop(sid)
        write_wav_atomic(wav, y, sr)
        dur = len(y) / float(sr)
        m = meta.get(ref_name(s), {})
        rec.put({"segment_id": sid, "path": str(wav), "gen": gens[sid].name, "text": s.get("translated_ko", ""),
                 "start_sec": s["start_sec"], "end_sec": s["end_sec"], "duration_sec": round(dur, 3),
                 "duration_ratio": round(dur / max(0.2, s["allowed_duration_sec"]), 3),
                 "ref_mode": m.get("ref_mode", "?"), "seg_snr_db": m.get("snr_db"), "source": source, "failed": failed,
                 "finished_at": time.time()})
        prog.update("decode", i + 1, len(todo))
    processor.audio_tokenizer = processor.audio_tokenizer.to("cpu")
    free_cuda()


def main() -> int:
    ap = argparse.ArgumentParser(description="MOSS-TTS 4B 목소리 복제 합성")
    ap.add_argument("--work", required=True, type=Path, help="작업의 work 폴더(manifest_translate.json 이 있는 곳)")
    ap.add_argument("--vocals", required=True, type=Path, help="원본 목소리(분리한 목소리 또는 원본 소리)")
    ap.add_argument("--ref", required=True, type=Path, help="전체 참고 음성(문장 구간이 짧거나 시끄러울 때)")
    ap.add_argument("--model", default=f"OpenMOSS-Team/{ENGINE}")
    ap.add_argument("--codec", default="OpenMOSS-Team/MOSS-Audio-Tokenizer-v2")
    ap.add_argument("--only", default="", help="이 줄만(쉼표로 줄 번호), 미리듣기")
    ap.add_argument("--out", type=Path, help="--only 결과 폴더(기본 work/preview)")
    ap.add_argument("--no-duration", action="store_true", help="길이 지정 끔")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    work = args.work.resolve()
    segs = json.loads((work / "manifest_translate.json").read_text(encoding="utf-8"))["segments"]
    all_ids = {s["segment_id"] for s in segs}
    preview = bool(args.only.strip())
    if preview:
        want = {int(x) for x in args.only.split(",") if x.strip()}
        segs = [s for s in segs if s["segment_id"] in want]
        out_dir, name = (args.out or work / "preview").resolve(), "line_{:04d}.wav"
    else:
        out_dir, name = work / "s4_tts", "seg_{:04d}_raw.wav"
    cache = work / "s4_moss"
    cache.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    prog = Progress(out_dir / "progress.json")
    rec = Record(out_dir / "result.json")  # 미리듣기는 앞서 들은 줄도 남긴다(이번 줄만 새로)
    log(f"MOSS-TTS | 문장 {len(segs)} | {'미리듣기' if preview else '전체'} | 길이 지정 {'끔' if args.no_duration else '켬'}")
    if not preview:
        rec.only(all_ids)  # 대본에서 없어진 줄의 기록은 버린다
    if not segs:
        return 0

    vocals, ref = args.vocals.resolve(), args.ref.resolve()
    source = check_source(cache, vocals, ref, args.model, args.codec)
    processor = load_processor(args.model, args.codec)
    meta = phase_encode(processor, segs, vocals, ref, cache, prog)
    gens = phase_generate(processor, args.model, segs, cache, not args.no_duration, args.seed, source, prog)
    phase_decode(processor, segs, gens, meta, source, out_dir, name, rec, prog)
    bad = [s["segment_id"] for s in segs if rec.rows[s["segment_id"]].get("failed")]
    write_json_atomic(out_dir / "progress.json", {"phase": "done", "fraction": 1.0, "done": len(segs), "total": len(segs),
                                                  "failed": bad, "finished_at": time.time()})
    log(f"끝: 문장 {len(segs)}, 실패 {len(bad)} {bad[:10]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
