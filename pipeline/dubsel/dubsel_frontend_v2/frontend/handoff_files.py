"""입력단이 다음 단계에 넘기는 인수인계 파일.

- media_info.json   (pstts.media_info.v1)
- refs.json         (pstts.refs.v1)
- reports/sep_report.json (pstts.sep_report.v1)

스키마: schemas/contracts/ (dubsel 쪽 integration/contracts/ 와 같은 파일).
검사 실패 = 파일을 쓰지 않고 예외(ContractError / RefsError). 가짜 값으로 채우지 않습니다.
"""
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path

import jsonschema
import numpy as np
import soundfile as sf

SCHEMA_DIR = Path(__file__).resolve().parents[1] / "schemas" / "contracts"
REFS_SAMPLE_RATE = 48000
RESIDUAL_FLOOR_DB = -200.0  # 잔차 에너지가 정확히 0 일 때의 표기값 (-inf 방지)
SILENCE_DBFS = -90.0        # 각 RMS > −90 dBFS


class ContractError(RuntimeError):
    """인수인계 파일의 논리 검사 실패 (멈춤 조건)."""


class RefsError(ContractError):
    pass


def _validate(doc: dict, name: str) -> None:
    schema = json.loads((SCHEMA_DIR / f"{name}.v1.schema.json").read_text(encoding="utf-8"))
    errs = sorted(jsonschema.Draft202012Validator(schema).iter_errors(doc), key=lambda e: list(e.path))
    if errs:
        raise ContractError(f"{name}.v1 스키마 위반: " + "; ".join(
            f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errs[:5]))


def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ffmpeg_version_line() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise ContractError("ffmpeg not found on PATH")
    out = subprocess.run([exe, "-version"], capture_output=True, text=True, check=True).stdout
    return out.splitlines()[0].strip()


# ------------------------------------------------------------------ media_info.json
def write_media_info(out_dir, clip_id: str, video_path, media: dict) -> dict:
    """media = ingest.run_ingest 반환값(source.*, duration_ms, flags)을 그대로 옮깁니다.
    ⑥ 논리 검사: duration_ms 정수 > 0, mixture_48k 표본 수/48 과 audio.duration_ms 차 ≤ 1 ms, 스키마 통과."""
    out_dir, video_path = Path(out_dir), Path(video_path)
    src = media["source"]
    doc = {
        "schema": "pstts.media_info.v1",
        "clip_id": clip_id,
        "source_video": video_path.name,
        "source_sha256": file_sha256(video_path),
        "duration_ms": media["duration_ms"],
        "video": {"fps": float(src["fps"]), "width": src["width"], "height": src["height"],
                  "duration_ms": src["video_ms"]},
        "audio": {"sample_rate": src["audio_sample_rate"], "channels": src["audio_channels"],
                  "duration_ms": src["audio_ms"]},
        "flags": list(media.get("flags", [])),
        "ffmpeg_version": ffmpeg_version_line(),
    }
    d = doc["duration_ms"]
    if not isinstance(d, int) or isinstance(d, bool) or d <= 0:
        raise ContractError(f"duration_ms 는 정수 > 0 이어야 함: {d!r}")
    mix48 = out_dir / "audio" / "mixture_48k.wav"
    frames = sf.info(str(mix48)).frames
    diff = abs(frames / 48.0 - doc["audio"]["duration_ms"])
    if diff > 1.0:
        raise ContractError(f"mixture_48k 표본 수/48 = {frames / 48.0:.3f} ms, audio.duration_ms = "
                            f"{doc['audio']['duration_ms']} (차 {diff:.3f} ms > 1 ms)")
    _validate(doc, "media_info")
    _write_json(out_dir / "media_info.json", doc)
    return doc


# ------------------------------------------------------------------ refs.json
def _check_ref_wav(out_dir: Path, item: dict) -> None:
    spk = item["speaker_id"]
    p = out_dir / item["ref_wav"]
    if not p.exists():
        raise RefsError(f"{spk}: ref_wav 파일 없음: {item['ref_wav']}")
    info = sf.info(str(p))
    if info.samplerate != REFS_SAMPLE_RATE:
        raise RefsError(f"{spk}: ref_wav 표본률 {info.samplerate} != {REFS_SAMPLE_RATE} (48 kHz 필요)")
    wav_ms = info.frames * 1000.0 / info.samplerate
    if abs(item["ref_ms"] - wav_ms) > 1.0:
        raise RefsError(f"{spk}: ref_ms {item['ref_ms']} 와 wav 길이 {wav_ms:.3f} ms 차가 1 ms 초과")


def write_refs_json(out_dir, clip_id: str, refs: dict, speakers: list[dict], seg_speaker_ids) -> dict:
    """refs = refs.build_refs 반환값 {speaker_id: {ref_wav, ref_text, ref_ms, flags, clips}}.

    speaker_map: seg_speaker_ids ∪ refs 키 전부를 키로 둡니다. 자기 ref_wav 가 있으면 자기 자신,
    없으면(ref_missing·SPK_UNK 등) 참조를 가진 화자 중 speech_ms 최대(동률이면 id 사전순 앞)로 빌립니다.
    빌려 준 화자의 항목 flags 에 "ref_borrowed:<빌린 쪽 원래 id>" 를 추가합니다.
    참조를 가진 화자가 0명이면 RefsError. ⑥ 논리 검사: ref_wav 존재·48 kHz·ref_ms = wav 길이(±1 ms)."""
    out_dir = Path(out_dir)
    speech_ms = {s["speaker_id"]: int(s.get("speech_ms", 0)) for s in speakers}
    items = [{"speaker_id": spk, "ref_wav": r.get("ref_wav"), "ref_text": r.get("ref_text", ""),
              "ref_ms": int(r.get("ref_ms", 0)), "clips": [[int(s), int(e)] for s, e in r.get("clips", [])],
              "flags": list(r.get("flags", []))} for spk, r in refs.items()]
    owners = [i for i in items if i["ref_wav"]]
    if not owners:
        raise RefsError("참조 음성을 가진 화자가 0명")
    for it in owners:
        _check_ref_wav(out_dir, it)
    by_id = {i["speaker_id"]: i for i in items}
    lender = min(owners, key=lambda i: (-speech_ms.get(i["speaker_id"], 0), i["speaker_id"]))
    speaker_map = {}
    for spk in sorted(set(seg_speaker_ids) | set(refs)):
        own = by_id.get(spk)
        if own is not None and own["ref_wav"]:
            speaker_map[spk] = spk
        else:
            speaker_map[spk] = lender["speaker_id"]
            lender["flags"].append(f"ref_borrowed:{spk}")
    doc = {"schema": "pstts.refs.v1", "clip_id": clip_id, "sample_rate": REFS_SAMPLE_RATE,
           "items": items, "speaker_map": speaker_map}
    _validate(doc, "refs")
    _write_json(out_dir / "refs.json", doc)
    return doc


# ------------------------------------------------------------------ reports/sep_report.json
def _rms_dbfs(x: np.ndarray) -> float:
    r = math.sqrt(float(np.mean(np.asarray(x, dtype=np.float64) ** 2))) if len(x) else 0.0
    return 20.0 * math.log10(r) if r > 0 else float("-inf")


def write_sep_report(out_dir, enh: dict, mix, voc, bgm, sr: int) -> dict:
    """보강 파일. mix = mixture_48k, voc = 보컬(demucs 가 있으면 vocals_demucs_48k, 아니면
    enhanced_48k), bgm = bgm_48k 또는 None(df2). 값은 인자로 받은 파형에서 계산합니다.
    residual_db = 10·log10(Σ(mix−voc−bgm)² / Σmix²); 분자가 0 이면 -200.0. df2 이면 bgm 관련 값은 null.
    ⑥ 논리 검사: 세 파형 표본 수 = mixture 표본 수, 각 RMS > −90 dBFS → 아니면 ContractError."""
    out_dir = Path(out_dir)
    mix = np.asarray(mix, dtype=np.float64)
    voc = np.asarray(voc, dtype=np.float64)
    method = enh["method"]
    has_bgm = bgm is not None and method != "df2"
    names = [("vocals", voc)] + ([("bgm", np.asarray(bgm, dtype=np.float64))] if has_bgm else [])
    for name, x in names:
        if len(x) != len(mix):
            raise ContractError(f"{name} 표본 수 {len(x)} != mixture 표본 수 {len(mix)}")
    mix_db = _rms_dbfs(mix)
    if not mix_db > SILENCE_DBFS:
        raise ContractError(f"mixture RMS {mix_db:.1f} dBFS 가 {SILENCE_DBFS:.0f} 이하 (무음 파일)")
    voc_db = _rms_dbfs(voc)
    if not voc_db > SILENCE_DBFS:
        raise ContractError(f"vocals RMS {voc_db:.1f} dBFS 가 {SILENCE_DBFS:.0f} 이하 (무음 파일, -90 기준)")
    bgm_db = residual = None
    if has_bgm:
        b = names[1][1]
        bgm_db = _rms_dbfs(b)
        if not bgm_db > SILENCE_DBFS:
            raise ContractError(f"bgm RMS {bgm_db:.1f} dBFS 가 {SILENCE_DBFS:.0f} 이하 (무음 파일, -90 기준)")
        num = float(np.sum((mix - voc - b) ** 2))
        den = float(np.sum(mix ** 2))
        residual = RESIDUAL_FLOOR_DB if num == 0.0 else 10.0 * math.log10(num / den)
    dm = enh.get("demucs") or {}
    if method == "demucs" and "seconds" in dm:
        seconds = float(dm["seconds"])
    else:
        seconds = float(enh.get("rtf") or 0.0) * len(mix) / sr
    doc = {"schema": "pstts.sep_report.v1", "method": method,
           "model": dm.get("model") or enh.get("model"),
           "sources": list(dm.get("sources", [])), "seconds": seconds,
           "residual_db": residual, "bgm_rms_dbfs": bgm_db, "vocals_rms_dbfs": voc_db}
    _validate(doc, "sep_report")
    _write_json(out_dir / "reports" / "sep_report.json", doc)
    return doc
