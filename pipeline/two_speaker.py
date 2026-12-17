"""2인 화자 붙이기(실험, 기본 꺼짐): 대본 줄마다 speaker_id 를 SPEAKER_00/SPEAKER_01 로 붙입니다.

받아쓰기(transcribe.py)는 모든 줄을 SPEAKER_00 하나로 두지만, 목소리 합성(tts.py)은 이미 speaker_id 별로 참고 목소리를
따로 뽑습니다. 그래서 줄마다 화자만 바르게 붙이면 원래 두 사람 목소리를 따로 복제합니다. 이 도구는 speaker_id 만 바꾸고
다른 키·값·순서는 그대로 둡니다. 원본은 <manifest>.bak 로 먼저 남깁니다(이미 있으면 처음 것을 지킴).

<실행 방법 정리>
  자동(pyannote community-1, 앞단 환경, HF 조건 수락 필요):
    front-python pipeline/two_speaker.py --vocals <분리 목소리 wav> --manifest <manifest json> [--num-speakers 2]
  수동(HF 없이):
    front-python pipeline/two_speaker.py --manifest <manifest json> --make-template      # speakers_template.json 생성
    front-python pipeline/two_speaker.py --manifest <manifest json> --map speakers.json   # 채운 표 적용
  map 형식: {"<segment_id>": "SPEAKER_00"|"SPEAKER_01"} (템플릿처럼 {"<id>": {"speaker": ...}} 도 읽음, 빈 값은 그대로 둠)

<한계>
  한 줄 안에서 화자가 바뀌면 나누지 않고 가장 많이 겹친 화자로 붙입니다(겹침 비율은 진단 파일에만 적음).
  진단 파일 two_speaker_report.json 의 수치는 기술통계일 뿐 합격 기준이 아닙니다.
"""

from __future__ import annotations

import sys
from pathlib import Path

# 스크립트로 띄우면 sys.path[0] 이 pipeline/ 이라 같은 이름의 모듈이 표준 모듈을 가릴 수 있습니다 → 저장소 루트로
_REPO = str(Path(__file__).resolve().parents[1])
if sys.path and Path(sys.path[0] or ".").resolve() == Path(__file__).resolve().parent:
    sys.path[0] = _REPO
elif _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
from typing import Any  # noqa: E402

MODEL_ID = "pyannote/speaker-diarization-community-1"
SPEAKER_RE = re.compile(r"\ASPEAKER_\d{2}\Z")
DIAR_SR = 16000

Turn = tuple[float, float, str]  # (시작 초, 끝 초, pyannote 화자 이름)


def log(msg: str) -> None:
    print(f"[2인 화자] {msg}", flush=True)


# ---------------------------------------------------------------- manifest 읽기·쓰기

def load_rows(path: Path) -> tuple[Any, list[dict[str, Any]]]:
    """manifest(json) → (원래 문서, 줄 목록). {"segments": [...]} 와 줄 목록 그대로인 파일을 모두 읽습니다."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    rows = doc.get("segments") if isinstance(doc, dict) else doc
    if not isinstance(rows, list):
        raise ValueError(f"줄 목록(segments)을 찾지 못했습니다: {path}")
    return doc, rows


def save_rows(path: Path, doc: Any) -> Path:
    """원본을 .bak 로 먼저 남기고(이미 있으면 처음 것을 지킴) 같은 자리에 씁니다. .bak 경로를 돌려줍니다."""
    bak = path.with_name(path.name + ".bak")
    if not bak.exists():
        shutil.copy2(path, bak)
    tmp = path.with_name(path.name + ".two_speaker.tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)
    return bak


# ---------------------------------------------------------------- 자동 배정(순수 함수, 시험 대상)

def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _gap(a0: float, a1: float, b0: float, b1: float) -> float:
    """두 구간 사이 거리(겹치면 0)."""
    return max(0.0, b0 - a1, a0 - b1)


def assign_speakers(rows: list[dict[str, Any]], turns: list[Turn]) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """줄마다 [start_sec, end_sec] 와 가장 많이 겹치는 화자를 고릅니다. 겹침이 0 이면 가장 가까운 화자 구간.
    화자 이름은 대본에 처음 나온 순서로 SPEAKER_00, SPEAKER_01 … 로 다시 매깁니다.
    돌려주는 값: ({segment_id 문자열: 새 speaker_id}, 줄마다 진단 기록)."""
    if not turns:
        raise ValueError("화자 나누기 결과에 말한 구간이 없습니다.")
    raw: list[tuple[str, str, float, float, float, bool]] = []  # (sid, 원래 이름, 길이, 자기 겹침, 남 겹침, 겹침 0 여부)
    for r in rows:
        s0, s1 = float(r["start_sec"]), float(r["end_sec"])
        per: dict[str, float] = {}
        for t0, t1, lab in turns:
            per[lab] = per.get(lab, 0.0) + _overlap(s0, s1, t0, t1)
        best = max(per.values()) if per else 0.0
        if best > 0.0:
            lab = min((k for k, v in per.items() if v == best), key=str)  # 같으면 이름순(결정적)
            no_overlap = False
        else:
            lab = min(turns, key=lambda t: (_gap(s0, s1, t[0], t[1]), t[0]))[2]
            no_overlap = True
        other = sum(v for k, v in per.items() if k != lab)
        raw.append((str(r["segment_id"]), lab, max(0.0, s1 - s0), per.get(lab, 0.0), other, no_overlap))

    rename: dict[str, str] = {}
    for _, lab, *_ in raw:
        if lab not in rename:
            rename[lab] = f"SPEAKER_{len(rename):02d}"
    mapping = {sid: rename[lab] for sid, lab, *_ in raw}
    detail = [
        {"segment_id": sid, "speaker_id": rename[lab], "duration_sec": round(dur, 3),
         "own_overlap_sec": round(own, 3), "other_overlap_sec": round(other, 3),
         "other_overlap_ratio": round(other / dur, 3) if dur > 0 else 0.0, "no_overlap_nearest": no}
        for sid, lab, dur, own, other, no in raw
    ]
    return mapping, detail


def apply_mapping(rows: list[dict[str, Any]], mapping: dict[str, str]) -> int:
    """speaker_id 값만 바꿉니다(키 자리·다른 값 그대로). 바뀐 줄 수를 돌려줍니다."""
    changed = 0
    for r in rows:
        new = mapping.get(str(r.get("segment_id")))
        if not new:
            continue
        if r.get("speaker_id") != new:
            changed += 1
        r["speaker_id"] = new  # 키가 이미 있으면 같은 자리 값만 바뀜
    return changed


# ---------------------------------------------------------------- 수동 map

def make_template(rows: list[dict[str, Any]], out: Path) -> None:
    tpl = {
        str(r["segment_id"]): {
            "speaker": "",
            "start_sec": r.get("start_sec"),
            "end_sec": r.get("end_sec"),
            "text": r.get("source_en") or r.get("text") or "",
            "ko": r.get("translated_ko") or "",
        }
        for r in rows
    }
    out.write_text(json.dumps(tpl, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"템플릿 {len(tpl)}줄 → {out} (speaker 칸에 SPEAKER_00 또는 SPEAKER_01, 빈 칸은 그대로 둠)")


def read_map(path: Path, rows: list[dict[str, Any]]) -> dict[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("map 파일은 {segment_id: SPEAKER_xx} 형식이어야 합니다.")
    ids = {str(r.get("segment_id")) for r in rows}
    out: dict[str, str] = {}
    for k, v in data.items():
        spk = v.get("speaker") if isinstance(v, dict) else v
        spk = str(spk or "").strip()
        if not spk:
            continue
        if not SPEAKER_RE.match(spk):
            raise ValueError(f"segment {k}: 화자 이름 '{spk}' 이 SPEAKER_00 형식이 아닙니다.")
        if str(k) not in ids:
            raise ValueError(f"map 의 segment_id {k} 가 manifest 에 없습니다.")
        out[str(k)] = spk
    return out


# ---------------------------------------------------------------- pyannote

def _hf_token() -> str | None:
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if tok:
        return tok
    try:  # 서버처럼 저장소 맨 위 .env 에서(값은 출력하지 않음)
        from pipeline.dubsel_bridge import dotenv_value

        return dotenv_value("HF_TOKEN") or None
    except Exception:  # noqa: BLE001
        return None  # None 이면 huggingface_hub 로그인 캐시를 씀


def diarize(vocals: Path, num_speakers: int, device: str) -> list[Turn]:
    """pyannote community-1 로 말한 구간을 나눕니다. 소리는 메모리로 넘겨 경로·디코더 문제를 피합니다."""
    from pyannote.audio import Pipeline  # 먼저 불러 환경 문제를 바로 드러냄

    import numpy as np
    import soundfile as sf
    import torch

    wav, sr = sf.read(str(vocals), dtype="float32", always_2d=True)
    mono = torch.from_numpy(np.ascontiguousarray(wav.mean(axis=1)))[None, :]
    if sr != DIAR_SR:
        import torchaudio.functional as AF

        mono = AF.resample(mono, sr, DIAR_SR)
        sr = DIAR_SR
    pipe = Pipeline.from_pretrained(MODEL_ID, token=_hf_token())
    if pipe is None:
        raise RuntimeError(f"{MODEL_ID} 를 불러오지 못했습니다(HF 조건 수락·토큰 확인).")
    if device == "cuda" and torch.cuda.is_available():
        pipe.to(torch.device("cuda"))
    out = pipe({"waveform": mono, "sample_rate": sr}, num_speakers=num_speakers)
    ann = getattr(out, "exclusive_speaker_diarization", None)
    if ann is None:
        ann = getattr(out, "speaker_diarization", out)
    turns = [(float(seg.start), float(seg.end), str(lab)) for seg, _, lab in ann.itertracks(yield_label=True)]
    turns.sort(key=lambda t: (t[0], t[1]))
    return turns


# ---------------------------------------------------------------- 진단

def build_report(rows: list[dict[str, Any]], method: str, detail: list[dict[str, Any]] | None,
                 changed: int, mapped: int) -> dict[str, Any]:
    by: dict[str, dict[str, float]] = {}
    for r in rows:
        spk = str(r.get("speaker_id") or "SPEAKER_00")
        b = by.setdefault(spk, {"lines": 0, "speech_sec": 0.0})
        b["lines"] += 1
        b["speech_sec"] = round(b["speech_sec"] + max(0.0, float(r["end_sec"]) - float(r["start_sec"])), 3)
    rep: dict[str, Any] = {"method": method, "lines": len(rows), "mapped_lines": mapped,
                           "changed_lines": changed, "speakers": by,
                           "note": "기술통계만 기록함. 판정 기준 아님. 한 줄 안 화자 전환은 나누지 않음."}
    if detail is not None:
        ratios = [d["other_overlap_ratio"] for d in detail]
        rep["other_overlap_ratio"] = {
            "mean": round(sum(ratios) / len(ratios), 3) if ratios else 0.0,
            "max": max(ratios) if ratios else 0.0,
            "lines_gt0": [d["segment_id"] for d in detail if d["other_overlap_ratio"] > 0],
        }
        rep["no_overlap_nearest_lines"] = [d["segment_id"] for d in detail if d["no_overlap_nearest"]]
        rep["per_line"] = detail
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--vocals", type=Path, help="화자 나누기에 쓸 분리 목소리(자동 모드)")
    ap.add_argument("--num-speakers", type=int, default=2)
    ap.add_argument("--map", type=Path, help="수동 map json(주면 자동 대신 씀)")
    ap.add_argument("--make-template", action="store_true", help="수동 map 템플릿만 만들고 끝냄")
    ap.add_argument("--template-out", type=Path, help="템플릿 경로(기본 manifest 옆 speakers_template.json)")
    ap.add_argument("--report", type=Path, help="진단 파일(기본 manifest 옆 two_speaker_report.json)")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args(argv)

    manifest = args.manifest
    doc, rows = load_rows(manifest)
    if args.make_template:
        make_template(rows, args.template_out or manifest.with_name("speakers_template.json"))
        return 0

    detail: list[dict[str, Any]] | None = None
    if args.map:
        method = "map"
        mapping = read_map(args.map, rows)
    else:
        if not args.vocals or not args.vocals.is_file():
            log("자동 모드에는 --vocals <분리 목소리 wav> 가 필요합니다.")
            return 2
        method = "auto"
        turns = diarize(args.vocals, args.num_speakers, args.device)
        log(f"화자 나누기 구간 {len(turns)}개, 화자 {len({t[2] for t in turns})}명")
        mapping, detail = assign_speakers(rows, turns)

    changed = apply_mapping(rows, mapping)
    bak = save_rows(manifest, doc)
    rep = build_report(rows, method, detail, changed, len(mapping))
    rep_path = args.report or manifest.with_name("two_speaker_report.json")
    rep_path.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = ", ".join(f"{k} {v['lines']}줄 {v['speech_sec']:.1f}초" for k, v in sorted(rep["speakers"].items()))
    log(f"방식 {method}: 바뀐 줄 {changed}/{len(rows)} | {summary} | 원본 {bak.name} | 진단 {rep_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
