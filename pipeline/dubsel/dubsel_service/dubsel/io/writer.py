"""05 직렬화.

- 실수는 cfg.output.float_digits 자리로 고정(0.5 올림), 키 순서는 고정, ensure_ascii=False, 줄바꿈 LF.
- 저장 전에 스키마와 불변식(io/invariants)을 검사하고, 위반이 있으면 파일을 쓰지 않고 InvariantError 를 던집니다.
"""
from __future__ import annotations

import json
import math
import numbers
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from ..common import errors
from ..common.errors import InvariantError, SchemaError
from ..common.hashing import sha256_text
from ..common.rounding import fix_float


def make_run_id(input_hashes: list[str], config_hash: str) -> str:
    """sha256(입력 파일 해시들 + config_hash) 앞 12자리."""
    return sha256_text("\n".join([*[str(h) for h in input_hashes], str(config_hash)]))[:12]


def _fix(obj: Any, digits: int) -> Any:
    """모든 실수를 digits 자리로 고정합니다(numpy 실수도 float 로). NaN·inf 는 오류."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return obj
    if isinstance(obj, dict):
        return {k: _fix(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_fix(v, digits) for v in obj]
    if isinstance(obj, numbers.Integral):
        return int(obj)
    if isinstance(obj, numbers.Real):
        f = float(obj)
        if not math.isfinite(f):
            raise ValueError(f"05 에 쓸 수 없는 실수 값: {obj!r}")
        return fix_float(f, digits)
    raise TypeError(f"직렬화할 수 없는 자료형: {type(obj).__name__}")


def _uniq(items) -> list[str]:
    return list(dict.fromkeys(str(i) for i in items))


def chunks_of(ev, ctx) -> list[dict]:
    """후보 평가의 투영 -> 05 chunks. 병합된 덩어리는 앞 덩어리 start, 뒤 덩어리 pause 를 씁니다."""
    from ..selector.p_selector.projection import chunk_groups

    proj = ev.projection
    if proj is None:
        raise ValueError(f"cand {ev.candidate.cand_id}: 투영이 없어 덩어리를 만들 수 없다")
    ach = ctx.analysis.chunks
    groups = chunk_groups(len(ach), proj.merged_pauses)
    if len(groups) != len(proj.chunk_texts):
        raise ValueError(f"덩어리 수 불일치: 분석 묶음 {len(groups)}, 투영 {len(proj.chunk_texts)}")
    out = []
    for k, grp in enumerate(groups):
        out.append({"idx": k, "text": proj.chunk_texts[k], "start_ms": int(ach[grp[0]].start_ms),
                    "target_ms": int(proj.chunk_target_ms[k]), "pause_after_ms": int(ach[grp[-1]].pause_after_ms),
                    "rho": proj.rho[k], "rho_tts": proj.rho_tts[k]})
    return out


def segment_dict(res, ctx, cfg, extra_warnings: Optional[list] = None) -> dict:
    """SelectionResult 하나 -> 05 segments[] 항목(dict, 키 순서 고정)."""
    from ..selector.p_selector.projection import merged_w_lip

    ch = res.chosen
    if ch is None:
        raise ValueError(f"seg {res.seg_id}: chosen 이 없다")
    chunks = chunks_of(ch, ctx)
    alternates = []
    for a in res.alternates:
        alternates.append({
            "cand_id": a.candidate.cand_id, "text_ko": a.candidate.text, "filled": bool(a.filled),
            "lowest_level_passed": a.lowest_level_passed,
            "chunks": chunks_of(a, ctx) if a.projection is not None else []})
    style_gate = ch.gates.get("style")
    bounds = cfg.p3.bounds.L0
    return {
        "seg_id": res.seg_id,
        "speaker_id": ctx.analysis.speaker_id,
        "status": res.status,
        "fallback_level": int(res.fallback_level),
        "reparaphrased": bool(res.reparaphrased),
        "needs_human_review": bool(res.needs_human_review),
        "text_ko": " ".join(c["text"] for c in chunks),
        "chunks": chunks,
        "applied_rho_bounds": list(res.applied_rho_bounds) if res.applied_rho_bounds else None,
        "applied_delta": res.applied_delta,
        "alternates": alternates,
        "scores": {"q": ch.q, "d": ch.d, "t": ch.t, "s": ch.s,
                   "style_ok": None if style_gate is None else bool(style_gate.passed), "labse": ch.labse},
        "lip": {"w_lip": merged_w_lip(ctx, ch.projection), "dtw_band_ratio": float(cfg.c5.band_ratio)},
        "verify": {"rho_bounds": [float(bounds[0]), float(bounds[1])], "max_cer": float(cfg.verify.max_cer),
                   "max_resynth": int(cfg.verify.max_resynth), "max_reparaphrase": int(cfg.verify.max_reparaphrase)},
        "tts_params": {"postprocess_output": bool(cfg.tts_params.postprocess_output),
                       "pad_duration": cfg.tts_params.pad_duration, "fade_duration": cfg.tts_params.fade_duration},
        "warnings": _uniq([*(extra_warnings or []), *res.warnings]),
    }


def build_script_final(results, ctx_info: dict, cfg, fixed_time: Optional[str] = None) -> dict:
    """ctx_info: clip_id, run_id, contexts{seg_id: SegmentContext}, skipped[], calibration_source, mock,
    config_hash(선택), seg_warnings{seg_id: [코드]}(선택)."""
    contexts = ctx_info["contexts"]
    seg_warnings = ctx_info.get("seg_warnings", {})
    created = fixed_time or ctx_info.get("created_at") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    segs = []
    for r in results:
        if r.seg_id not in contexts:
            raise KeyError(f"seg {r.seg_id}: SegmentContext 가 없다")
        segs.append(segment_dict(r, contexts[r.seg_id], cfg, seg_warnings.get(r.seg_id)))
    return {
        "schema": f"{cfg.output.schema_prefix}.script_final.v1",
        "clip_id": ctx_info["clip_id"],
        "selector": results[0].selector if results else str(cfg.selector),
        "run_id": ctx_info["run_id"],
        "config_hash": ctx_info.get("config_hash") or cfg.config_hash,
        "calibration_source": ctx_info["calibration_source"],
        "mock": bool(ctx_info["mock"]),
        "created_at": created,
        "segments": segs,
        "skipped": [{"seg_id": s["seg_id"], "reason": s["reason"]} for s in ctx_info.get("skipped", [])],
    }


def serialize(doc: dict, cfg) -> str:
    """실수 고정 + ensure_ascii=False + indent 2 + 끝 줄바꿈 LF."""
    fixed = _fix(doc, int(cfg.output.float_digits))
    return json.dumps(fixed, ensure_ascii=False, indent=2) + "\n"


def write_script_final(results, ctx_info, out_path, cfg, fixed_time=None) -> str:
    """05 을 검사한 뒤 저장하고 직렬화한 문자열을 돌려줍니다. 스키마·불변식 위반이면 저장하지 않고 InvariantError."""
    from . import invariants, schemas

    doc = build_script_final(results, ctx_info, cfg, fixed_time)
    text = serialize(doc, cfg)
    data = json.loads(text)
    model, problems = schemas.validate_data(data, schemas.ScriptFinalFile)
    if model is None:
        raise SchemaError("05 스키마 위반(저장 거부):\n  " + "\n  ".join(problems), code=errors.E_SCHEMA_INVALID,
                          problems=problems)
    violations = invariants.check_script_final(model, cfg=cfg)
    if violations:
        raise InvariantError("05 불변식 위반 %d건(저장 거부):\n  %s" % (len(violations), "\n  ".join(violations)),
                             code=errors.E_INVARIANT, violations=violations)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text.encode("utf-8"))  # LF 그대로
    return text
