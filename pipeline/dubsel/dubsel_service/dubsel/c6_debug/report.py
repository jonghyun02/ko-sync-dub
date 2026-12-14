"""05_debug.{json,csv,html} 작성 (C6). 후보 1행씩."""
from __future__ import annotations

import csv
import html
import io
import json
from pathlib import Path
from typing import Optional

from ..common.rounding import fix_float

COLUMNS = ["seg_id", "round", "fallback_level", "cand_id", "origin", "text", "style_detected", "style_ending",
           "style_pass", "n_eojeol", "boundaries", "chunk_texts", "rho_j", "rho_tts_j", "rate_pass_L0",
           "rate_pass_L1", "q", "q_ref", "semantic_pass_L0", "semantic_pass_L1", "labse", "d", "d_chunks", "w_lip",
           "mar_mean", "t", "s", "survived", "first_fail", "all_fail_reasons", "selected", "rank", "filled",
           "status"]
PASS_COLUMNS = ["style_pass", "rate_pass_L0", "rate_pass_L1", "semantic_pass_L0", "semantic_pass_L1", "survived"]
SCHEMA = "pstts.debug.v1"


def _fx(v, digits: int):
    if v is None or isinstance(v, (bool, str, int)):
        return v
    if isinstance(v, (list, tuple)):
        return [_fx(x, digits) for x in v]
    if isinstance(v, dict):
        return {k: _fx(x, digits) for k, x in v.items()}
    return fix_float(float(v), digits)


def _rank_order(res, cfg) -> list:
    """선택 → 대체 → 나머지 생존(S 순) → 나머지 비생존(S 순)."""
    from ..selector.p_selector.scoring import rank

    head = [res.chosen] + list(res.alternates) if res.chosen is not None else []
    used = {id(e) for e in head}
    rest = [e for e in res.evals if id(e) not in used]
    surv = rank([e for e in rest if e.survived], cfg)
    dead = rank([e for e in rest if not e.survived], cfg)
    return head + surv + dead


def build_debug_rows(results, contexts, cfg, extra: Optional[dict] = None) -> list[dict]:
    """후보 1행씩. contexts = {seg_id: SegmentContext}. extra = {seg_id: {"mar_mean": [...]}} (선택)."""
    from ..selector.p_selector.fallback import judge, q_ref_of
    from ..selector.p_selector.gates import fail_reasons

    digits = int(cfg.output.float_digits)
    extra = extra or {}
    rows: list[dict] = []
    for res in results:
        ctx = contexts.get(res.seg_id)
        order = _rank_order(res, cfg)
        rank_of = {id(e): i + 1 for i, e in enumerate(order)}
        q_ref = q_ref_of(res.evals)
        mar = (extra.get(res.seg_id) or {}).get("mar_mean")
        for ev in sorted(res.evals, key=lambda e: e.candidate.cand_id):
            p = ev.projection
            j0, j1 = judge(ev, "L0", q_ref, cfg), judge(ev, "L1", q_ref, cfg)
            reasons = []
            if "style" in ev.gates and not ev.gates["style"].passed:
                reasons.append(f"style: {ev.gates['style'].reason}")
            for lv, j in (("L0", j0), ("L1", j1)):
                for name in ("rate", "semantic"):
                    if not j[name].passed:
                        reasons.append(f"{lv} {name}: {j[name].reason}")
            if not reasons and not ev.survived and ev.gates:
                reasons = fail_reasons(ev.gates)
            if ctx is not None and p is not None:
                from ..selector.p_selector.projection import merged_w_lip
                w = merged_w_lip(ctx, p)
            else:
                w = None
            style_g = ev.gates.get("style")
            rows.append(_fx({
                "seg_id": res.seg_id, "round": ev.candidate.round, "fallback_level": res.fallback_level,
                "cand_id": ev.candidate.cand_id, "origin": ev.candidate.origin, "text": ev.candidate.text,
                "style_detected": ev.style_detected, "style_ending": ev.style_ending,
                "style_pass": None if style_g is None else bool(style_g.passed),
                "n_eojeol": len(ev.candidate.text.split()),
                "boundaries": list(p.boundaries) if p else None,
                "chunk_texts": " / ".join(p.chunk_texts) if p else "",
                "rho_j": list(p.rho) if p else None, "rho_tts_j": list(p.rho_tts) if p else None,
                "rate_pass_L0": bool(j0["rate"].passed), "rate_pass_L1": bool(j1["rate"].passed),
                "q": ev.q, "q_ref": q_ref,
                "semantic_pass_L0": bool(j0["semantic"].passed), "semantic_pass_L1": bool(j1["semantic"].passed),
                "labse": ev.labse, "d": ev.d, "d_chunks": list(ev.d_chunks) if ev.d_chunks else None, "w_lip": w,
                "mar_mean": mar, "t": ev.t, "s": ev.s, "survived": bool(ev.survived), "first_fail": ev.first_fail,
                "all_fail_reasons": reasons, "selected": ev is res.chosen, "rank": rank_of.get(id(ev)),
                "filled": bool(ev.filled), "status": res.status}, digits))
    return rows


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def to_csv_text(rows: list[dict]) -> str:
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLUMNS)
    for r in rows:
        w.writerow([_cell(r.get(c)) for c in COLUMNS])
    return buf.getvalue()


def to_html_text(rows: list[dict], clip_id: str, header: Optional[dict] = None) -> str:
    head = "".join(f"<th>{html.escape(c)}</th>" for c in COLUMNS)
    body = []
    for r in rows:
        tds = []
        for c in COLUMNS:
            v = r.get(c)
            style = ""
            if c in PASS_COLUMNS and v is False:
                style = ' style="background:#f8b4b4"'
            tds.append(f"<td{style}>{html.escape(_cell(v))}</td>")
        cls = ' class="sel" style="font-weight:bold"' if r.get("selected") else ""
        body.append(f"<tr{cls}>{''.join(tds)}</tr>")
    meta = html.escape(json.dumps(header or {}, ensure_ascii=False))
    return ("<!doctype html>\n<html lang=\"ko\"><head><meta charset=\"utf-8\">"
            f"<title>05_debug {html.escape(clip_id)}</title>"
            "<style>body{font-family:sans-serif;font-size:12px}table{border-collapse:collapse}"
            "td,th{border:1px solid #bbb;padding:2px 6px;white-space:nowrap}th{background:#eee;position:sticky;top:0}"
            "</style></head><body>"
            f"<h3>05_debug clip_id={html.escape(clip_id)}</h3><p>{meta}</p>"
            "<p>빨간 칸 = 탈락, 굵은 행 = 선택된 후보</p>"
            f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></body></html>\n")


def write_debug(rows, out_dir, clip_id: str, header: Optional[dict] = None) -> dict:
    """json, csv(utf-8-sig), html 저장. -> {"json": 경로, "csv": 경로, "html": 경로} (문자열)."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    doc = {"schema": SCHEMA, "clip_id": clip_id, **(header or {}), "columns": COLUMNS, "rows": rows}
    jp, cp, hp = d / "05_debug.json", d / "05_debug.csv", d / "05_debug.html"
    jp.write_bytes((json.dumps(doc, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    cp.write_bytes(to_csv_text(rows).encode("utf-8-sig"))
    hp.write_bytes(to_html_text(rows, clip_id, header).encode("utf-8"))
    return {"json": str(jp), "csv": str(cp), "html": str(hp)}
