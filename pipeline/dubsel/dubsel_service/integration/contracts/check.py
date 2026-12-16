"""계약 검사기.

하위 명령: k01 / k04 / k02 / k05 / kb.  받는 쪽 기준 독립 검사이며 입력단 report 의 결과를 믿지 않고 다시 계산합니다.
- 검사 함수 1개 = 검사 id 1개. 반환 {"id","passed","n_violations","examples"(<=5), 선택 "skipped","advisory"}.
- 'PASS' 같은 고정 문자열을 쓰지 않습니다: passed 는 위반 수에서 계산합니다.
- 종료코드: 0 = 모두 통과(skipped·advisory 제외), 1 = 하나라도 실패, 2 = 입력 파일 없음/읽기 실패.
- 사용: PYTHONUTF8=1 <python> integration/contracts/check.py k01 --clip-dir D
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
H = HERE.parents[1]
if str(H) not in sys.path:
    sys.path.insert(0, str(H))

import soundfile as sf  # noqa: E402
from jsonschema import Draft202012Validator  # noqa: E402

from dubsel.io.schemas import validate_data  # noqa: E402  (불러서만 씀)

KO_RE = re.compile(r'^[가-힣\s.,?!…~·"\'()\-]+$')          # K04-e 정규식
HANGUL_RE = re.compile(r"[가-힣]")                 # K04-f
STYLES = {"HASIPSHO", "HAEYO", "HAE", "HAERA", None}
ENGINE_KEYS = ("name", "model", "version", "uses_llm")
TOL = 1e-9
ATEMPO_LO, ATEMPO_HI = 0.5, 2.0
S_A_LO, S_A_HI = 0.7, 1.6                                   # KB4
L1_LO, L1_HI = 0.75, 1.33                                   # 기술통계용(X7), 판정 아님
# K05-h 상수 대조용 고정 값. 설정 파일(service.yaml)과는 별개.
V03_TTS_PARAMS = {"postprocess_output": False, "pad_duration": 0, "fade_duration": 0.02}
V03_VERIFY = {"max_cer": 0.15, "max_resynth": 2, "max_reparaphrase": 1}
# 배제 대상 구버전 01_asr.json sha256
LEGACY_01_SHA256 = {
    "c6c7dfe9ef9c85b1c2a38c2f6588156adfb5f13d4e2c163e4453868af64bf912": "legacy_01_1",
    "041e2ec39835902122c83de8b476887503dfd97353302816e47fbe6fcc4f6d5e": "legacy_01_2",
    "b3ea000e42165f0a448207ced6718e39da89913cd7904bb64c584ac2988e6c8c": "legacy_01_3",
    "d5ca6a01aa49cb832bdaf2b4348250358ca3f57d38fa299a016ead323e02d39c": "legacy_01_4",
    "62f9fa072e4da21c35377481962029e622dc72f3eae89199fb895f7023a6f0bb": "legacy_01_5",
    "ee86abe0e3699a0e06933665e18b5270f9e586e84353cdfeb4dd0798b46d883d": "legacy_01_6",
    "c76982b7e9e13e9071db3dcd70c0c3d28670efb14b2113ec928c4989e5f8b276": "legacy_01_7",
}


# ------------------------------------------------------------------ 공통
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def load_json(p: Path) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def chk(id_: str, violations: list, *, skipped: Optional[str] = None, advisory: bool = False) -> dict:
    if skipped is not None:
        return {"id": id_, "passed": True, "n_violations": 0, "examples": [skipped], "skipped": True}
    d = {"id": id_, "passed": len(violations) == 0, "n_violations": len(violations),
         "examples": [str(v) for v in violations[:5]]}
    if advisory:
        d["advisory"] = True
    return d


def _segs(doc: Any, key: str = "segments") -> list:
    v = doc.get(key) if isinstance(doc, dict) else None
    return [s for s in v if isinstance(s, dict)] if isinstance(v, list) else []


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def wav_info(p: Path):
    i = sf.info(str(p))
    return i.samplerate, i.channels, i.frames


def schema_errors(data: Any, schema_name: str) -> list[str]:
    sc = load_json(HERE / f"{schema_name}.v1.schema.json")
    v = Draft202012Validator(sc)
    return [f"{'/'.join(str(x) for x in e.absolute_path) or '<root>'}: {e.message[:120]}" for e in v.iter_errors(data)]


def dist(xs: list[float]) -> Optional[dict]:
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"n": len(xs), "min": min(xs), "median": statistics.median(xs), "max": max(xs)}


def _rel(p: Path, base: Path) -> str:
    try:
        return str(p.resolve().relative_to(base.resolve())).replace("\\", "/")
    except ValueError:
        return str(p).replace("\\", "/")


# ------------------------------------------------------------------ K01 (01_asr)
def check_k01(asr_path: Path, media_path: Optional[Path] = None, refs_path: Optional[Path] = None,
              *, reject_legacy_01: bool = False):
    """K01 a~f(+ --reject-legacy-01 시 K01-g). b = I0~I5(독립 재계산), c = I7 + 모노, f = I6(영상 길이)."""
    doc = load_json(asr_path)
    segs = _segs(doc)
    asr_sha = sha256_file(asr_path)
    checks, stats, inputs = [], {}, {str(asr_path): asr_sha}

    # a 스키마
    _, problems = validate_data(doc)
    checks.append(chk("K01-a", problems))

    # vocals_path 상대 경로 경계 선검증 (clip_bound 계산과 K01-c 에서 공유)
    vp_err: list[str] = []
    raw_vp = str(doc.get("vocals_path", "")) if isinstance(doc, dict) else ""
    vp: Path | None = None
    if raw_vp:
        rel_p = Path(raw_vp)
        base_r = asr_path.parent.resolve()
        if rel_p.is_absolute():
            vp_err.append(f"vocals_path 는 상대 경로여야 합니다: {raw_vp}")
        else:
            try:
                cand = (base_r / rel_p).resolve()
            except OSError:
                cand = None
            if cand is None or cand == base_r or not cand.is_relative_to(base_r):
                vp_err.append(f"vocals_path 가 클립 폴더 밖을 가리킵니다: {raw_vp}")
            else:
                vp = cand

    # I3 clamp: 단어 end 가 클립 길이를 넘으면 클립 길이로 자르고 검사하며 stats 에 flag 로 남김(01 원본은 수정하지 않음)
    clip_bound = None
    try:
        if media_path and Path(media_path).is_file():
            _d = load_json(media_path).get("duration_ms")
            clip_bound = _d if _is_int(_d) else None
        if clip_bound is None and vp is not None and vp.is_file():
            _sr, _ch, _fr = wav_info(vp)
            clip_bound = int(round(_fr * 1000 / _sr))
    except Exception:  # noqa: BLE001
        clip_bound = None
    i3_clamped = []

    # b I0~I5
    v = []
    if not segs:
        v.append("I0: 구간 0개")
    seen, prev = set(), None
    for s in segs:
        sid = s.get("seg_id")
        st, en = s.get("start_ms"), s.get("end_ms")
        for k, x in (("start_ms", st), ("end_ms", en)):
            if not _is_int(x) or x < 0:
                v.append(f"I1: {sid}.{k}={x!r}")
        if _is_int(st) and _is_int(en) and en < st:
            v.append(f"I1: {sid} end<start")
        if sid in seen:
            v.append(f"I5: {sid} 중복")
        seen.add(sid)
        if prev is not None and _is_int(st) and _is_int(prev.get("end_ms")) and st < prev["end_ms"]:
            v.append(f"I4: {prev.get('seg_id')}~{sid} 겹침")
        prev = s
        pw = None
        for w in (s.get("words") or []):
            ws, we = w.get("start_ms"), w.get("end_ms")
            for k, x in (("start_ms", ws), ("end_ms", we)):
                if not _is_int(x) or x < 0:
                    v.append(f"I1: {sid} 단어 {w.get('w')!r}.{k}={x!r}")
            if _is_int(ws) and _is_int(we):
                if we < ws or (pw is not None and _is_int(pw.get("start_ms")) and ws < pw["start_ms"]):
                    v.append(f"I2: {sid} 단어 {w.get('w')!r} 순서/길이")
                we_eff = we
                if clip_bound is not None and we > clip_bound:
                    we_eff = clip_bound
                    i3_clamped.append({"seg_id": sid, "w": w.get("w"), "end_ms": we, "clamped_to": clip_bound})
                if _is_int(st) and _is_int(en) and (ws < st or we_eff > en):
                    v.append(f"I3: {sid} 단어 {w.get('w')!r} 구간 밖")
            pw = w
    checks.append(chk("K01-b", v))

    # c vocals 파일: 존재·상대 경로 경계·16 kHz(I7)·모노
    v, vocals_ms = list(vp_err), None
    if vp is None:
        if not v:
            v.append(f"vocals 파일 없음: {doc.get('vocals_path') if isinstance(doc, dict) else None}")
    elif not vp.is_file():
        v.append(f"vocals 파일 없음: {raw_vp}")
    else:
        inputs[str(vp)] = sha256_file(vp)
        try:
            sr, ch, fr = wav_info(vp)
            vocals_ms = int(round(fr * 1000 / sr))
            if sr != 16000:
                v.append(f"표본률 {sr} != 16000")
            if ch != 1:
                v.append(f"채널 {ch} != 1")
        except Exception as e:  # noqa: BLE001
            v.append(f"wav 읽기 실패: {type(e).__name__}")
    checks.append(chk("K01-c", v))

    # media_info / refs (선택 입력)
    media = None
    if media_path and Path(media_path).is_file():
        media = load_json(media_path)
        inputs[str(media_path)] = sha256_file(media_path)
    refs = None
    if refs_path and Path(refs_path).is_file():
        refs = load_json(refs_path)
        inputs[str(refs_path)] = sha256_file(refs_path)

    # d speaker_id ⊆ refs.speaker_map 키
    if refs is None:
        checks.append(chk("K01-d", [], skipped="refs.json 없음"))
    else:
        smap = refs.get("speaker_map") if isinstance(refs, dict) else None
        keys = set(smap) if isinstance(smap, dict) else set()
        miss = sorted({s.get("speaker_id") for s in segs} - keys)
        checks.append(chk("K01-d", [f"speaker_map 에 없음: {m}" for m in miss]))

    # e clip_id
    if media is None:
        checks.append(chk("K01-e", [], skipped="media_info.json 없음"))
    else:
        a, b = doc.get("clip_id"), media.get("clip_id")
        checks.append(chk("K01-e", [] if a == b else [f"01 clip_id={a!r} != media_info={b!r}"]))

    # f 구간 end <= 영상 길이 (I6). media_info 없으면 vocals 길이로 대신하고 stats 에 표시
    if media is not None and _is_int(media.get("duration_ms")):
        bound, src = media["duration_ms"], "media_info.duration_ms"
    elif vocals_ms is not None:
        bound, src = vocals_ms, "proxy:vocals_wav_duration"
    else:
        bound, src = None, None
    if bound is None:
        checks.append(chk("K01-f", [], skipped="길이 기준 없음(media_info·vocals 모두 없음)"))
    else:
        checks.append(chk("K01-f", [f"{s.get('seg_id')}.end_ms={s.get('end_ms')} > {bound}" for s in segs
                                    if _is_int(s.get("end_ms")) and s["end_ms"] > bound]))
    legacy_tag = LEGACY_01_SHA256.get(asr_sha)
    if reject_legacy_01:
        checks.append(chk("K01-g", [f"배제 대상 구버전 01({legacy_tag}): {asr_sha[:12]}"] if legacy_tag else []))
    stats.update({
        "n_segments": len(segs),
        "n_words": sum(len(s.get("words") or []) for s in segs),
        "speakers": sorted({str(s.get("speaker_id")) for s in segs}),
        "n_unaligned_words": sum(1 for s in segs for w in (s.get("words") or []) if w.get("aligned") is False),
        "duration_bound_ms": bound, "duration_source": src,
        "i3_clamped_n": len(i3_clamped), "i3_clamped_words": i3_clamped, "i3_clip_bound_ms": clip_bound,
        "is_legacy_01": legacy_tag is not None, "legacy_01_tag": legacy_tag,
    })
    return doc.get("clip_id", "unknown") if isinstance(doc, dict) else "unknown", checks, stats, inputs


# ------------------------------------------------------------------ K02 (02_video_meta)
def check_k02(asr_path: Path, meta_path: Path):
    asr, meta = load_json(asr_path), load_json(meta_path)
    inputs = {str(asr_path): sha256_file(asr_path), str(meta_path): sha256_file(meta_path)}
    _, problems = validate_data(meta)
    checks = [chk("K02-a", problems)]
    a_ids = [s.get("seg_id") for s in _segs(asr)]
    m_ids = [s.get("seg_id") for s in _segs(meta)]
    v = [f"01 에만 있음: {x}" for x in sorted(set(a_ids) - set(m_ids))] + \
        [f"02 에만 있음: {x}" for x in sorted(set(m_ids) - set(a_ids))]
    checks.append(chk("K02-b", v))
    bounds = {s.get("seg_id"): (s.get("start_ms"), s.get("end_ms")) for s in _segs(asr)}
    v = []
    for s in _segs(meta):
        lo, hi = bounds.get(s.get("seg_id"), (None, None))
        prev = None
        for fr in (s.get("frames") or []):
            t = fr.get("t_ms")
            if not _is_int(t):
                v.append(f"{s.get('seg_id')}: t_ms={t!r}")
                continue
            if _is_int(lo) and _is_int(hi) and not (lo <= t < hi):
                v.append(f"{s.get('seg_id')}: t_ms={t} 가 [{lo},{hi}) 밖")
            if prev is not None and t <= prev:
                v.append(f"{s.get('seg_id')}: t_ms 증가 아님 ({prev}→{t})")
            prev = t
    checks.append(chk("K02-c", v))
    stats = {"n_segments_01": len(a_ids), "n_segments_02": len(m_ids),
             "n_frames": sum(len(s.get("frames") or []) for s in _segs(meta))}
    return asr.get("clip_id", "unknown"), checks, stats, inputs


# ------------------------------------------------------------------ K04 (04_translation, A 반환)
def check_k04(asr_path: Path, tr_path: Path, failed_path: Path, *, reject_legacy_01: bool = False,
              req_path: Optional[Path] = None):
    asr, tr, fl = load_json(asr_path), load_json(tr_path), load_json(failed_path)
    inputs = {str(p): sha256_file(p) for p in (asr_path, tr_path, failed_path)}
    asr_sha = inputs[str(asr_path)]
    items = [i for i in (tr.get("items") or []) if isinstance(i, dict)] if isinstance(tr, dict) else []
    fitems = [i for i in (fl.get("items") or []) if isinstance(i, dict)] if isinstance(fl, dict) else []
    _, problems = validate_data(tr)
    problems = list(problems) + [f"failed: {e}" for e in schema_errors(fl, "translation_failed")]
    checks = [chk("K04-a", problems)]
    cid = asr.get("clip_id")
    checks.append(chk("K04-b", [f"{n} clip_id={d.get('clip_id')!r} != 01 {cid!r}"
                                for n, d in (("04", tr), ("failed", fl)) if d.get("clip_id") != cid]))
    a_ids = {s.get("seg_id") for s in _segs(asr)}
    t_ids = [i.get("seg_id") for i in items]
    v = [f"01 에 없음: {x}" for x in sorted(set(t_ids) - a_ids)]
    v += [f"중복: {x}" for x in sorted({x for x in t_ids if t_ids.count(x) > 1})]
    checks.append(chk("K04-c", v))
    f_ids = {i.get("seg_id") for i in fitems}
    expect = a_ids - set(t_ids)
    v = [f"01−04 인데 failed 에 없음: {x}" for x in sorted(expect - f_ids)] + \
        [f"failed 인데 01−04 아님: {x}" for x in sorted(f_ids - expect)]
    checks.append(chk("K04-d", v))
    v = []
    for i in items:
        t = i.get("text_ko")
        if not isinstance(t, str) or not KO_RE.match(t) or re.search(r"[\n\r\t]", t):
            v.append(f"{i.get('seg_id')}: {str(t)[:30]!r}")
    checks.append(chk("K04-e", v))
    checks.append(chk("K04-f", [f"{i.get('seg_id')}: 한글 음절 0" for i in items
                                if not (isinstance(i.get("text_ko"), str) and HANGUL_RE.search(i["text_ko"]))]))
    checks.append(chk("K04-g", [f"{i.get('seg_id')}: style={i.get('style')!r}" for i in items
                                if i.get("style") not in STYLES]))
    eng = tr.get("engine") if isinstance(tr, dict) else None
    v = [] if isinstance(eng, dict) and all(k in eng for k in ENGINE_KEYS) else [f"engine 누락/불완전: {eng!r}"]
    checks.append(chk("K04-h", v))
    legacy_tag = LEGACY_01_SHA256.get(asr_sha)
    if reject_legacy_01:
        checks.append(chk("K04-i", [f"배제 대상 구버전 01({legacy_tag}): {asr_sha[:12]}"] if legacy_tag else []))
    src_match = None
    if req_path is not None and Path(req_path).is_file():
        req = load_json(req_path)
        inputs[str(req_path)] = sha256_file(Path(req_path))
        want_sha = req.get("source_01_sha256") if isinstance(req, dict) else None
        if isinstance(want_sha, str) and want_sha:
            src_match = (want_sha == asr_sha)
            checks.append(chk("K04-src01", [] if src_match else [f"source_01_sha256={want_sha[:12]} != 현재 01 {asr_sha[:12]}"]))
    n_ko = sum(len(HANGUL_RE.findall(i.get("text_ko") or "")) for i in items)
    stats = {"n_segments_01": len(a_ids), "n_translated": len(items), "n_failed": len(fitems),
             "missing_ratio": (len(a_ids) - len(set(t_ids) & a_ids)) / len(a_ids) if a_ids else None,
             "hangul_syllables_total": n_ko,
             "en_words_total": sum(len(s.get("words") or []) for s in _segs(asr)),
             "is_legacy_01": legacy_tag is not None, "legacy_01_tag": legacy_tag,
             "source_01_sha256_match": src_match}
    return cid or "unknown", checks, stats, inputs


# ------------------------------------------------------------------ K05 (05_script_final)
def check_k05(script_path: Path, analysis_path: Path, refs_path: Path, cfg):
    sc, an, refs = load_json(script_path), load_json(analysis_path), load_json(refs_path)
    inputs = {str(p): sha256_file(p) for p in (script_path, analysis_path, refs_path)}
    _, problems = validate_data(sc)
    checks = [chk("K05-a", problems)]
    checks.append(chk("K05-b", [] if sc.get("mock") is False else [f"mock={sc.get('mock')!r}"]))
    checks.append(chk("K05-c", [] if sc.get("calibration_source") == "tts_omnivoice"
                      else [f"calibration_source={sc.get('calibration_source')!r}"]))
    s_ids = {s.get("seg_id") for s in _segs(sc)} | {s.get("seg_id") for s in _segs(sc, "skipped")}
    a_ids = {s.get("seg_id") for s in _segs(an)} | {s.get("seg_id") for s in _segs(an, "skipped")}
    checks.append(chk("K05-d", [f"05 에만: {x}" for x in sorted(s_ids - a_ids)] +
                      [f"03 에만: {x}" for x in sorted(a_ids - s_ids)]))
    smap = refs.get("speaker_map") if isinstance(refs, dict) else None
    keys = set(smap) if isinstance(smap, dict) else set()
    checks.append(chk("K05-e", [f"speaker_map 에 없음: {x}" for x in sorted({s.get("speaker_id") for s in _segs(sc)} - keys)]))
    v, g = [], []
    for s in _segs(sc):
        for c in (s.get("chunks") or []):
            t = c.get("text")
            if not isinstance(t, str) or not KO_RE.match(t) or re.search(r"[\n\r\t]", t):
                v.append(f"{s.get('seg_id')}#{c.get('idx')}: {str(t)[:30]!r}")
            if not (_is_num(c.get("target_ms")) and c["target_ms"] > 0):
                g.append(f"{s.get('seg_id')}#{c.get('idx')}: target_ms={c.get('target_ms')!r}")
    checks.append(chk("K05-f", v))
    checks.append(chk("K05-g", g))
    # K05-h: 설정값 그대로 실렸는가. 기대값은 service.yaml(cfg)에서 읽습니다.
    exp_tts = {"postprocess_output": cfg.tts_params.postprocess_output, "pad_duration": cfg.tts_params.pad_duration,
               "fade_duration": cfg.tts_params.fade_duration}
    exp_ver = {"rho_bounds": [float(cfg.p3.bounds.L0[0]), float(cfg.p3.bounds.L0[1])], "max_cer": cfg.verify.max_cer,
               "max_resynth": cfg.verify.max_resynth, "max_reparaphrase": cfg.verify.max_reparaphrase}
    v = []
    for s in _segs(sc):
        why = []
        tp, vf = s.get("tts_params"), s.get("verify")
        if tp != exp_tts:
            why.append(f"tts_params={tp} != service.yaml {exp_tts}")
        if vf != exp_ver:
            why.append(f"verify={vf} != service.yaml {exp_ver}")
        # 상수 대조: 설정 파일이 고정 상수에서 벗어나도 통과하지 않도록 고정 상수와도 비교(False == 0 이라 bool 은 엄격히)
        if not (isinstance(tp, dict) and tp.get("postprocess_output") is False
                and tp.get("pad_duration") == V03_TTS_PARAMS["pad_duration"]
                and tp.get("fade_duration") == V03_TTS_PARAMS["fade_duration"]):
            why.append(f"tts_params={tp} != 고정 상수 {V03_TTS_PARAMS}")
        if not (isinstance(vf, dict) and all(vf.get(k) == x for k, x in V03_VERIFY.items())):
            why.append(f"verify={vf} 이 고정 상수 {V03_VERIFY} 와 다름")
        if why:
            v.append(f"{s.get('seg_id')}: " + " | ".join(why))
    checks.append(chk("K05-h", v))
    all_chunks = [c for s in _segs(sc) for c in (s.get("chunks") or []) if isinstance(c, dict)]
    rhos_tts = [float(c["rho_tts"]) for c in all_chunks if _is_num(c.get("rho_tts"))]
    rho_tts_outside_07_16_n = sum(1 for r in rhos_tts if r < S_A_LO - TOL or r > S_A_HI + TOL)
    ko_lt6_syl_n = sum(1 for c in all_chunks if len(HANGUL_RE.findall(c.get("text") or "")) < 6)
    ko_lt6_syl_seg_n = sum(1 for s in _segs(sc) if len(HANGUL_RE.findall(s.get("text_ko") or "")) < 6)
    stats = {"status": _count(s.get("status") for s in _segs(sc)),
             "fallback_level": _count(s.get("fallback_level") for s in _segs(sc)),
             "skipped_reason": _count(s.get("reason") for s in _segs(sc, "skipped")),
             "n_segments": len(_segs(sc)), "n_skipped": len(_segs(sc, "skipped")),
             "n_chunks": len(all_chunks), "rho_tts": dist(rhos_tts),
             "rho_tts_outside_07_16_n": rho_tts_outside_07_16_n,
             "ko_lt6_syl_n": ko_lt6_syl_n, "ko_lt6_syl_seg_n": ko_lt6_syl_seg_n,
             "config_hash": sc.get("config_hash"), "mock": sc.get("mock"), "expected_tts_params": exp_tts,
             "expected_verify": exp_ver}
    return sc.get("clip_id", "unknown"), checks, stats, inputs


def _count(it) -> dict:
    d: dict = {}
    for x in it:
        d[str(x)] = d.get(str(x), 0) + 1
    return d


# ------------------------------------------------------------------ KB (B 반환)
def _ffmpeg_env() -> dict:
    import os
    env = dict(os.environ)
    for k in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "LANGSMITH_API_KEY",
              "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        env.pop(k, None)
    return env


def _ffmpeg_video_md5(p: Path) -> str:
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(p), "-map", "0:v", "-c", "copy", "-f", "md5", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, env=_ffmpeg_env())
    m = re.search(r"MD5=([0-9a-fA-F]{32})", r.stdout)
    if r.returncode != 0 or not m:
        raise RuntimeError(r.stderr.strip()[:200] or "md5 없음")
    return m.group(1).lower()


def _true_peak_db(p: Path) -> float:
    r = subprocess.run(["ffmpeg", "-nostdin", "-nostats", "-i", str(p), "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, env=_ffmpeg_env())
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[:200] or f"ffmpeg 종료코드 {r.returncode}")
    m = re.findall(r"Peak:\s+(-?[\d.]+|-inf)\s+dBFS", r.stderr)
    if not m:
        raise RuntimeError("true peak 파싱 실패")
    return float(m[-1])


def _audio_stream_ms(p: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=duration",
                        "-of", "default=nw=1:nk=1", str(p)], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=60, env=_ffmpeg_env())
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[:200] or f"ffprobe 종료코드 {r.returncode}")
    val = float(r.stdout.strip())
    if not math.isfinite(val):
        raise RuntimeError(f"비정상 오디오 길이: {r.stdout.strip()!r}")
    return val * 1000.0


def check_kb(render_log_path: Path, remix_path: Optional[Path], script_path: Optional[Path], media_path: Path,
             dub_dir: Path, mix_wav: Path, out_mp4: Path, source_video: Optional[Path], kind: str = "service"):
    if kind not in ("service", "eval"):
        raise ValueError("kind 는 service|eval")
    rl = load_json(render_log_path)
    inputs = {str(render_log_path): sha256_file(render_log_path), str(media_path): sha256_file(media_path)}
    media = load_json(media_path)
    items = [i for i in (rl.get("items") or []) if isinstance(i, dict)] if isinstance(rl, dict) else []
    sc = None
    if kind == "service":
        sc = load_json(script_path)
        inputs[str(script_path)] = sha256_file(script_path)
    remix = None
    if remix_path and Path(remix_path).is_file():
        remix = load_json(remix_path)
        inputs[str(remix_path)] = sha256_file(remix_path)
    nonsil = [i for i in items if i.get("source") != "silent"]

    # KB1
    v = [f"render_log {e}" for e in schema_errors(rl, "render_log")]
    if remix is None:
        v.append("remix_report 없음")
    else:
        v += [f"remix_report {e}" for e in schema_errors(remix, "remix_report")]
    checks = [chk("KB1", v)]
    # KB2
    if kind == "service":
        got, want = rl.get("input_05_sha256"), inputs[str(script_path)]
        checks.append(chk("KB2", [] if got == want else [f"input_05_sha256={got!r} != 실제 {want[:8]}"]))
    else:
        checks.append(chk("KB2", [], skipped="서비스 외 렌더는 05 를 입력으로 쓰지 않음"))
    # KB3
    if kind == "service":
        n05 = sum(len(s.get("chunks") or []) for s in _segs(sc))
        checks.append(chk("KB3", [] if len(items) == n05 else [f"items {len(items)} != 05 chunk 합 {n05}"]))
    else:
        checks.append(chk("KB3", [], skipped="서비스 외 렌더는 05 chunk 와 비교하지 않음"))
    # KB4 (0.7 <= s_tts × a <= 1.6)
    v = []
    for i in nonsil:
        s, a = i.get("s_tts"), i.get("a")
        if not (_is_num(s) and _is_num(a)):
            v.append(f"{i.get('seg_id')}#{i.get('idx')}: s_tts={s!r}, a={a!r}")
            continue
        p = s * a
        if p < S_A_LO - TOL or p > S_A_HI + TOL:
            v.append(f"{i.get('seg_id')}#{i.get('idx')}: s_tts×a={p:.6f}")
    checks.append(chk("KB4", v))
    # KB5 화자 트랙 안 겹침
    v, by = [], {}
    for i in nonsil:
        if _is_int(i.get("placed_ms")) and _is_int(i.get("stretched_ms")):
            by.setdefault(i.get("speaker_id"), []).append((i["placed_ms"], i["placed_ms"] + i["stretched_ms"], i))
    for spk, lst in by.items():
        lst.sort(key=lambda t: t[0])
        for (s0, e0, a0), (s1, e1, a1) in zip(lst, lst[1:]):
            if s1 < e0:
                v.append(f"{spk}: {a0.get('seg_id')}#{a0.get('idx')} 와 {a1.get('seg_id')}#{a1.get('idx')} 겹침 ({e0}>{s1})")
    checks.append(chk("KB5", v))
    # KB6 (advisory=True: 종료코드를 막지 않음)
    n_sil = len(items) - len(nonsil)
    ratio = n_sil / len(items) if items else 0.0
    checks.append(chk("KB6", [] if ratio <= 0.10 else [f"silent 비율 {ratio:.3f} > 0.10 (참고)"], advisory=True))
    # KB7 표본 수
    dur_ms = media.get("duration_ms") if isinstance(media, dict) else None
    v = []
    if not (_is_int(dur_ms) and dur_ms > 0):
        v.append(f"media_info.duration_ms 누락/비정상: {dur_ms!r}")
    else:
        exp = dur_ms * 48
        targets = [Path(dub_dir) / "dub_vocals_48k.wav"] + sorted((Path(dub_dir) / "tracks").glob("*.wav"))
        for t in targets:
            if not t.is_file():
                v.append(f"파일 없음: {t.name}")
                continue
            inputs[str(t)] = sha256_file(t)
            sr, _, fr = wav_info(t)
            if sr != 48000 or abs(fr - exp) > 1:
                v.append(f"{t.name}: sr={sr}, 표본 {fr} (기대 {exp}±1)")
        if not (Path(dub_dir) / "tracks").is_dir():
            v.append("tracks/ 폴더 없음")
    checks.append(chk("KB7", v))
    # KB8 영상 스트림 md5 (보고값 + 다시 계산)
    v = []
    try:
        if remix is None or source_video is None or not Path(source_video).is_file() or not Path(out_mp4).is_file():
            v.append("remix_report/source/output.mp4 중 없음")
        else:
            rin, rout = _ffmpeg_video_md5(Path(source_video)), _ffmpeg_video_md5(Path(out_mp4))
            if remix.get("video_stream_md5_in") != remix.get("video_stream_md5_out"):
                v.append("보고된 md5 in != out")
            if str(remix.get("video_stream_md5_in", "")).lower() != rin:
                v.append(f"보고 md5_in != 재계산 {rin[:8]}")
            if str(remix.get("video_stream_md5_out", "")).lower() != rout:
                v.append(f"보고 md5_out != 재계산 {rout[:8]}")
            if rin != rout:
                v.append("재계산 md5 in != out")
    except Exception as e:  # noqa: BLE001
        v.append(f"md5 계산 실패: {e}")
    checks.append(chk("KB8", v))
    # KB9 (advisory: 실패해도 종료코드에 반영하지 않음)
    v, a_ms = [], None
    try:
        a_ms = _audio_stream_ms(Path(out_mp4))
        if not (_is_int(dur_ms) and dur_ms > 0):
            v.append(f"media_info.duration_ms 누락/비정상: {dur_ms!r}")
        elif abs(a_ms - dur_ms) > 21:
            v.append(f"output.mp4 오디오 {a_ms:.1f} ms, duration_ms {dur_ms} (차 {abs(a_ms - dur_ms):.1f} > 21)")
    except Exception as e:  # noqa: BLE001
        v.append(f"길이 측정 실패: {e}")
    checks.append(chk("KB9", v, advisory=True))
    # KB10
    v, tp = [], None
    try:
        tp = _true_peak_db(Path(mix_wav))
        if tp > -1.0 + TOL:
            v.append(f"진피크 {tp} dBTP > -1.0")
    except Exception as e:  # noqa: BLE001
        v.append(f"측정 실패: {e}")
    checks.append(chk("KB10", v))
    # KB11
    want = "ref_clone" if kind == "service" else "instruct"
    checks.append(chk("KB11", [] if rl.get("voice_mode") == want else [f"voice_mode={rl.get('voice_mode')!r} (기대 {want})"]))
    # KB12
    v = []
    for i in nonsil:
        ch, a = i.get("atempo_chain"), i.get("a")
        if not isinstance(ch, list) or not _is_num(a):
            v.append(f"{i.get('seg_id')}#{i.get('idx')}: atempo_chain/a 없음")
            continue
        bad = [x for x in ch if not (_is_num(x) and ATEMPO_LO - TOL <= x <= ATEMPO_HI + TOL)]
        prod = math.prod(ch) if (ch and not bad) else (1.0 if not bad else float("nan"))
        if bad or not math.isfinite(prod) or abs(prod - a) > TOL:
            v.append(f"{i.get('seg_id')}#{i.get('idx')}: chain={ch} 곱={prod} a={a}")
    checks.append(chk("KB12", v))
    # KB13 n_resynth <= verify.max_resynth(05)
    if kind == "service":
        mx = {s.get("seg_id"): (s.get("verify") or {}).get("max_resynth") for s in _segs(sc)}
        v = [f"{i.get('seg_id')}#{i.get('idx')}: n_resynth={i.get('n_resynth')} > {mx.get(i.get('seg_id'))}"
             for i in items
             if not (_is_int(i.get("n_resynth")) and _is_int(mx.get(i.get("seg_id"))) and i["n_resynth"] <= mx[i.get("seg_id")])]
        checks.append(chk("KB13", v))
    else:
        checks.append(chk("KB13", [], skipped="서비스 외 렌더는 CER 검증 안 함"))
    # KB14
    if kind == "service":
        applied = rl.get("tts_params_applied")
        v = [f"{s.get('seg_id')}: tts_params={s.get('tts_params')} != applied {applied}" for s in _segs(sc)
             if s.get("tts_params") != applied]
        if applied is None:
            v.append("서비스 렌더인데 tts_params_applied 가 null")
    else:
        v = [] if rl.get("tts_params_applied") is None else [f"서비스 외 렌더인데 tts_params_applied={rl.get('tts_params_applied')}"]
    checks.append(chk("KB14", v))

    # 기술통계 (판정 없음)
    a_vals = [i["a"] for i in nonsil if _is_num(i.get("a"))]
    prods = [i["s_tts"] * i["a"] for i in nonsil if _is_num(i.get("a")) and _is_num(i.get("s_tts"))]
    cers = [i.get("cer") for i in items if _is_num(i.get("cer"))]
    stats = {
        "kind": kind, "n_items": len(items), "silent_ratio": ratio,
        "a": dist(a_vals), "a_clamped_ratio": _ratio([i.get("a_clamped") is True for i in nonsil]),
        "a_gt_2_ratio": _ratio([x > 2 for x in a_vals]),
        "push_ms": dist([i.get("push_ms") for i in nonsil if _is_num(i.get("push_ms"))]),
        "s_tts_x_a_outside_L1_ratio": _ratio([not (L1_LO <= p <= L1_HI) for p in prods]),
        "cer": dist(cers), "cer_fail_ratio": _ratio([i.get("cer_fail") is True for i in items]),
        "n_resynth": dist([i.get("n_resynth") for i in items if _is_num(i.get("n_resynth"))]),
        "needs_reparaphrase_n": len(rl.get("needs_reparaphrase") or []),
        "lufs_dub_after_minus_orig": (remix["lufs_dub_after"] - remix["lufs_orig_vocals"]) if remix and
        _is_num(remix.get("lufs_dub_after")) and _is_num(remix.get("lufs_orig_vocals")) else None,
        "recomputed_true_peak_dbtp": tp if (tp is not None and math.isfinite(tp)) else None, "output_audio_ms": a_ms,
        "note": "CER 0.15·silent 0.10 은 참고 기준: 합격·불합격 표현 금지",
    }
    return rl.get("clip_id", "unknown"), checks, stats, inputs


def _ratio(flags: list[bool]) -> Optional[float]:
    return sum(1 for f in flags if f) / len(flags) if flags else None


# ------------------------------------------------------------------ 보고서
def build_report(clip_id, check_set, checks, stats, inputs, base: Path, created_at: Optional[str] = None) -> dict:
    rep = {"schema": "pstts.contract_report.v1", "clip_id": clip_id or "unknown", "check_set": check_set,
           "created_at": created_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "inputs": {_rel(Path(k), base): v for k, v in inputs.items()}, "checks": checks, "stats": stats}
    errs = schema_errors(rep, "contract_report")
    if errs:
        raise RuntimeError("contract_report 가 자기 스키마를 위반: " + "; ".join(errs[:3]))
    return rep


def exit_code(checks: list[dict]) -> int:
    return 1 if any((not c["passed"]) and not c.get("skipped") and not c.get("advisory") for c in checks) else 0


# ------------------------------------------------------------------ CLI
def _p(a: Optional[str], default: Path) -> Path:
    return Path(a) if a else default


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="계약 검사기")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("k01", "k04", "k02", "k05", "kb"):
        sp = sub.add_parser(name)
        sp.add_argument("--clip-dir", required=True)
        sp.add_argument("--out", default=None, help="보고서 경로(기본: <clip-dir>/contract_report_<이름>.json)")
        sp.add_argument("--fixed-time", default=None)
        sp.add_argument("--run-dir", default=None)
        sp.add_argument("--log-level", default="INFO")
        sp.add_argument("--run-tag", default="")
        if name in ("k01", "k04"):
            sp.add_argument("--reject-legacy-01", action="store_true", help="구버전(df2·수기 수정) 01_asr.json 거부")
        if name == "k05":
            sp.add_argument("--config", default=str(H / "integration" / "config" / "service.yaml"))
        if name == "kb":
            sp.add_argument("--kind", choices=["service", "eval"], default="service")
    args = ap.parse_args(argv)
    D = Path(args.clip_dir)

    from dubsel.common.cli_common import open_run
    with open_run(args, f"contracts_{args.cmd}"):
        try:
            if args.cmd == "k01":
                r = check_k01(D / "01_asr.json", D / "media_info.json", D / "refs.json",
                              reject_legacy_01=args.reject_legacy_01)
            elif args.cmd == "k02":
                r = check_k02(D / "01_asr.json", D / "02_video_meta.json")
            elif args.cmd == "k04":
                r = check_k04(D / "01_asr.json", D / "a_return" / "04_translation.json",
                              D / "a_return" / "04_translation_failed.json",
                              reject_legacy_01=args.reject_legacy_01,
                              req_path=D / "handoff_A" / "translate_request.json")
            elif args.cmd == "k05":
                from dubsel.common.config import load_config
                r = check_k05(D / "dubsel" / "05_script_final.json", D / "dubsel" / "03_analysis.json",
                              D / "refs.json", load_config(Path(args.config)))
            else:
                hb = D / "handoff_B"
                media = hb / "media_info.json" if (hb / "media_info.json").is_file() else D / "media_info.json"
                srcs = sorted((hb / "video").glob("source.*")) if (hb / "video").is_dir() else []
                r = check_kb(D / "b_return" / "dub" / "render_log.json", D / "b_return" / "out" / "remix_report.json",
                             hb / "05_script_final.json", media, D / "b_return" / "dub",
                             D / "b_return" / "out" / "dub_mix_48k.wav", D / "b_return" / "out" / "output.mp4",
                             srcs[0] if srcs else None, args.kind)
        except (FileNotFoundError, json.JSONDecodeError, OSError) as e:
            print(f"[입력 오류] {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        clip_id, checks, stats, inputs = r
        rep = build_report(clip_id, args.cmd.upper(), checks, stats, inputs, D, args.fixed_time)
        import os
        out = _p(args.out, D / f"contract_report_{args.cmd.upper()}.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(rep, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            os.replace(tmp, out)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        for c in checks:
            tag = "SKIP" if c.get("skipped") else ("ok" if c["passed"] else ("WARN" if c.get("advisory") else "FAIL"))
            print(f"{c['id']:8s} {tag:5s} 위반 {c['n_violations']}" + (f"  {c['examples'][0]}" if c["examples"] and tag != "ok" else ""))
        print(f"보고서: {out}")
        return exit_code(checks)


if __name__ == "__main__":
    sys.exit(main())
