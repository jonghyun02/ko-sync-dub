"""C2 실행: 03 + 04 (+ calibration) -> work/c2_candidates.json.

판정·점수는 하지 않습니다. 세그먼트마다 1-best(cand_id 0) + LLM 후보(1~n)를 만들어 검증·캐시합니다.
"""
from __future__ import annotations

import json
import logging
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from ..common import errors
from ..common.config import get_default_config, repo_root
from ..common.runlog import current_run
from ..common.types import Candidate, SegmentContext
from ..io.adapters import load_analysis, load_calibration_file, load_translation
from ..units.g2p import make_g2p
from .cache import LLMCache
from .llm_port import LLMFatalError, LLMPort, LLMTransientError, make_llm
from .prompt import FORMAT_RETRY_ADD, PROMPT_VERSION, build_prompt, build_reprompt
from .target import provisional_calibration, target_range
from .validator import FORMAT_ERROR, parse_raw, validate

log = logging.getLogger(__name__)

SCHEMA = "pstts.c2_candidates.v1"
TRANSIENT = (LLMTransientError, TimeoutError, ConnectionError)


@dataclass
class C2Result:
    seg_id: str
    round: int = 0
    candidates: list = field(default_factory=list)      # list[Candidate]
    dropped: list = field(default_factory=list)         # [{"text", "reason"}]
    warnings: list = field(default_factory=list)
    cache_key: str = ""
    target_range: tuple = (0, 0)
    prompt_version: str = PROMPT_VERSION
    model: Optional[str] = None
    raw_responses: list = field(default_factory=list)   # [(파일 꼬리표, 원문 응답)]
    usage: list = field(default_factory=list)           # 호출마다 토큰 수 등
    llm_calls: int = 0
    cache_hits: int = 0


@dataclass
class C2Runtime:
    cfg: object
    llm: LLMPort
    cache: Optional[LLMCache] = None
    sleep: Callable[[float], None] = time.sleep


_RUNTIME: Optional[C2Runtime] = None


def set_runtime(cfg, llm: LLMPort, cache: Optional[LLMCache] = None,
                sleep: Callable[[float], None] = time.sleep) -> C2Runtime:
    """paraphrase_segment 가 쓸 기본 설정·LLM·캐시를 지정합니다(8·9단계 통합에서 한 번 호출)."""
    global _RUNTIME
    _RUNTIME = C2Runtime(cfg, llm, cache, sleep)
    return _RUNTIME


def default_cache(cfg) -> LLMCache:
    d = Path(cfg.c2.cache_dir)
    if not d.is_absolute():
        d = repo_root() / d
    return LLMCache(d / "llm_cache.sqlite")


def _warn(rc, code: str, msg: str = "", **data) -> None:
    if rc is not None:
        rc.warn(code, msg, **data)
    else:
        log.warning("%s %s", code, msg)


def _add_warn(result: C2Result, code: str) -> None:
    if code not in result.warnings:
        result.warnings.append(code)


def _call_with_backoff(llm: LLMPort, prompt: str, cfg, sleep, rc):
    """지수 백오프(대기 = backoff_base_s × 2^i, backoff_retries 회). 모두 실패하면 마지막 예외를 던집니다."""
    retries = int(cfg.c2.backoff_retries)
    base = float(cfg.c2.backoff_base_s)
    for i in range(retries + 1):
        try:
            return llm.generate(prompt, temperature=float(cfg.c2.temperature), seed=int(cfg.c2.seed))
        except TRANSIENT as e:
            if i >= retries:
                raise
            wait = base * (2 ** i)
            _warn(rc, "LLM_RETRY", f"일시 오류({type(e).__name__}: {str(e)[:100]}) {wait:g}초 후 재시도 {i + 1}/{retries}")
            sleep(wait)
    raise AssertionError("도달 불가")  # pragma: no cover


def paraphrase_segment(ctx: SegmentContext, round: int = 0, feedback=None, *, cfg=None,  # noqa: A002
                       llm: Optional[LLMPort] = None, cache: Optional[LLMCache] = None,
                       sleep: Optional[Callable[[float], None]] = None) -> C2Result:
    """세그먼트 하나의 후보를 생성·검증·캐시. 폴백 단계가 재의역에 호출합니다(round=1, feedback=(chunk_texts, Δs)).

    cfg·llm·cache·sleep 을 생략하면 set_runtime 으로 지정한 값, 그것도 없으면 기본 설정·Real LLM·파일 캐시를 씁니다.
    round 0: cand_id 0 = 1-best, 1~n = LLM. round >= 1: cand_id 는 n+1 부터(1-best 는 다시 넣지 않습니다).
    """
    rt = _RUNTIME
    if cfg is None:
        cfg = rt.cfg if rt else get_default_config()
    if llm is None:
        llm = rt.llm if rt else make_llm(cfg)
    if cache is None and rt is not None and rt.llm is llm:
        cache = rt.cache
    if sleep is None:
        sleep = rt.sleep if rt else time.sleep
    rc = current_run()

    if cfg.c2.prompt_version != PROMPT_VERSION:
        raise ValueError(f"c2.prompt_version={cfg.c2.prompt_version!r} 은(는) 구현된 프롬프트 {PROMPT_VERSION!r} 와 다름")
    if round >= 1 and feedback is None:
        raise ValueError("재의역(round >= 1)에는 feedback 이 필요하다")

    seg_id = ctx.analysis.seg_id
    one_best = ctx.translation.one_best
    n_cand = int(cfg.c2.n_candidates)
    temperature, seed = float(cfg.c2.temperature), int(cfg.c2.seed)
    res = C2Result(seg_id=seg_id, round=round, target_range=tuple(ctx.target_range),
                   prompt_version=PROMPT_VERSION, model=getattr(llm, "model", None))
    base_prompt = build_reprompt(ctx, feedback, n_cand) if round >= 1 else build_prompt(ctx, n_cand)
    include_one_best = round == 0

    item_cm = rc.item(seg_id=seg_id) if rc is not None else nullcontext()
    with item_cm:
        llm.bind(seg_id, round)
        raw: Optional[str] = None
        failed = False
        n_format_tries = int(cfg.c2.format_retries) + 1
        for attempt in range(n_format_tries):
            if attempt == 0:
                prompt = base_prompt
            else:
                prompt = base_prompt + FORMAT_RETRY_ADD + (f" (재요청 {attempt})" if attempt > 1 else "")
            key = LLMCache.make_key(llm.provider, getattr(llm, "model", ""), PROMPT_VERSION, prompt, temperature, seed)
            cached = cache.get(key) if cache is not None else None
            if cached is not None:
                raw = cached
                res.cache_hits += 1
                if rc is not None:
                    rc.info("LLM 캐시 적중 key=%s", key[:12])
            else:
                try:
                    raw = _call_with_backoff(llm, prompt, cfg, sleep, rc)
                except (LLMTransientError, LLMFatalError, TimeoutError, ConnectionError) as e:
                    failed = True
                    _add_warn(res, errors.LLM_FAILED)
                    _warn(rc, errors.LLM_FAILED, f"LLM 호출 실패: {type(e).__name__}: {str(e)[:200]}", seg_id=seg_id)
                    break
                res.llm_calls += 1
                if cache is not None:
                    cache.put(key, raw)
            res.cache_key = key
            suffix = "" if attempt == 0 else f"_fmt{attempt}"
            res.raw_responses.append((suffix, raw))
            if parse_raw(raw) is not None:
                break
            _warn(rc, FORMAT_ERROR, f"JSON 형식 오류({attempt + 1}/{n_format_tries}) 응답 앞 80자: {raw[:80]!r}",
                  seg_id=seg_id)

        for w in llm.drain_warnings():
            _add_warn(res, w)
            _warn(rc, w, "LLM 어댑터 경고", seg_id=seg_id)
        for u in llm.drain_usage():
            res.usage.append(dict(u, seg_id=seg_id, round=round))
            if rc is not None:
                rc.info("LLM 토큰 입력=%s 출력=%s", u.get("input_tokens"), u.get("output_tokens"))

        if failed or raw is None:
            res.candidates = [Candidate(0, " ".join(one_best.split()), "one_best", 0)] if include_one_best else []
            return res

        cands, dropped, warns = validate(
            raw, one_best, cfg, start_id=(n_cand + 1 if round >= 1 else 1),
            origin="reparaphrase" if round >= 1 else "llm", round=round, include_one_best=include_one_best)
        res.candidates, res.dropped = cands, dropped
        for w in warns:
            _add_warn(res, w)
            _warn(rc, w, f"seg {seg_id} 후보 검증 경고", seg_id=seg_id)
        for d in dropped:
            if rc is not None:
                rc.info("후보 제외 %s: %s", d["reason"], d["text"][:60])
    return res


# ---------------------------------------------------------------- 클립 전체 실행
def _item_json(r: C2Result) -> dict:
    return {
        "seg_id": r.seg_id, "round": r.round, "prompt_version": r.prompt_version, "model": r.model,
        "target_range": [int(r.target_range[0]), int(r.target_range[1])],
        "candidates": [{"cand_id": c.cand_id, "text": c.text, "origin": c.origin} for c in r.candidates],
        "dropped": [{"text": d["text"], "reason": d["reason"]} for d in r.dropped],
        "cache_key": r.cache_key, "warnings": list(r.warnings),
    }


def run_paraphrase(analysis_path, translation_path, calibration_path, out_path, cfg, llm=None, *,
                   g2p=None, mock_g2p: bool = False, cache: Optional[LLMCache] = None,
                   sleep: Optional[Callable[[float], None]] = None) -> dict:
    """클립 전체 C2 실행. -> {"out_path", "n_items", "n_skipped", "skipped", "stats"...}.

    RunContext 안에서 부르면 stage·item·산출물(outputs/)이 기록됩니다.
    """
    rc = current_run()
    out_path = Path(out_path)
    clip_id, _, segs = load_analysis(analysis_path)
    translations = load_translation(translation_path)
    calib = load_calibration_file(calibration_path, cfg) if calibration_path else None
    if llm is None:
        llm = make_llm(cfg)
    if cache is None:
        cache = LLMCache(":memory:") if llm.is_mock else default_cache(cfg)
    if g2p is None:
        g2p = make_g2p(cfg, mock=mock_g2p)
    for w in getattr(g2p, "warnings", []):
        _warn(rc, w, "G2P 경고")
    sleep_fn = sleep or time.sleep

    stage = (lambda name, n=None: rc.stage(name, n)) if rc is not None else (lambda name, n=None: nullcontext())
    skipped: list[dict] = []
    contexts: list[SegmentContext] = []
    with stage("c2.context", len(segs)):
        for seg in segs:
            item_cm = rc.item(seg_id=seg.seg_id, catch=True, text_en=seg.text_en) if rc is not None else nullcontext()
            with item_cm as it:
                tr = translations.get(seg.seg_id)
                if tr is None:
                    _warn(rc, errors.NO_TRANSLATION, f"seg {seg.seg_id}: 04 번역이 없어 건너뜀", seg_id=seg.seg_id)
                    skipped.append({"seg_id": seg.seg_id, "reason": errors.NO_TRANSLATION})
                    continue
                lo, hi, n_star, p_bar, tau = target_range(seg, tr.one_best, calib, g2p, cfg)
                ccal = calib if calib is not None else provisional_calibration(cfg)
                contexts.append(SegmentContext(analysis=seg, translation=tr, w_lip=[], tau=tau, calib=ccal,
                                               target_range=(lo, hi), target_style=tr.style, p_bar=p_bar))
            if it is not None and getattr(it, "failed", False):
                skipped.append({"seg_id": seg.seg_id, "reason": f"ERROR:{type(it.error).__name__}"})

    results: list[C2Result] = []
    with stage("c2.paraphrase", len(contexts)):
        for ctx in contexts:
            sid = ctx.analysis.seg_id
            item_cm = rc.item(seg_id=sid, catch=True) if rc is not None else nullcontext()
            with item_cm as it:
                results.append(paraphrase_segment(ctx, 0, None, cfg=cfg, llm=llm, cache=cache, sleep=sleep_fn))
            if it is not None and getattr(it, "failed", False):
                skipped.append({"seg_id": sid, "reason": f"ERROR:{type(it.error).__name__}"})

    doc = {"schema": SCHEMA, "clip_id": clip_id}
    if llm.is_mock or getattr(g2p, "is_mock", False):
        doc["mock"] = True
    doc["items"] = [_item_json(r) for r in results]
    if skipped:
        doc["skipped"] = skipped
    usage = [u for r in results for u in r.usage]

    with stage("c2.write", len(results)):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(doc, ensure_ascii=False, indent=2) + "\n"
        out_path.write_text(text, encoding="utf-8", newline="\n")
        raw_dir = out_path.parent / "c2_raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        for r in results:
            for suffix, raw in r.raw_responses:
                name = f"{r.seg_id}_r{r.round}{suffix}.txt"
                (raw_dir / name).write_text(raw, encoding="utf-8", newline="\n")
                if rc is not None:
                    rc.write_output(f"c2_raw/{name}", raw)
        if rc is not None:
            rc.copy_output(out_path, "c2_candidates.json")
            rc.write_output("c2_llm_usage.json", usage)
            rc.set_extra("c2", {"n_items": len(results), "n_skipped": len(skipped),
                                "llm_calls": sum(r.llm_calls for r in results),
                                "cache_hits": sum(r.cache_hits for r in results),
                                "input_tokens": sum((u.get("input_tokens") or 0) for u in usage),
                                "output_tokens": sum((u.get("output_tokens") or 0) for u in usage)})
            if skipped:
                rc.set_status("partial")
    return {"out_path": str(out_path), "doc": doc, "results": results, "n_items": len(results),
            "n_skipped": len(skipped), "skipped": skipped, "usage": usage}
