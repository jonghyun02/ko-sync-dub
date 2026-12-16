"""통합 실행 (9단계): 03 + 04 (+ 02 + calibration) -> 05_script_final.json + 05_debug.{json,csv,html}.

순서: 입력 검증 -> ContextBuilder -> 전체 C2 후보 -> 클립 전체 C4 배치 1회 -> 세그먼트별 P-선택기
      (재의역이 생기면 그 후보만 작은 배치로 C4) -> 05 작성(불변식 검사, 위반 시 저장 거부) -> C6 디버그.
"""
from __future__ import annotations

import json
import logging
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Callable, Optional

from ..common import errors
from ..common.hashing import sha256_file
from ..common.runlog import current_run
from ..common.types import Candidate

log = logging.getLogger(__name__)

SCHEMA_C2 = "pstts.c2_candidates.v1"
SCHEMA_C4 = "pstts.c4_qe.v1"


class CachedQE:
    """QEPort 감싸개: 한 번 점수를 낸 (src, mt) 는 다시 계산하지 않습니다.

    orchestrator 가 클립 전체 후보를 한 번에 배치로 채워 두면, 세그먼트별 선택기 호출은 모델을 부르지 않습니다.
    재의역으로 생긴 새 후보만 작은 배치로 하위 QEPort 에 갑니다.
    """

    def __init__(self, inner):
        self.inner = inner
        self.cache: dict[tuple[str, str], Optional[float]] = {}
        self.batches: list[int] = []  # 하위 QEPort 를 실제로 부른 배치 크기들

    @property
    def is_mock(self) -> bool:
        return bool(getattr(self.inner, "is_mock", False))

    @property
    def model_name(self) -> str:
        return getattr(self.inner, "model_name", "")

    def score_batch(self, pairs):
        todo, seen = [], set()
        for p in pairs:
            p = (p[0], p[1])
            if p not in self.cache and p not in seen:
                seen.add(p)
                todo.append(p)
        if todo:
            scores = self.inner.score_batch(todo)
            if len(scores) != len(todo):
                raise ValueError(f"QE 결과 수 {len(scores)} != 요청 수 {len(todo)}")
            self.batches.append(len(todo))
            for p, q in zip(todo, scores):
                self.cache[p] = q
        return [self.cache[(p[0], p[1])] for p in pairs]


def _stage(rc, name: str, n: Optional[int] = None):
    return rc.stage(name, n) if rc is not None else nullcontext()


class _Catch:
    """RunContext 가 없을 때의 rc.item(catch=True): 예외를 삼키고 failed/error 를 남깁니다."""

    def __init__(self, catch: bool):
        self.catch, self.failed, self.error = catch, False, None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is not None and self.catch and isinstance(exc, Exception):
            self.failed, self.error = True, exc
            log.error("세그먼트 처리 오류: %s: %s", type(exc).__name__, exc)
            return True
        return False


def _item(rc, **kw):
    return rc.item(**kw) if rc is not None else _Catch(bool(kw.get("catch")))


def _warn(rc, code: str, msg: str = "", **data) -> None:
    if rc is not None:
        rc.warn(code, msg, **data)
    else:
        log.warning("%s %s", code, msg)


def _read_skipped_03(path) -> list[dict]:
    """03 의 최상위 skipped 목록(스키마 밖 선택 필드)을 그대로 읽습니다."""
    from ..io.adapters import read_json
    data = read_json(path)
    out = []
    for s in (data.get("skipped") or []) if isinstance(data, dict) else []:
        if isinstance(s, dict) and "seg_id" in s:
            out.append({"seg_id": str(s["seg_id"]), "reason": str(s.get("reason", "UNKNOWN"))})
    return out


def _c2_item_json(r) -> dict:
    return {"seg_id": r.seg_id, "round": r.round, "prompt_version": r.prompt_version, "model": r.model,
            "target_range": [int(r.target_range[0]), int(r.target_range[1])],
            "candidates": [{"cand_id": c.cand_id, "text": c.text, "origin": c.origin} for c in r.candidates],
            "dropped": [{"text": d["text"], "reason": d["reason"]} for d in r.dropped],
            "cache_key": r.cache_key, "warnings": list(r.warnings)}


def _publish(rc, path, rel: str, stage: Optional[str] = None) -> None:
    """산출물을 실행 폴더 outputs/ 에 올립니다(이미 outputs/<rel> 이 그 파일이면 manifest 에만 등록)."""
    if rc is None:
        return
    rel = rel.replace("\\", "/")
    if Path(path).resolve() == (rc.outputs_dir / rel).resolve():
        rc.register_output(rel, stage=stage)
    else:
        rc.copy_output(path, rel, stage=stage)


def _write_out(rc, rel: str, text: str, out_dir: Path, stage: str, prefix: str = "") -> Path:
    p = out_dir / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text.encode("utf-8"))
    _publish(rc, p, prefix + rel, stage)
    return p


def run_pipeline(analysis_path, translation_path, video_meta_path, calibration_path, out_dir, cfg, args=None, *,
                 llm=None, qe=None, g2p=None, morph=None, cache=None, fixed_time: Optional[str] = None,
                 sleep: Optional[Callable[[float], None]] = None,
                 candidate_hook: Optional[Callable[[str, list], list]] = None, publish_prefix: str = "") -> dict:
    """03 + 04 (+ 02 + calibration) -> 05_script_final.json + 05_debug.*

    llm/qe/g2p/morph/cache 는 주입(테스트·Colab). 없으면 args(--mock-llm, --mock-qe, --mock-g2p)와 cfg 로 만듭니다.
    candidate_hook(seg_id, candidates) -> candidates : 선택기에 넘기기 직전 후보 목록을 바꾸는 시험용 훅(순서 섞기).
    -> {"script_path", "debug_paths", "doc", "results", "skipped", "stats"}
    """
    from ..c2_paraphrase.cache import LLMCache
    from ..c2_paraphrase.llm_port import make_llm
    from ..c2_paraphrase.run import default_cache, paraphrase_segment
    from ..c3_style.morph import get_default_morph
    from ..c4_semantic.mock import MockQE, hash_score
    from ..c6_debug.report import build_debug_rows, write_debug
    from ..io import invariants, writer
    from ..io.adapters import load_analysis, load_translation, load_video_meta
    from ..p0_calib.predict import load_calibration
    from ..selector.base import Services
    from ..selector.context import ContextBuilder
    from ..selector.p_selector.select import PSelector, make_paraphrase_fn
    from ..units.g2p import make_g2p

    rc = current_run()
    t_all = time.perf_counter()
    timings: dict[str, float] = {}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fixed_time = fixed_time or getattr(args, "fixed_time", None)
    mock_llm = bool(getattr(args, "mock_llm", False))
    mock_qe = bool(getattr(args, "mock_qe", False))
    mock_g2p = bool(getattr(args, "mock_g2p", False))
    sleep_fn = sleep or time.sleep

    class _T:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            self.t0 = time.perf_counter()
            self.cm = _stage(rc, self.name)
            self.st = self.cm.__enter__()
            return self.st

        def __exit__(self, *exc):
            r = self.cm.__exit__(*exc)
            timings[self.name] = round(time.perf_counter() - self.t0, 3)
            return r

    # ------------------------------------------------------------ 1. 입력 검증
    with _T("pipeline.load"):
        clip_id, _hdr, segs = load_analysis(analysis_path)
        translations = load_translation(translation_path)
        skipped: dict[str, dict] = {}
        for s in _read_skipped_03(analysis_path):  # 03 에서 NO_SPEECH 등으로 빠진 seg 를 옮겨 적습니다
            skipped[s["seg_id"]] = s
        vmeta = None
        if video_meta_path is not None:
            if Path(video_meta_path).exists():
                vmeta = load_video_meta(video_meta_path)
            else:
                _warn(rc, errors.W_LIP_DEFAULT, f"02 파일이 없다({video_meta_path}) -> 모든 seg w_lip 기본값")
        calib = load_calibration(calibration_path, cfg)
        if calib.source == "provisional":
            _warn(rc, errors.CALIB_PROVISIONAL, "calibration 없음 -> provisional 계수, 실행 확인 전용")

        ids03 = {s.seg_id for s in segs}
        for sid in sorted(set(translations) - ids03):
            _warn(rc, "TRANSLATION_UNKNOWN_SEG", f"04 의 {sid} 가 03 에 없어 무시", seg_id=sid)
        for sid in set(translations) & set(skipped):
            _warn(rc, "TRANSLATION_FOR_SKIPPED_SEG", f"04 의 {sid} 는 03 에서 skipped({skipped[sid]['reason']})", seg_id=sid)

        work: list = []
        for seg in segs:
            if seg.seg_id in skipped:
                continue
            if seg.seg_id not in translations:
                _warn(rc, errors.NO_TRANSLATION, f"seg {seg.seg_id}: 04 번역이 없어 건너뜀", seg_id=seg.seg_id)
                skipped[seg.seg_id] = {"seg_id": seg.seg_id, "reason": errors.NO_TRANSLATION}
                continue
            work.append(seg)
        try:
            raw03 = json.loads(Path(analysis_path).read_text(encoding="utf-8"))
            viol = invariants.check_analysis(raw03, verify_en_counts=False, cfg=cfg)
        except Exception as e:  # 검사 자체의 오류도 기록하고 진행
            viol = []
            _warn(rc, "ANALYSIS_CHECK_FAILED", f"03 불변식 검사 실패: {type(e).__name__}: {e}")
        bad = {v.split("]")[1].split()[0] for v in viol if "]" in v}
        for v in viol:
            _warn(rc, "INVARIANT_03", v)
        if bad:
            for seg in list(work):
                if seg.seg_id in bad:
                    skipped[seg.seg_id] = {"seg_id": seg.seg_id, "reason": "INVARIANT_03"}
                    work.remove(seg)

    # ------------------------------------------------------------ 부품
    g2p = g2p if g2p is not None else make_g2p(cfg, mock=mock_g2p)
    for w in getattr(g2p, "warnings", []):
        _warn(rc, w, "G2P 경고")
    morph = morph if morph is not None else get_default_morph()
    llm = llm if llm is not None else make_llm(cfg, mock=mock_llm)
    if cache is None:
        cache = LLMCache(":memory:") if llm.is_mock else default_cache(cfg)
    if qe is None:
        if mock_qe:
            qe = MockQE(default_fn=hash_score)
        else:
            from ..c4_semantic.cometkiwi import CometKiwiQE
            qe = CometKiwiQE(cfg)
    cqe = qe if isinstance(qe, CachedQE) else CachedQE(qe)

    # ------------------------------------------------------------ 2. ContextBuilder
    builder = ContextBuilder(cfg, g2p=g2p, morph=morph)
    contexts: dict = {}
    with _T("pipeline.context"):
        for seg in list(work):
            with _item(rc, seg_id=seg.seg_id, catch=True, text_en=seg.text_en) as it:
                vm = vmeta.get(seg.seg_id) if vmeta is not None else None
                contexts[seg.seg_id] = builder.build(seg, translations[seg.seg_id], vm, calib, cfg)
            if it is not None and getattr(it, "failed", False):
                skipped[seg.seg_id] = {"seg_id": seg.seg_id, "reason": f"ERROR:{type(it.error).__name__}"}
                work.remove(seg)

    # ------------------------------------------------------------ 3. 전체 C2 후보
    c2: dict = {}
    with _T("pipeline.c2_candidates"):
        for seg in list(work):
            ctx = contexts[seg.seg_id]
            with _item(rc, seg_id=seg.seg_id, catch=True) as it:
                c2[seg.seg_id] = paraphrase_segment(ctx, 0, None, cfg=cfg, llm=llm, cache=cache, sleep=sleep_fn)
            if it is not None and getattr(it, "failed", False):
                skipped[seg.seg_id] = {"seg_id": seg.seg_id, "reason": f"ERROR:{type(it.error).__name__}"}
                work.remove(seg)
        c2_doc = {"schema": SCHEMA_C2, "clip_id": clip_id}
        if getattr(llm, "is_mock", False):
            c2_doc["mock"] = True
        c2_doc["items"] = [_c2_item_json(c2[s.seg_id]) for s in work]
        _write_out(rc, "work/c2_candidates.json", json.dumps(c2_doc, ensure_ascii=False, indent=2) + "\n", out_dir,
                   "pipeline.c2_candidates", publish_prefix)
        for s in work:
            for suffix, raw in c2[s.seg_id].raw_responses:
                if rc is not None:
                    rc.write_output(f"{publish_prefix}c2_raw/{s.seg_id}_r0{suffix}.txt", raw)
        llm_calls = sum(c2[s.seg_id].llm_calls for s in work)
        cache_hits = sum(c2[s.seg_id].cache_hits for s in work)

    # ------------------------------------------------------------ 4. 클립 전체 C4 배치 1회
    with _T("pipeline.c4_qe"):
        pairs, seen = [], set()
        for s in work:
            for c in c2[s.seg_id].candidates:
                k = (s.text_en, c.text)
                if k not in seen:
                    seen.add(k)
                    pairs.append(k)
        if pairs:
            cqe.score_batch(pairs)
        qe_items = [{"seg_id": s.seg_id, "cand_id": c.cand_id, "src": s.text_en, "mt": c.text,
                     "q": cqe.cache.get((s.text_en, c.text))} for s in work for c in c2[s.seg_id].candidates]
        qe_doc = {"schema": SCHEMA_C4, "clip_id": clip_id, "model": cqe.model_name or str(cfg.c4.model),
                  "items": qe_items}
        if cqe.is_mock:
            qe_doc["mock"] = True
        _write_out(rc, "work/c4_qe.json", json.dumps(qe_doc, ensure_ascii=False, indent=2) + "\n", out_dir,
                   "pipeline.c4_qe", publish_prefix)
        n_batch_first = len(cqe.batches)

    # ------------------------------------------------------------ 5. 세그먼트별 P-선택기
    results: list = []
    selector = PSelector(cfg)
    services = Services(g2p=g2p, morph=morph, qe=cqe,
                        paraphrase_fn=make_paraphrase_fn(cfg, llm=llm, cache=cache), cfg=cfg)
    with _T("pipeline.select"):
        for seg in list(work):
            cands = list(c2[seg.seg_id].candidates)
            if candidate_hook is not None:
                cands = candidate_hook(seg.seg_id, cands)
            with _item(rc, seg_id=seg.seg_id, catch=True) as it:
                results.append(selector.select(contexts[seg.seg_id], cands, services))
            if it is not None and getattr(it, "failed", False):
                skipped[seg.seg_id] = {"seg_id": seg.seg_id, "reason": f"ERROR:{type(it.error).__name__}"}
                work.remove(seg)
        n_reqe = len(cqe.batches) - n_batch_first

    # ------------------------------------------------------------ 6. 05 작성
    is_mock = bool(getattr(llm, "is_mock", False) or cqe.is_mock or getattr(g2p, "is_mock", False)
                   or calib.source == "provisional")
    with _T("pipeline.write_05"):
        input_hashes = [sha256_file(analysis_path), sha256_file(translation_path),
                        sha256_file(video_meta_path) if video_meta_path and Path(video_meta_path).exists() else "-",
                        sha256_file(calibration_path) if calibration_path and Path(calibration_path).exists() else "-"]
        run_id = writer.make_run_id(input_hashes, cfg.config_hash)
        seg_warnings = {}
        for s in work:
            ws = [*s.warnings, *builder.info.get(s.seg_id, {}).get("warnings", []), *c2[s.seg_id].warnings]
            if calib.source == "provisional" and errors.CALIB_PROVISIONAL not in ws:
                ws.append(errors.CALIB_PROVISIONAL)
            seg_warnings[s.seg_id] = ws
        ctx_info = {"clip_id": clip_id, "run_id": run_id, "config_hash": cfg.config_hash, "contexts": contexts,
                    "calibration_source": calib.source, "mock": is_mock, "seg_warnings": seg_warnings,
                    "skipped": []}
        # 세그먼트 단위 직렬화 오류는 그 세그먼트만 skipped 로 옮깁니다(불변식 위반은 아래에서 전체 중단).
        good = []
        for r in results:
            with _item(rc, seg_id=r.seg_id, catch=True) as it:
                writer.segment_dict(r, contexts[r.seg_id], cfg)
                good.append(r)
            if it is not None and getattr(it, "failed", False):
                skipped[r.seg_id] = {"seg_id": r.seg_id, "reason": f"ERROR:{type(it.error).__name__}"}
        results = good
        ctx_info["skipped"] = sorted(skipped.values(), key=lambda s: s["seg_id"])
        script_path = out_dir / "05_script_final.json"
        text05 = writer.write_script_final(results, ctx_info, script_path, cfg, fixed_time)  # 위반 시 InvariantError
        _publish(rc, script_path, publish_prefix + "05_script_final.json")

    # ------------------------------------------------------------ 7. C6 디버그
    with _T("pipeline.debug"):
        rows = build_debug_rows(results, contexts, cfg, extra=builder.info)
        header = {"mock": is_mock, "run_id": run_id, "calibration_source": calib.source}
        dbg = write_debug(rows, out_dir, clip_id, header)
        for p in dbg.values():
            _publish(rc, p, publish_prefix + Path(p).name)

    # ------------------------------------------------------------ 요약
    skipped_list = sorted(skipped.values(), key=lambda s: s["seg_id"])
    if rc is not None:
        warn_counts = dict(getattr(rc, "_warning_counts", {}))
    else:
        warn_counts = dict(Counter(w for ws in seg_warnings.values() for w in ws))
    stats = {
        "n_segments": len(results), "n_skipped": len(skipped_list),
        "status_counts": dict(Counter(r.status for r in results)),
        "fallback_level_counts": dict(sorted(Counter(r.fallback_level for r in results).items())),
        "forced_ratio": (sum(1 for r in results if r.status == "forced") / len(results)) if results else 0.0,
        "l0_survivors_mean": (sum(sum(1 for e in r.evals if _l0_alive(e, r, cfg))
                                  for r in results) / len(results)) if results else 0.0,
        "first_fail_counts": dict(Counter(e.first_fail or "none" for r in results for e in r.evals)),
        "n_candidates_evaluated": len(rows), "llm_calls": llm_calls, "cache_hits": cache_hits,
        "qe_batches": list(cqe.batches), "qe_rebatches_after_reparaphrase": n_reqe,
        "warning_top5": sorted(warn_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5],
        "timings_s": timings, "elapsed_s": round(time.perf_counter() - t_all, 3), "mock": is_mock,
        "run_id": run_id, "calibration_source": calib.source,
    }
    if rc is not None:
        rc.set_extra("pipeline", stats)
        if any(s["reason"].startswith(("ERROR", "INVARIANT")) for s in skipped_list):
            rc.set_status("partial")
    print_summary(stats, dbg, str(script_path))
    return {"script_path": str(script_path), "debug_paths": dbg, "doc": json.loads(text05), "results": results,
            "skipped": skipped_list, "stats": stats, "text05": text05, "contexts": contexts, "builder": builder,
            "qe": cqe, "c2": c2}


def _l0_alive(ev, res, cfg) -> bool:
    """L0 기준 생존(말투·속도·의미 모두 통과) 여부."""
    from ..selector.p_selector.fallback import judge, q_ref_of
    j = judge(ev, "L0", q_ref_of(res.evals), cfg)
    return bool(ev.gates["style"].passed and j["rate"].passed and j["semantic"].passed)


def print_summary(stats: dict, dbg: dict, script_path: str) -> None:
    if stats.get("mock"):
        print("[주의] mock: true - Mock/provisional 부품을 쓴 실행이다(실제 결과 아님)")
    print("=== select 요약 ===")
    print(f"세그먼트 수: {stats['n_segments']}")
    print(f"status별: {stats['status_counts']}")
    print(f"fallback_level 분포: {stats['fallback_level_counts']}")
    print(f"skipped 수: {stats['n_skipped']}")
    top = ", ".join(f"{k}={v}" for k, v in stats["warning_top5"]) or "없음"
    print(f"경고 상위 5종: {top}")
    print(f"소요 시간: {stats['elapsed_s']}초 (단계별 {stats['timings_s']})")
    print(f"05: {script_path}")
    print(f"debug: {dbg['html']}")
