"""CLI 등록: p0-measure, p0-fit."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ..common.cli_common import add_common_args, load_cfg, open_run


def _langs(s: str) -> list[str]:
    langs = [x.strip() for x in s.split(",") if x.strip()]
    bad = [x for x in langs if x not in ("ko", "en")]
    if bad:
        raise SystemExit(f"--lang 은 ko,en 만 가능: {bad}")
    return langs


def _cmd_measure(args: argparse.Namespace) -> int:
    from . import measure as m

    cfg = load_cfg(args)
    langs = _langs(args.lang)
    with open_run(args, "p0-measure", cfg) as rc:
        stats: dict = {}
        t0 = time.perf_counter()
        with rc.stage("p0.measure", n_items=len(langs) * args.n):
            try:
                if args.local:
                    pairs = m.measure_local(args.local, langs, cfg, n=args.n, seed=args.seed, stats=stats)
                    source = "fleurs_human" if args.source is None else args.source
                else:
                    pairs = m.measure_fleurs(langs, args.n, cfg, seed=args.seed, stats=stats)
                    source = "fleurs_human"
            except RuntimeError as e:
                print(f"측정 실패: {e}")
                raise
        with rc.stage("p0.write_pairs", n_items=len(pairs)):
            out = m.write_pairs(args.out, pairs, source, str(cfg.c1.k_prime_def))
            rc.copy_output(out, "p0_pairs.jsonl", stage="p0.write_pairs")
            elapsed = round(time.perf_counter() - t0, 2)
            rc.write_output("measure_stats.json", {"stats": stats, "elapsed_s": elapsed, "n": len(pairs)},
                            stage="p0.write_pairs")
        for lang, st in stats.items():
            print(f"[{lang}] 사용 {st['kept']}, 숫자 문장 제외 {st['excluded_digit']}, "
                  f"무음 제외 {st['excluded_no_speech']}, 기타 제외 {st['excluded_other']}")
        print(f"측정 쌍 {len(pairs)}개 -> {out} ({elapsed}s)")
        if not pairs:
            return 1
    return 0


def _cmd_fit(args: argparse.Namespace) -> int:
    from ..units.g2p import make_g2p
    from . import fit as f

    cfg = load_cfg(args)
    with open_run(args, "p0-fit", cfg, inputs=[Path(args.pairs)]) as rc:
        with rc.stage("p0.fit"):
            g2p = make_g2p(cfg, mock=bool(getattr(args, "mock_g2p", False)))
            calib = f.fit_calibration(args.pairs, cfg, g2p=g2p)
        with rc.stage("p0.write"):
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(calib, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
                                      newline="\n")
            rc.copy_output(args.out, "p0_calibration.json", stage="p0.write")
            from ..io.schemas import CalibrationFile, validate_data
            model, problems = validate_data(calib, CalibrationFile)
            if model is None:
                raise ValueError("p0_calibration 검증 실패: " + "; ".join(problems))
        for lang, st in calib["fit_stats"].items():
            c = calib["coef"][lang]
            verdict = "합격" if st["mae_log_cv"] <= 0.08 else "불합격"
            print(f"[{lang}] a={c['a']:.2f} b={c['b']:.2f} n={st['n']} r2={st['r2']:.3f} cond={st['cond']:.1f} "
                  f"cond_scaled={st.get('cond_scaled', float('nan')):.1f} "
                  f"mae_ms={st['mae_ms']:.1f} mae_log={st['mae_log']:.4f} mae_log_cv={st['mae_log_cv']:.4f} "
                  f"nnls_active={st['nnls_active']} -> mae_log_cv {verdict}(자체기준 C)")
        r = f.ratio_metric(calib)
        if r is not None:
            print(f"한/영 길이 비율 (a_ko+b_ko·p̄_ko)/(a_en+b_en·p̄_en) = {r:.4f}")
        print(f"보정 파일 -> {args.out}")
    return 0


def register(subparsers) -> None:
    p = subparsers.add_parser("p0-measure", help="보정 측정: FLEURS 또는 로컬 음성 -> p0_pairs.jsonl")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--fleurs", action="store_true", help="google/fleurs 를 streaming 으로 필요한 개수만 받음")
    g.add_argument("--local", default=None, metavar="DIR", help="DIR/<lang>/*.wav + DIR/<lang>/transcripts.tsv")
    p.add_argument("--lang", default="ko,en", help="쉼표 구분(기본 ko,en)")
    p.add_argument("--n", type=int, default=50, help="언어별 개수(기본 50)")
    p.add_argument("--seed", type=int, default=0, help="무작위 추출 시드(기본 0)")
    p.add_argument("--source", default=None, help="헤더 source(기본 fleurs_human)")
    p.add_argument("--out", default="p0_pairs.jsonl")
    add_common_args(p)
    p.set_defaults(func=_cmd_measure)

    p = subparsers.add_parser("p0-fit", help="보정 적합: p0_pairs.jsonl -> p0_calibration.json (NNLS, MAE)")
    p.add_argument("--pairs", required=True)
    p.add_argument("--out", default="p0_calibration.json")
    add_common_args(p)
    p.set_defaults(func=_cmd_fit)
