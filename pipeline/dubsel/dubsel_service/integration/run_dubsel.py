"""dubsel 서비스 실행기:
K04(D/a_return/04) → analyze → (02 있으면 K02) → select(service.yaml, p0_calibration) → K05.

--mock 이면 select 에 --mock-llm --mock-qe 를 붙이고 K05-b(mock) 는 "배관 시험이라 판정 제외" 로 표시합니다.
--mock 이 아니면 실제 LLM·CometKiwi 를 호출합니다(비용 발생, GEMINI_API_KEY 필요).
--only {K04,D1,K02,D2,K05} 이면 그 단계 하나만 실행합니다(통합 실행기가 단계별로 부를 때 사용; 앞 단계 산출물은 이미 있어야 함).
종료코드: 0 완료 / 1 검사 또는 dubsel 실패 / 2 입력 없음
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import _util as U
from dubsel.common.cli_common import open_run

STEPS = ("K04", "D1", "K02", "D2", "K05")


def _stop(msg: str) -> int:
    print(f"[멈춤] {msg}")
    return 1


def _run_with_dir(kind: str, cmd, log_path, dub: Path, run_dir: str | None = None) -> tuple:
    """dubsel 하위 프로세스(analyze|select)를 고유 --run-tag 로 실행하고, 그 실행 폴더(runs/<시각>_<kind>_<tag>)를
    <clip>/dubsel/run_dirs.json 에 기록합니다. 고유 태그라 같은 시각에 도는 다른 실행(다른 clip·시험)과 섞이지 않습니다."""
    import uuid
    from dubsel.common.runlog import runs_dir_default
    tag = "r" + uuid.uuid4().hex[:8]
    extra: list = ["--run-tag", tag]
    sub_dir: Path | None = None
    if run_dir:
        sub_dir = Path(run_dir) / f"{kind}_{tag}"
        extra += ["--run-dir", str(sub_dir)]
    rc = U.run_py([*cmd, *extra], log_path=log_path)
    if sub_dir is not None:
        # dubsel RunContext 는 --run-dir 아래에 <YYYYMMDD-HHMMSS>_<kind>_<tag>/ 를 생성합니다
        hits = sorted(p for p in sub_dir.glob(f"*_{kind}_{tag}") if p.is_dir()) if sub_dir.is_dir() else []
        if not hits and sub_dir.is_dir() and (sub_dir / "summary.json").is_file():
            hits = [sub_dir]
    else:
        rd = runs_dir_default()
        hits = sorted(p for p in rd.glob(f"*_{kind}_{tag}") if p.is_dir()) if rd.is_dir() else []
    path = str(hits[-1].resolve()) if hits else None
    f = dub / "run_dirs.json"
    try:
        cur = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
    except (OSError, json.JSONDecodeError):
        cur = {}
    if not isinstance(cur, dict):
        cur = {}
    cur.pop(f"{kind}_new_dirs", None)
    cur[kind], cur[f"{kind}_run_tag"], cur[f"{kind}_matches"] = path, tag, len(hits)         # matches 는 1 이 정상
    U.write_json(f, cur)
    return rc, path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="dubsel 서비스 실행기")
    ap.add_argument("--clip-dir", required=True)
    ap.add_argument("--mock", action="store_true", help="배관 시험: --mock-llm --mock-qe")
    ap.add_argument("--only", choices=STEPS, default=None)
    ap.add_argument("--reject-legacy-01", action="store_true", help="구버전(df2·수기 수정) 01 거부(K04-i)")
    ap.add_argument("--fixed-time", default="2026-12-14T00:00:00Z")
    ap.add_argument("--config", default=str(U.SERVICE_YAML))
    ap.add_argument("--calibration", default=str(U.CALIBRATION))
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--log-level", default="INFO")
    ap.add_argument("--run-tag", default="")
    args = ap.parse_args(argv)
    D = Path(args.clip_dir)
    want = lambda s: args.only in (None, s)  # noqa: E731
    asr_p, tr_p = D / "01_asr.json", D / "a_return" / "04_translation.json"
    fl_p, meta_p = D / "a_return" / "04_translation_failed.json", D / "02_video_meta.json"
    dub = D / "dubsel"
    with open_run(args, "integration_run_dubsel"):
        dub.mkdir(exist_ok=True)
        # K04
        if want("K04"):
            try:
                clip_id, checks, stats, inputs = U.ck.check_k04(
                    asr_p, tr_p, fl_p, reject_legacy_01=args.reject_legacy_01,
                    req_path=D / "handoff_A" / "translate_request.json")
            except (FileNotFoundError, json.JSONDecodeError, OSError) as e:
                print(f"[입력 오류] {type(e).__name__}: {e}", file=sys.stderr)
                return 2
            print("K04:")
            _, rc = U.report_checks("k04", clip_id, checks, stats, inputs, D, args.fixed_time)
            if rc != 0:
                return _stop("K04 실패 → dubsel 로 넘기지 않음(A 에게 contract_report_K04.json 반환)")
        # D1 analyze
        if want("D1"):
            if not asr_p.is_file():
                print(f"[입력 오류] 없음: {asr_p}", file=sys.stderr)
                return 2
            print("D1 analyze:")
            rc, _ = _run_with_dir("analyze", ["-m", "dubsel.run", "analyze", "--config", args.config, "--asr", asr_p,
                                              "--out", dub / "03_analysis.json", "--fixed-time", args.fixed_time],
                                  dub / "analyze.log", dub, run_dir=args.run_dir)
            if rc != 0 or not (dub / "03_analysis.json").is_file():
                return _stop(f"analyze 실패(rc={rc}), 로그 {dub / 'analyze.log'}")
            try:
                an = U.ck.load_json(dub / "03_analysis.json")
                n_01 = len(U.ck.load_json(asr_p)["segments"])
            except (FileNotFoundError, json.JSONDecodeError, OSError, KeyError, TypeError) as e:
                print(f"[입력 오류] {type(e).__name__}: {e}", file=sys.stderr)
                return 2
            n_seg, n_skip = len(an.get("segments") or []), len(an.get("skipped") or [])
            print(f"  03 segments {n_seg}, skipped {n_skip}, 01 구간 {n_01}")
            if n_seg == 0:
                return _stop("03 segments 0개")
            if n_skip > 0.5 * n_01:                                   # 건너뛴 구간이 절반을 넘으면 중단
                return _stop(f"skipped {n_skip} > 01 구간 {n_01} 의 50%")
        # K02 (선택: 02 가 있을 때만)
        if want("K02") and meta_p.is_file():
            try:
                c_id, ch, st, inp = U.ck.check_k02(asr_p, meta_p)
            except (FileNotFoundError, json.JSONDecodeError, OSError) as e:
                print(f"[입력 오류] {type(e).__name__}: {e}", file=sys.stderr)
                return 2
            print("K02:")
            _, rc = U.report_checks("k02", c_id, ch, st, inp, D, args.fixed_time)
            if rc != 0:
                return _stop("K02 실패")
        # D2 select
        if want("D2"):
            miss = [str(p) for p in (dub / "03_analysis.json", tr_p) if not p.is_file()]
            if miss:
                print("[입력 오류] 없음:", miss, file=sys.stderr)
                return 2
            sel_extra = ["--video-meta", meta_p] if meta_p.is_file() else []
            mock_args = ["--mock-llm", "--mock-qe"] if args.mock else []
            print("D2 select" + (" (mock)" if args.mock else "") + ":")
            rc, _ = _run_with_dir("select", ["-m", "dubsel.run", "select", "--config", args.config, "--analysis",
                                             dub / "03_analysis.json", "--translation", tr_p, *sel_extra, "--calibration",
                                             args.calibration, "--out-dir", dub, "--fixed-time", args.fixed_time, *mock_args],
                                  dub / "select.log", dub, run_dir=args.run_dir)
            if rc != 0 or not (dub / "05_script_final.json").is_file():
                return _stop(f"select 실패(rc={rc}), 로그 {dub / 'select.log'}")
        # K05
        if want("K05"):
            miss = [str(p) for p in (dub / "05_script_final.json", dub / "03_analysis.json", D / "refs.json") if not p.is_file()]
            if miss:
                print("[입력 오류] 없음:", miss, file=sys.stderr)
                return 2
            from dubsel.common.config import load_config
            try:
                c_id, ch, st, inp = U.ck.check_k05(dub / "05_script_final.json", dub / "03_analysis.json", D / "refs.json",
                                                   load_config(Path(args.config)))
            except (FileNotFoundError, json.JSONDecodeError, OSError, ValueError) as e:
                print(f"[입력 오류] {type(e).__name__}: {e}", file=sys.stderr)
                return 2
            print("K05:")
            excl = {"K05-b": "배관 시험(--mock)이라 mock==true 는 정상"} if args.mock else None
            _, rc = U.report_checks("k05", c_id, ch, st, inp, D, args.fixed_time, excluded=excl)
            if rc != 0:
                return _stop("K05 실패")
        print("완료" + (" — 배관 시험이므로 이 05 는 B 에게 넘기지 않음" if args.mock else ""))
        return 0


if __name__ == "__main__":
    sys.exit(main())
