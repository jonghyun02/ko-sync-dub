"""통합 실행기.

한 영상 폴더 D(= 입력단 출력 <RUN>/<clip_id>/)를 파일 계약 순서대로 진행합니다:
  K01 → PACK_A → WAIT_A → K04 → D1 → K02(02 있을 때) → D2 → K05 → PACK_B → WAIT_B → KB → V
- 사람(A·B)의 반환 파일이 없으면 기다리지 않고 status WAIT 로 끝냅니다(종료코드 0). 다시 부르면 이어서 진행.
- 단계마다 (입력 sha256, 파라미터) 가 이전 기록과 같고 출력 파일이 기록된 sha256 그대로면 다시 돌리지 않습니다(SKIPPED).
- 단계 FAILED → 그 자리에서 멈춤(종료코드 1).
- --mock: D2 에 --mock-llm --mock-qe, PACK_B 에 --allow-mock 을 전달(배관 시험). 실제 LLM 은 호출하지 않습니다.
출력: D/e2e_summary.json (pstts.e2e_summary.v1, 단계에 inputs·params 추가 필드), D/run_cost.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import _util as U
from dubsel.common.cli_common import open_run

HERE = Path(__file__).resolve().parent
CHECK = HERE / "contracts" / "check.py"
STAGES = ["K01", "PACK_A", "WAIT_A", "K04", "D1", "K02", "D2", "K05", "PACK_B", "WAIT_B", "KB", "V"]
EVAL = HERE / "eval" / "run_eval.py"


def _now() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z")


def _rel(p: Path, D: Path) -> str:
    """clip 폴더 안은 D 기준 상대 경로, 저장소(H) 안(설정·보정 파일)은 'H/…', 그 밖은 절대 경로."""
    r = Path(p).resolve()
    for base, prefix in ((D, ""), (U.H, "H/")):
        try:
            return prefix + str(r.relative_to(base.resolve())).replace("\\", "/")
        except ValueError:
            continue
    return str(r).replace("\\", "/")


def _hashes(paths, D: Path) -> dict:
    return {_rel(p, D): U.sha256_file(p) for p in paths if Path(p).is_file()}


def _source_video(D: Path):
    mi = D / "media_info.json"
    cands: list[Path] = []
    if mi.is_file():
        try:
            name = U.ck.load_json(mi).get("source_video", "")
        except Exception:  # noqa: BLE001
            name = ""
        safe = U.safe_child(D, name)
        if safe is not None:
            cands.append(safe)
    cands.extend(sorted(D.glob("source.*")))
    return next((c for c in cands if c.is_file()), None)


def build_specs(D: Path, a):
    """단계별 {inputs(), outputs(), run()|ready(), applicable()}. inputs·outputs 는 호출 시점의 파일 목록."""
    dub, hb, br = D / "dubsel", D / "handoff_B", D / "b_return"
    ft = ["--fixed-time", a.fixed_time]
    rl = ["--reject-legacy-01"] if a.reject_legacy_01 else []
    cmd = lambda *x: [str(x[0]), *map(str, x[1:])]  # noqa: E731
    pa = lambda script, *rest: [HERE / script, "--clip-dir", D, *rest]  # noqa: E731

    def vocals():
        asr = D / "01_asr.json"
        if asr.is_file():
            try:
                vp = U.safe_child(asr.parent, U.ck.load_json(asr).get("vocals_path", ""))
                return [vp] if vp is not None else []
            except Exception:  # noqa: BLE001
                return []
        return []

    def pack_b_outs():
        mf = hb / "manifest.json"
        if not mf.is_file():
            return []
        try:
            files = U.ck.load_json(mf).get("files") or {}
        except Exception:  # noqa: BLE001
            return []
        outs = [mf]
        for r in files:
            safe = U.safe_child(hb, r)
            if safe is not None:
                outs.append(safe)
        return outs

    def ref_files():
        rp = D / "refs.json"
        if not rp.is_file():
            return []
        try:
            items = U.ck.load_json(rp).get("items") or []
        except Exception:  # noqa: BLE001
            return []
        out_refs: list[Path] = []
        for it in items:
            if not isinstance(it, dict):
                continue
            safe = U.safe_child(D, it.get("ref_wav"))
            if safe is not None:
                out_refs.append(safe)
        return out_refs

    base_in = lambda: [D / "01_asr.json", D / "media_info.json", D / "refs.json", *vocals()]  # noqa: E731
    sp = {
        "K01": dict(ins=base_in, outs=lambda: [D / "contract_report_K01.json"],
                    run=lambda: [CHECK, "k01", "--clip-dir", D, *ft, *rl]),
        "PACK_A": dict(ins=base_in,
                       outs=lambda: [hb.parent / "handoff_A" / n for n in ("01_asr.json", "translate_request.json", "README_A.md")],
                       run=lambda: pa("pack_a.py", *ft, *rl)),
        "WAIT_A": dict(ready=lambda: (D / "a_return" / "04_translation.json").is_file(),
                       waiting_for="a_return/04_translation.json"),
        "K04": dict(ins=lambda: [D / "01_asr.json", D / "a_return" / "04_translation.json",
                                 D / "a_return" / "04_translation_failed.json", D / "handoff_A" / "translate_request.json"],
                    outs=lambda: [D / "contract_report_K04.json"],
                    run=lambda: pa("run_dubsel.py", "--only", "K04", *ft, *rl)),
        "D1": dict(ins=lambda: [D / "01_asr.json", *vocals(), U.SERVICE_YAML], outs=lambda: [dub / "03_analysis.json"],
                   run=lambda: pa("run_dubsel.py", "--only", "D1", *ft)),
        "K02": dict(applicable=lambda: (D / "02_video_meta.json").is_file(), why="02_video_meta.json 없음",
                    ins=lambda: [D / "01_asr.json", D / "02_video_meta.json"],
                    outs=lambda: [D / "contract_report_K02.json"], run=lambda: [CHECK, "k02", "--clip-dir", D, *ft]),
        "D2": dict(ins=lambda: [dub / "03_analysis.json", D / "a_return" / "04_translation.json", D / "02_video_meta.json",
                                U.SERVICE_YAML, U.CALIBRATION],
                   outs=lambda: [dub / "05_script_final.json", dub / "05_debug.json"],
                   run=lambda: pa("run_dubsel.py", "--only", "D2", *(["--mock"] if a.mock else []), *ft)),
        "K05": dict(ins=lambda: [dub / "05_script_final.json", dub / "03_analysis.json", D / "refs.json", U.SERVICE_YAML],
                    outs=lambda: [D / "contract_report_K05.json"],
                    run=lambda: pa("run_dubsel.py", "--only", "K05", *(["--mock"] if a.mock else []), *ft)),
        "PACK_B": dict(ins=lambda: [dub / "05_script_final.json", dub / "03_analysis.json", D / "refs.json",
                                    D / "media_info.json", D / "audio" / "bgm_48k.wav", D / "audio" / "enhanced_48k.wav",
                                    *ref_files(), *([_source_video(D)] if _source_video(D) else [])],
                       outs=pack_b_outs,
                       run=lambda: pa("pack_b.py", *(["--allow-mock"] if a.mock else []), *ft)),
        "WAIT_B": dict(ready=lambda: (br / "dub" / "render_log.json").is_file(), waiting_for="b_return/dub/render_log.json"),
        "KB": dict(ins=lambda: [br / "dub" / "render_log.json", br / "out" / "remix_report.json", hb / "05_script_final.json",
                                hb / "media_info.json", br / "dub" / "dub_vocals_48k.wav", br / "out" / "dub_mix_48k.wav",
                                br / "out" / "output.mp4"],
                   outs=lambda: [D / "contract_report_KB.json"],
                   run=lambda: [CHECK, "kb", "--clip-dir", D, "--kind", a.kind, *ft]),
        "V": dict(applicable=lambda: EVAL.is_file(), why="평가 스크립트(integration/eval/run_eval.py) 없음",
                  ins=lambda: [br / "dub" / "render_log.json", D / "contract_report_KB.json", dub / "03_analysis.json"],
                  outs=lambda: [D / "eval" / "descriptive.json", D / "eval" / "descriptive.md"],
                  run=lambda: [EVAL, "--service", "--clip-dir", D]),
    }
    return sp


def reusable(prev: dict | None, ins: dict, params: dict, D: Path) -> bool:
    if not prev or prev.get("status") not in ("OK", "SKIPPED") or not prev.get("outputs"):
        return False
    if prev.get("inputs") != ins or prev.get("params") != params:
        return False
    for r, h in prev["outputs"].items():
        p = U.safe_child(D, r)
        if p is None or not p.is_file() or U.sha256_file(p) != h:
            return False
    return True


def run_cost(D: Path, stages: list[dict]) -> dict:
    """llm_calls·토큰 = run_dirs.json 이 가리키는 이 clip 의 dubsel select 실행 폴더에서 읽음. 못 찾으면 null(추정 금지)."""
    calls = tin = tout = None
    n_usage = None
    rdj = D / "dubsel" / "run_dirs.json"
    last = None
    if rdj.is_file():                                # run_dubsel 이 기록한 이 clip 의 select 실행 폴더(다른 clip 과 안 섞임)
        sp = U.ck.load_json(rdj).get("select")
        last = Path(sp) if sp else None
    if last is not None and last.is_dir():
        sj = last / "summary.json"
        if sj.is_file():
            pipe = (U.ck.load_json(sj).get("extra") or {}).get("pipeline") or {}
            calls = pipe.get("llm_calls")            # dubsel 이 센 값
        rl = last / "run.log"
        if rl.is_file():
            found = re.findall(r"LLM 토큰 입력=(\S+) 출력=(\S+)", rl.read_text(encoding="utf-8", errors="replace"))
            if found:
                to_i = lambda s: int(s) if s.isdigit() else 0  # noqa: E731
                tin, tout, n_usage = sum(to_i(a) for a, _ in found), sum(to_i(b) for _, b in found), len(found)
    sc = D / "dubsel" / "05_script_final.json"
    mock = U.ck.load_json(sc).get("mock") if sc.is_file() else None
    secs = {}
    for s in stages:                      # 건너뛴 단계는 원래 실행 시간(reused_from)을 그대로 이어 받음
        if s["status"] == "OK" and s["seconds"] is not None and s["inputs"]:
            secs[s["name"]] = s["seconds"]
        elif s["status"] == "SKIPPED" and s.get("reused_from") and s["reused_from"].get("seconds") is not None:
            secs[s["name"]] = s["reused_from"]["seconds"]
    return {"llm_calls": calls, "llm_tokens_in": tin, "llm_tokens_out": tout,
            "seconds_by_stage": secs,
            "llm_usage_log_lines": n_usage, "select_run_dir": str(last) if last else None,
            "source": "llm_calls = <clip>/dubsel/run_dirs.json 의 select 실행 폴더에 있는 summary.json extra.pipeline.llm_calls, "
                      "토큰 = 같은 폴더 run.log 의 'LLM 토큰' 줄 합산(없으면 null)", "mock": mock}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="통합 실행기 (파일 계약 순서)")
    ap.add_argument("--clip-dir", required=True)
    ap.add_argument("--from", dest="from_", choices=STAGES, default=STAGES[0])
    ap.add_argument("--to", choices=STAGES, default=STAGES[-1])
    ap.add_argument("--mock", action="store_true", help="배관 시험(실제 LLM 호출 없음)")
    ap.add_argument("--kind", choices=["service", "eval"], default="service", help="KB 검사 종류")
    ap.add_argument("--reject-legacy-01", action="store_true", help="구버전(df2·수기 수정) 01 거부(K01·PACK_A·K04)")
    ap.add_argument("--fixed-time", default="2026-12-14T00:00:00Z")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--log-level", default="INFO")
    ap.add_argument("--run-tag", default="")
    a = ap.parse_args(argv)
    D = Path(a.clip_dir)
    if not (D / "01_asr.json").is_file():
        print(f"[입력 오류] 없음: {D / '01_asr.json'}", file=sys.stderr)
        return 2
    lo, hi = STAGES.index(a.from_), STAGES.index(a.to)
    if lo > hi:
        print(f"[입력 오류] --from({a.from_}) 이 --to({a.to}) 보다 뒤입니다", file=sys.stderr)
        return 2
    sum_p = D / "e2e_summary.json"
    prev = {s["name"]: s for s in (U.ck.load_json(sum_p).get("stages", []) if sum_p.is_file() else [])}
    clip_id = U.ck.load_json(D / "01_asr.json").get("clip_id", D.name)
    params = {"mock": a.mock, "kind": a.kind, "fixed_time": a.fixed_time, "reject_legacy_01": a.reject_legacy_01}
    specs = build_specs(D, a)
    records: dict[str, dict] = {
        n: prev[n] for i, n in enumerate(STAGES) if (i < lo or i > hi) and n in prev
    }
    code = 0
    with open_run(a, "integration_run_e2e"):
        for i, name in enumerate(STAGES):
            if i < lo or i > hi:
                continue
            sp = specs[name]
            rec = {"name": name, "status": "OK", "started_at": _now(), "ended_at": None, "seconds": None,
                   "outputs": {}, "error": None, "inputs": {}, "params": params}
            t0 = time.perf_counter()
            if "ready" in sp:                                           # WAIT 단계
                if sp["ready"]():
                    rec.update(status="OK", params={}, inputs={}, outputs={})
                else:
                    rec.update(status="WAIT", params={}, error=f"대기: {sp['waiting_for']}")
            elif "applicable" in sp and not sp["applicable"]():
                rec.update(status="SKIPPED", error=sp["why"], params={})
            else:
                ins = _hashes(sp["ins"](), D)
                rec["inputs"] = ins
                if reusable(prev.get(name), ins, params, D):
                    old = prev[name]
                    rf = old.get("reused_from") or {k: old.get(k) for k in ("started_at", "ended_at", "seconds")}
                    rec.update(status="SKIPPED", outputs=old["outputs"], error=None, reused_from=rf)
                else:
                    rc = U.run_py(sp["run"](), log_path=D / "e2e_logs" / f"{name}.log")
                    if rc != 0:
                        rec.update(status="FAILED", error=f"종료코드 {rc} (로그 e2e_logs/{name}.log)")
                    else:
                        outs = [p for p in sp["outs"]() if Path(p).is_file()]
                        rec["outputs"] = _hashes(outs, D)
                        if not rec["outputs"]:
                            rec.update(status="FAILED", error="출력 파일이 만들어지지 않음")
            rec["ended_at"] = _now()
            rec["seconds"] = round(time.perf_counter() - t0, 3)
            if rec["status"] == "SKIPPED" and "reused_from" in rec:
                rec["seconds"] = 0.0
            records[name] = rec
            print(f"[{name:7s}] {rec['status']:7s} {rec['seconds']:>8.2f}s" + (f"  {rec['error']}" if rec["error"] else ""))
            if rec["status"] == "WAIT":
                break
            if rec["status"] == "FAILED":
                for later_name in STAGES[i + 1:]:
                    records.pop(later_name, None)
                code = 1
                break
        ordered = [records[n] for n in STAGES if n in records]
        summary = {"schema": "pstts.e2e_summary.v1", "clip_id": clip_id, "stages": ordered}
        errs = U.ck.schema_errors(summary, "e2e_summary")
        if errs:
            print("[오류] e2e_summary 가 자기 스키마를 위반:", errs[:3], file=sys.stderr)
            return 1
        U.write_json(sum_p, summary)
        U.write_json(D / "run_cost.json", run_cost(D, ordered))
        print(f"요약: {sum_p}")
        return code


if __name__ == "__main__":
    sys.exit(main())
