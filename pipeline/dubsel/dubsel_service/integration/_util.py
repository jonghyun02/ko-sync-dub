"""integration 스크립트 공통 보조 (pack_a, pack_b, run_dubsel, run_e2e)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = HERE.parent
if str(H) not in sys.path:
    sys.path.insert(0, str(H))
if str(HERE / "contracts") not in sys.path:
    sys.path.insert(0, str(HERE / "contracts"))

import check as ck  # noqa: E402  (integration/contracts/check.py)

SERVICE_YAML = HERE / "config" / "service.yaml"
CALIBRATION = H / "config" / "p0_calibration.json"


def safe_child(base: Path, rel: object) -> Path | None:
    """base 폴더 안의 상대 경로만 허용한다(절대 경로·상위 디렉터리 탈출 차단)."""
    if not isinstance(rel, str) or not rel.strip():
        return None
    p = Path(rel)
    if p.is_absolute():
        return None
    base_r = Path(base).resolve()
    try:
        cand = (base_r / p).resolve()
    except OSError:
        return None
    if cand == base_r or not cand.is_relative_to(base_r):
        return None
    return cand


def sha256_file(p) -> str:
    return ck.sha256_file(Path(p))


def write_json(p, d) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_py(args: list, log_path=None, cwd=H) -> int:
    """파이썬 하위 프로세스(PYTHONUTF8=1). 출력은 log_path 에 저장하고 마지막 줄 몇 개만 화면에 보인다."""
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, *map(str, args)], cwd=str(cwd), env=env, capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    text = (r.stdout or "") + (r.stderr or "")
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(text, encoding="utf-8")
    tail = "\n".join(text.strip().splitlines()[-6:])
    if tail:
        print(tail)
    return r.returncode


def report_checks(cmd: str, clip_id, checks, stats, inputs, clip_dir: Path, fixed_time=None, excluded: dict | None = None,
                  suffix: str = ""):
    """검사 결과를 contract_report_<cmd>.json 으로 저장하고 (보고서 경로, 종료코드) 를 돌려준다.
    excluded = {검사 id: 사유} — 그 검사는 advisory 로 표시해 종료코드에서 뺀다(배관 시험용)."""
    for c in checks:
        if excluded and c["id"] in excluded and not c["passed"]:
            c["advisory"] = True
            c["examples"] = c["examples"][:4] + [f"판정 제외: {excluded[c['id']]}"]
    rep = ck.build_report(clip_id, cmd.upper(), checks, stats, inputs, clip_dir, fixed_time)
    out = clip_dir / f"contract_report_{cmd.upper()}{suffix}.json"
    write_json(out, rep)
    for c in checks:
        tag = "SKIP" if c.get("skipped") else ("ok" if c["passed"] else ("제외" if c.get("advisory") else "FAIL"))
        print(f"  {c['id']:8s} {tag:5s} 위반 {c['n_violations']}" + (f"  {c['examples'][0]}" if c["examples"] and tag in ("FAIL", "제외") else ""))
    return out, ck.exit_code(checks)
