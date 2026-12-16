"""integration 스크립트 공통 보조 (pack_a, pack_b, run_dubsel, run_e2e)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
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
    """base 폴더 안의 상대 경로만 허용합니다(절대 경로·상위 디렉터리 탈출 차단)."""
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
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for _ in range(40):
            try:
                os.replace(tmp, p)
                return
            except PermissionError:
                time.sleep(0.05)
        os.replace(tmp, p)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def run_py(args: list, log_path=None, cwd=H, timeout: float = 1800.0) -> int:
    """파이썬 하위 프로세스(PYTHONUTF8=1). 출력은 log_path 에 저장하고 마지막 줄 몇 개만 화면에 보입니다."""
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    try:
        r = subprocess.run([sys.executable, *map(str, args)], cwd=str(cwd), env=env, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=timeout)
        text = (r.stdout or "") + (r.stderr or "")
        rc = r.returncode
    except subprocess.TimeoutExpired as e:
        out = e.stdout if isinstance(e.stdout, str) else ((e.stdout or b"").decode("utf-8", errors="replace"))
        err = e.stderr if isinstance(e.stderr, str) else ((e.stderr or b"").decode("utf-8", errors="replace"))
        text = out + err + f"\n[시간 초과] {int(timeout)}초를 넘겨 종료했습니다.\n"
        rc = 124
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(text, encoding="utf-8")
    tail = "\n".join(text.strip().splitlines()[-6:])
    if tail:
        print(tail)
    return rc


def report_checks(cmd: str, clip_id, checks, stats, inputs, clip_dir: Path, fixed_time=None, excluded: dict | None = None,
                  suffix: str = ""):
    """검사 결과를 contract_report_<cmd>.json 으로 저장하고 (보고서 경로, 종료코드) 를 돌려줍니다.
    excluded = {검사 id: 사유} — 그 검사는 advisory 로 표시해 종료코드에서 뺍니다(배관 시험용)."""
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
