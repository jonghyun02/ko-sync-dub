"""실행 로그·출력 자동 저장.

사용:
    with RunContext("analyze", args, cfg, run_tag="t1", inputs=[path1]) as rc:
        with rc.stage("c1.mask", n_items=3):
            for seg in segs:
                with rc.item(seg_id=seg.seg_id, catch=True):   # 세그먼트 단위 오류는 기록 후 계속
                    ...
        rc.write_output("03_analysis.json", obj)

실행 폴더: <RUNS_DIR>/<YYYYMMDD-HHMMSS>_<명령>_<run_tag>/
"""
from __future__ import annotations

import contextlib
import contextvars
import datetime as _dt
import functools
import importlib.metadata
import importlib.util
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Optional

from .config import repo_root
from .hashing import sha256_bytes, sha256_file

SCHEMA = "pstts.runlog.v1"
PACKAGES = ["torch", "transformers", "unbabel-comet", "kiwipiepy", "panphon", "silero-vad",
            "numpy", "scipy", "pydantic", "PyYAML", "pytest"]
_THIS_FILE = os.path.normcase(os.path.abspath(__file__))

_current_run: contextvars.ContextVar[Optional["RunContext"]] = contextvars.ContextVar("dubsel_run", default=None)
_item_var: contextvars.ContextVar[dict] = contextvars.ContextVar("dubsel_item", default={})
_stage_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("dubsel_stage", default=None)


def current_run() -> Optional["RunContext"]:
    """현재 활성 RunContext (없으면 None)."""
    return _current_run.get()


def runs_dir_default() -> Path:
    """RUNS_DIR 환경변수, 없으면 저장소의 runs/."""
    env = os.environ.get("RUNS_DIR")
    return Path(env) if env else repo_root() / "runs"


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _short(value: Any, limit: int = 500) -> str:
    s = value if isinstance(value, str) else repr(value)
    return s if len(s) <= limit else s[:limit] + f"...(+{len(s) - limit}자)"


def _safe_name(s: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", s)


class _Tee:
    """스트림 내용을 원래 스트림과 파일에 동시에 씁니다."""

    def __init__(self, original, fileobj):
        self._orig = original
        self._file = fileobj

    def write(self, s):
        try:
            self._orig.write(s)
        except Exception:
            pass
        try:
            self._file.write(s)
            self._file.flush()
        except Exception:
            pass
        return len(s)

    def flush(self):
        for f in (self._orig, self._file):
            try:
                f.flush()
            except Exception:
                pass

    def __getattr__(self, name):
        return getattr(self._orig, name)


class _ItemFilter(logging.Filter):
    """로그 레코드에 현재 item 식별자 문자열을 붙입니다."""

    def filter(self, record: logging.LogRecord) -> bool:
        it = _item_var.get()
        ids = []
        if it.get("seg_id") is not None:
            ids.append(str(it["seg_id"]))
        if it.get("cand_id") is not None:
            ids.append(str(it["cand_id"]))
        record.item_ids = f"[{'/'.join(ids)}] " if ids else ""
        return True


class _ItemCtx:
    """rc.item(...) 컨텍스트 매니저. catch=True 면 예외를 기록하고 삼킵니다(그 항목만 실패 처리)."""

    def __init__(self, rc: "RunContext", seg_id=None, cand_id=None, catch: bool = False, **inputs):
        self.rc = rc
        self.seg_id = seg_id
        self.cand_id = cand_id
        self.catch = catch
        self.inputs = inputs
        self.failed = False
        self.error: Optional[BaseException] = None
        self._token = None

    def __enter__(self):
        prev = _item_var.get()
        ctx = dict(prev)
        if self.seg_id is not None:
            ctx["seg_id"] = self.seg_id
        if self.cand_id is not None:
            ctx["cand_id"] = self.cand_id
        merged_inputs = dict(prev.get("inputs", {}))
        merged_inputs.update(self.inputs)
        ctx["inputs"] = merged_inputs
        self._token = _item_var.set(ctx)
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc is None:
                return False
            if not hasattr(exc, "_dubsel_ctx"):
                try:
                    exc._dubsel_ctx = dict(_item_var.get())
                except Exception:
                    pass
            if self.catch and isinstance(exc, Exception):
                self.failed = True
                self.error = exc
                self.rc._record_error(exc, tb, skipped=True)
                return True
            return False
        finally:
            _item_var.reset(self._token)


class _StageCtx:
    def __init__(self, rc: "RunContext", name: str, n_items: Optional[int] = None):
        self.rc = rc
        self.name = name
        self.n_items = n_items
        self.n_errors = 0
        self._t0 = 0.0
        self._token = None
        self.record: dict = {}

    def __enter__(self):
        self._t0 = time.perf_counter()
        self.record = {"name": self.name, "status": "ok", "duration_s": 0.0, "n_items": self.n_items, "n_errors": 0}
        self.rc._stages.append(self.record)
        self._token = _stage_var.set(self.name)
        self.rc._emit("stage_start", "INFO", f"단계 시작: {self.name}", stage=self.name,
                      data={"n_items": self.n_items})
        return self

    def set_items(self, n: int) -> None:
        self.n_items = n
        self.record["n_items"] = n

    def __exit__(self, exc_type, exc, tb):
        dur = time.perf_counter() - self._t0
        errs_before = self.record.get("_err0", 0)
        n_err = self.rc._stage_errors.get(self.name, 0)
        status = "ok"
        if exc is not None:
            if not getattr(exc, "_dubsel_recorded", False):
                self.rc._record_error(exc, tb, skipped=False)
                n_err = self.rc._stage_errors.get(self.name, 0)
            status = "failed"
        elif n_err:
            status = "partial"
        self.record.update({"status": status, "duration_s": round(dur, 3), "n_errors": n_err,
                            "n_items": self.n_items})
        self.rc._emit("stage_end", "INFO" if exc is None else "ERROR",
                      f"단계 종료: {self.name} ({status}, {dur:.3f}s)", stage=self.name,
                      data={"status": status, "duration_s": round(dur, 3), "n_items": self.n_items,
                            "n_errors": n_err})
        _stage_var.reset(self._token)
        return False


class RunContext:
    """실행 1회 = 폴더 1개. 로거 설정, env/inputs 기록, 종료 시 summary.json 작성."""

    def __init__(self, name: str, args: Any = None, cfg: Any = None, *, run_tag: str = "",
                 runs_dir=None, inputs=None, log_level: str = "INFO", config_path=None):
        self.name = name
        self.args = args
        self.cfg = cfg
        self.run_tag = run_tag or ""
        self.runs_dir = Path(runs_dir) if runs_dir is not None else runs_dir_default()
        self.log_level = getattr(logging, str(log_level).upper(), logging.INFO)
        self.run_dir: Path = Path()
        self.outputs_dir: Path = Path()
        self._inputs: list[dict] = []
        self._pending_inputs = list(inputs or [])
        self._stages: list[dict] = []
        self._stage_errors: dict[str, int] = {}
        self._errors: list[dict] = []
        self._warning_counts: dict[str, int] = {}
        self._manifest: list[dict] = []
        self._extra: dict = {}
        self._lock = threading.RLock()
        self._started = 0.0
        self._started_at = ""
        self._handlers: list = []
        self._orig_streams: tuple = ()
        self._files: list = []
        self._token = None
        self._status_override: Optional[str] = None

    # ---------------- 수명 주기 ----------------
    def __enter__(self) -> "RunContext":
        self._create_dir()
        self._started = time.perf_counter()
        self._started_at = _now_iso()
        self._setup_streams()
        self._setup_logging()
        self._token = _current_run.set(self)
        self._write_env()
        for p in self._pending_inputs:
            self.add_input(p, _write=False)
        self._write_inputs()
        try:
            (self.runs_dir / f"LATEST_{_safe_name(self.name)}.txt").write_text(str(self.run_dir), encoding="utf-8")
        except OSError:
            pass
        self._emit("run_start", "INFO", f"실행 시작: {self.name}", data={"run_dir": str(self.run_dir)})
        return self

    def __exit__(self, exc_type, exc, tb):
        failed = False
        if exc is not None:
            is_exit_ok = isinstance(exc, SystemExit) and exc.code in (None, 0)
            if not is_exit_ok:
                failed = True
                if not getattr(exc, "_dubsel_recorded", False):
                    self._record_error(exc, tb, skipped=False)
        status = "failed" if failed else ("partial" if self._errors else "ok")
        if self._status_override and not failed:
            status = self._status_override
        dur = time.perf_counter() - self._started
        summary = {
            "schema": SCHEMA,
            "status": status,
            "started_at": self._started_at,
            "ended_at": _now_iso(),
            "duration_s": round(dur, 3),
            "stages": [{k: v for k, v in s.items() if not k.startswith("_")} for s in self._stages],
            "warning_counts": dict(self._warning_counts),
            "errors": list(self._errors),
            "outputs": [m["path"] for m in self._manifest],
        }
        if self._extra:
            summary["extra"] = self._extra
        self._emit("run_end", "ERROR" if failed else "INFO", f"실행 종료: {self.name} ({status}, {dur:.3f}s)",
                   data={"status": status})
        self._teardown_logging()
        self._teardown_streams()
        (self.run_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        self.summary = summary
        _current_run.reset(self._token)
        for f in self._files:
            try:
                f.close()
            except Exception:
                pass
        return False

    # ---------------- 폴더·로깅 ----------------
    def _create_dir(self) -> None:
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        base = f"{stamp}_{_safe_name(self.name)}" + (f"_{_safe_name(self.run_tag)}" if self.run_tag else "")
        d = self.runs_dir / base
        n = 1
        while True:
            try:
                d.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                n += 1
                d = self.runs_dir / f"{base}-{n}"
        self.run_dir = d
        self.outputs_dir = d / "outputs"
        self.outputs_dir.mkdir()
        (d / "errors").mkdir()

    def _setup_streams(self) -> None:
        out = open(self.run_dir / "stdout.txt", "w", encoding="utf-8", newline="\n")
        err = open(self.run_dir / "stderr.txt", "w", encoding="utf-8", newline="\n")
        self._files += [out, err]
        self._orig_streams = (sys.stdout, sys.stderr)
        sys.stdout = _Tee(sys.stdout, out)
        sys.stderr = _Tee(sys.stderr, err)
        self._tee = (sys.stdout, sys.stderr)

    def _teardown_streams(self) -> None:
        try:
            # 다른 곳에서 교체했다면 건드리지 않습니다
            if sys.stdout is self._tee[0]:
                sys.stdout = self._orig_streams[0]
            if sys.stderr is self._tee[1]:
                sys.stderr = self._orig_streams[1]
        except Exception:
            pass

    def _setup_logging(self) -> None:
        logger = logging.getLogger("dubsel")
        self._logger = logger
        self._old_level = logger.level
        logger.setLevel(min(self.log_level, logging.DEBUG) if self.log_level <= logging.DEBUG else self.log_level)
        fh = logging.FileHandler(self.run_dir / "run.log", encoding="utf-8")
        fh.setLevel(self.log_level)
        fh.addFilter(_ItemFilter())
        fh.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)s | %(module)s:%(funcName)s:%(lineno)d | %(item_ids)s%(message)s"))
        logger.addHandler(fh)
        self._handlers.append(fh)
        # 콘솔(stdout tee)에도 출력
        sh = logging.StreamHandler(sys.stdout)
        sh.setLevel(self.log_level)
        sh.addFilter(_ItemFilter())
        sh.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)s | %(module)s:%(funcName)s:%(lineno)d | %(item_ids)s%(message)s"))
        logger.addHandler(sh)
        self._handlers.append(sh)
        self._propagate_old = logger.propagate

    def _teardown_logging(self) -> None:
        for h in self._handlers:
            try:
                self._logger.removeHandler(h)
                h.close()
            except Exception:
                pass
        self._handlers.clear()
        self._logger.setLevel(self._old_level)

    # ---------------- 이벤트 ----------------
    def _caller(self) -> tuple[str, str, int]:
        f = sys._getframe(1)
        while f is not None:
            fn = os.path.normcase(os.path.abspath(f.f_code.co_filename))
            if fn != _THIS_FILE and "contextlib" not in fn and "functools" not in fn:
                return Path(f.f_code.co_filename).stem, f.f_code.co_name, f.f_lineno
            f = f.f_back
        return "?", "?", 0

    def _emit(self, event: str, level: str, msg: str, *, stage: Optional[str] = None,
              data: Optional[dict] = None, caller: Optional[tuple] = None) -> None:
        module, func, line = caller or self._caller()
        it = _item_var.get()
        rec = {
            "t": _now_iso(), "level": level, "event": event,
            "stage": stage if stage is not None else _stage_var.get(),
            "module": module, "func": func, "line": line,
            "seg_id": it.get("seg_id"), "cand_id": it.get("cand_id"),
            "msg": msg, "data": data or {},
        }
        with self._lock:
            with open(self.run_dir / "events.jsonl", "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    # ---------------- 공개 API ----------------
    def stage(self, name: str, n_items: Optional[int] = None) -> _StageCtx:
        return _StageCtx(self, name, n_items)

    def item(self, seg_id=None, cand_id=None, *, catch: bool = False, **inputs) -> _ItemCtx:
        return _ItemCtx(self, seg_id=seg_id, cand_id=cand_id, catch=catch, **inputs)

    def info(self, msg: str, *args) -> None:
        logging.getLogger("dubsel").info(msg, *args, stacklevel=2)

    def warn(self, code: str, msg: str = "", **data) -> None:
        """경고 기록: warning_counts 증가, run.log·events.jsonl 에 기록."""
        key = code.split(":", 1)[0]
        with self._lock:
            self._warning_counts[key] = self._warning_counts.get(key, 0) + 1
        text = f"{code} {msg}".strip()
        logging.getLogger("dubsel").warning(text, stacklevel=2)
        self._emit("warning", "WARNING", text, data=dict(data, code=code))

    def add_input(self, path, *, _write: bool = True) -> None:
        p = Path(path)
        entry = {"path": str(p), "bytes": None, "sha256": None}
        try:
            if p.is_file():
                entry["bytes"] = p.stat().st_size
                entry["sha256"] = sha256_file(p)
        except OSError:
            pass
        self._inputs.append(entry)
        if _write:
            self._write_inputs()

    def set_extra(self, key: str, value: Any) -> None:
        """summary.json 의 extra 항목에 추가 정보를 넣습니다(단계 스크립트의 테스트 결과 등)."""
        self._extra[key] = value

    def set_status(self, status: str) -> None:
        """예외 없이 끝났지만 일부 항목이 건너뛰어졌음을 표시(예: 'partial')."""
        self._status_override = status

    def write_output(self, rel_path: str, obj_or_bytes, stage: Optional[str] = None) -> Path:
        """outputs/<rel_path> 에 저장하고 manifest 에 올립니다. dict/list 는 JSON, str 은 UTF-8 텍스트."""
        dest = self.outputs_dir / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(obj_or_bytes, (bytes, bytearray)):
            data = bytes(obj_or_bytes)
        elif isinstance(obj_or_bytes, str):
            data = obj_or_bytes.encode("utf-8")
        else:
            data = (json.dumps(obj_or_bytes, ensure_ascii=False, indent=2, default=str) + "\n").encode("utf-8")
        dest.write_bytes(data)
        self._register_output(dest, rel_path, stage)
        return dest

    def copy_output(self, path, rel_path: Optional[str] = None, stage: Optional[str] = None) -> Path:
        """다른 경로의 산출물을 outputs/ 로 사본을 둡니다."""
        src = Path(path)
        rel = rel_path or src.name
        dest = self.outputs_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        self._register_output(dest, rel, stage)
        return dest

    def register_output(self, rel_path: str, stage: Optional[str] = None) -> None:
        """outputs/ 안에 다른 프로세스가 이미 만든 파일(pytest 결과 등)을 manifest 에 올립니다."""
        self._register_output(self.outputs_dir / rel_path, rel_path, stage)

    # ---------------- 내부 기록 ----------------
    def _register_output(self, dest: Path, rel_path: str, stage: Optional[str]) -> None:
        rel = rel_path.replace("\\", "/")
        entry = {"path": rel, "bytes": dest.stat().st_size, "sha256": sha256_file(dest),
                 "written_by_stage": stage if stage is not None else _stage_var.get()}
        with self._lock:
            self._manifest = [m for m in self._manifest if m["path"] != rel] + [entry]
            (self.outputs_dir / "manifest.json").write_text(
                json.dumps(self._manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        self._emit("output_written", "INFO", f"산출물 저장: {rel}", data={"path": rel, "bytes": entry["bytes"]})

    def _write_inputs(self) -> None:
        (self.run_dir / "inputs.json").write_text(
            json.dumps(self._inputs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    def _write_env(self) -> None:
        pk = {}
        for p in PACKAGES:
            try:
                pk[p] = importlib.metadata.version(p)
            except importlib.metadata.PackageNotFoundError:
                pk[p] = None
        gpu = {"available": False, "name": None, "memory_gb": None}
        if pk.get("torch"):
            try:
                import torch  # noqa: WPS433
                if torch.cuda.is_available():
                    props = torch.cuda.get_device_properties(0)
                    gpu = {"available": True, "name": props.name, "memory_gb": round(props.total_memory / 1e9, 2)}
            except Exception as e:  # torch 로드 실패는 기록만
                gpu = {"available": False, "name": None, "memory_gb": None, "error": _short(e, 200)}
        try:
            colab = importlib.util.find_spec("google.colab") is not None
        except (ImportError, ValueError):
            colab = False
        commit = None
        try:
            r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root(), capture_output=True, text=True,
                               timeout=10)
            if r.returncode == 0:
                commit = r.stdout.strip()
        except Exception:
            pass
        args = self.args
        if args is not None and not isinstance(args, (dict, list, str)):
            args = {k: v for k, v in vars(args).items() if k != "func"} if hasattr(args, "__dict__") else str(args)
        env = {
            "os": platform.platform(), "python": sys.version, "packages": pk, "gpu": gpu,
            "git_commit": commit,
            "config_hash": getattr(self.cfg, "config_hash", None),
            "argv": list(sys.argv), "args": args,
            "environment": "colab" if colab else "local",
            "runs_dir": str(self.runs_dir),
        }
        (self.run_dir / "env.json").write_text(
            json.dumps(env, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")

    def _record_error(self, exc: BaseException, tb, skipped: bool) -> None:
        """오류를 summary.errors, errors/<n>_<stage>.txt, run.log, events.jsonl 에 남깁니다."""
        ctx = getattr(exc, "_dubsel_ctx", None) or dict(_item_var.get())
        stage = _stage_var.get() or "-"
        frames = traceback.extract_tb(tb if tb is not None else exc.__traceback__)
        root = str(repo_root()).lower()
        proj = [f for f in frames if os.path.abspath(f.filename).lower().startswith(root)
                and os.path.normcase(os.path.abspath(f.filename)) != _THIS_FILE]
        where = (proj or list(frames) or [None])[-1]
        module = Path(where.filename).stem if where else "?"
        func = where.name if where else "?"
        line = where.lineno if where else 0
        with self._lock:
            n = len(self._errors) + 1
            fname = f"{n}_{_safe_name(stage)}.txt"
            inputs = ctx.get("inputs", {}) if ctx else {}
            body = [f"단계: {stage}", f"오류: {type(exc).__name__}: {exc}",
                    f"위치: {module}:{func}:{line}",
                    f"seg_id: {ctx.get('seg_id') if ctx else None}", f"cand_id: {ctx.get('cand_id') if ctx else None}",
                    "입력 요약:"]
            body += [f"  {k} = {_short(v)}" for k, v in inputs.items()] or ["  (없음)"]
            body += ["", "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))]
            (self.run_dir / "errors" / fname).write_text("\n".join(body), encoding="utf-8", newline="\n")
            rec = {"stage": stage, "module": module, "func": func, "line": line,
                   "seg_id": ctx.get("seg_id") if ctx else None, "cand_id": ctx.get("cand_id") if ctx else None,
                   "type": type(exc).__name__, "msg": _short(str(exc)), "traceback_file": f"errors/{fname}",
                   "skipped": bool(skipped)}
            self._errors.append(rec)
            self._stage_errors[stage] = self._stage_errors.get(stage, 0) + 1
        try:
            exc._dubsel_recorded = True
        except Exception:
            pass
        text = f"{type(exc).__name__}: {exc}"
        # 단계 바깥에서 기록될 때도 오류가 난 시점의 seg_id/cand_id 를 로그에 붙입니다
        token = _item_var.set(dict(ctx) if ctx else {})
        try:
            logging.getLogger("dubsel").error(f"[{module}:{func}:{line}] {text}")
            self._emit("error", "ERROR", text, data=rec, caller=(module, func, line))
        finally:
            _item_var.reset(token)


def stage(name: str, n_items: Optional[int] = None):
    """@stage("c2.validate") 데코레이터. 활성 RunContext 가 없으면 그냥 호출합니다."""

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            rc = current_run()
            if rc is None:
                return fn(*a, **kw)
            with rc.stage(name, n_items):
                return fn(*a, **kw)

        return wrapper

    return deco
