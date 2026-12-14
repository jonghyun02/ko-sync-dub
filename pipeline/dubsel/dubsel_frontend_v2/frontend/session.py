"""Run session: folders, stage status/timing, model-load counters."""
import json
import logging
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .config import config_hash

log = logging.getLogger("frontend")

SUBDIRS = ("audio", "refs", "reports", "video")


class Session:
    def __init__(self, out_dir, config: dict, run_id: str | None = None):
        self.out_dir = Path(out_dir)
        self.config = config
        self.config_hash = config_hash(config)
        self.run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        for d in SUBDIRS:
            (self.out_dir / d).mkdir(parents=True, exist_ok=True)
        self.load_counts: dict[str, int] = {}
        self.stages: dict[str, dict] = {}
        self.flags: list[str] = []

    def count_load(self, model_name: str) -> None:
        self.load_counts[model_name] = self.load_counts.get(model_name, 0) + 1

    @contextmanager
    def stage(self, name: str, required: bool = True):
        """Record status + seconds. Required stage failure re-raises (pipeline stops);
        optional stage failure is recorded and swallowed (final status PARTIAL)."""
        rec = {"status": "RUNNING", "seconds": 0.0, "required": required, "error": None}
        self.stages[name] = rec
        t0 = time.perf_counter()
        try:
            yield rec
            rec["status"] = "SUCCESS"
        except Exception as e:  # noqa: BLE001
            rec["status"] = "FAILED"
            rec["error"] = f"{type(e).__name__}: {e}"
            log.error("stage %s FAILED: %s", name, rec["error"])
            if required:
                raise
        finally:
            rec["seconds"] = round(time.perf_counter() - t0, 3)

    def final_status(self) -> str:
        failed = [s for s in self.stages.values() if s["status"] == "FAILED"]
        if any(s["required"] for s in failed):
            return "FAILED"
        return "PARTIAL" if failed else "SUCCESS"

    def save_state(self) -> None:
        p = self.out_dir / "reports" / "stages.json"
        p.write_text(json.dumps(self.stages, ensure_ascii=False, indent=2), encoding="utf-8")
