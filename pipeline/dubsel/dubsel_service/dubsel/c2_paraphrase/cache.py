"""sqlite3 LLM 응답 캐시."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Optional


class LLMCache:
    """키 = sha256(provider, model, prompt_version, 전체 프롬프트, temperature, seed). 값 = 원문 응답.

    path 가 ":memory:" 이면 메모리 캐시. 호출마다 연결을 열고 닫아 프로세스 간에도 안전합니다(파일 캐시일 때).
    """

    def __init__(self, path):
        self.path = str(path)
        self._mem: Optional[sqlite3.Connection] = None
        if self.path == ":memory:":
            self._mem = sqlite3.connect(":memory:")
        else:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute("CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, raw TEXT NOT NULL, created REAL)")
        self.hits = 0
        self.misses = 0

    def _conn(self):
        return self._mem if self._mem is not None else sqlite3.connect(self.path)

    @staticmethod
    def make_key(provider, model, prompt_version, prompt, temperature, seed) -> str:
        payload = json.dumps([provider, model, prompt_version, prompt, temperature, seed],
                             ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[str]:
        conn = self._conn()
        try:
            row = conn.execute("SELECT raw FROM llm_cache WHERE key=?", (key,)).fetchone()
        finally:
            if self._mem is None:
                conn.close()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return row[0]

    def put(self, key: str, raw: str) -> None:
        conn = self._conn()
        try:
            conn.execute("INSERT OR REPLACE INTO llm_cache(key, raw, created) VALUES (?,?,?)",
                         (key, raw, time.time()))
            conn.commit()
        finally:
            if self._mem is None:
                conn.close()

    def close(self) -> None:
        if self._mem is not None:
            self._mem.close()
            self._mem = None
