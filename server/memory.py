"""에이전트 장기 기억(LangGraph Store, SQLite).

대화(단기 기억)는 작업마다 chat.json 에 있고, 여기는 작업·영상을 넘어 남는 것만 둔다.
  prefs  사용자가 더빙을 시작할 때 고른 입모양 설정과 구간(최근 순). "지난번처럼 해 줘"에 쓴다.
파일은 jobs/_agent/memory.sqlite. 대화 차례마다 짧게 열고 닫는다(서버 스레드 여러 개가 같이 써도 되게).
"""

from __future__ import annotations

import threading
import time
import uuid
from contextlib import contextmanager

from langgraph.store.sqlite import SqliteStore

from config import JOBS_DIR

STORE_PATH = JOBS_DIR / "_agent" / "memory.sqlite"
PREFS = ("prefs",)
MAX_PREFS = 200
_MEM_LOCK = threading.Lock()


@contextmanager
def _store():
    with _MEM_LOCK:
        STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with SqliteStore.from_conn_string(str(STORE_PATH)) as store:
            store.setup()
            yield store


def remember_pref(video_id: str, title: str, lipsync: bool, start: int, end: int | None) -> None:
    with _store() as s:
        s.put(PREFS, f"{time.time():.3f}-{uuid.uuid4().hex[:6]}",
              {"video_id": video_id, "title": title[:120], "lipsync": lipsync,
               "start": start, "end": end, "time": time.time()})
        items = sorted(s.search(PREFS, limit=1000), key=lambda it: float(it.value.get("time") or 0))
        for it in items[:-MAX_PREFS]:
            s.delete(PREFS, it.key)


def recent_prefs(n: int = 5) -> list[dict]:
    with _store() as s:
        items = sorted(s.search(PREFS, limit=1000), key=lambda it: -float(it.value.get("time") or 0))
    out = []
    for it in items[:n]:
        v = dict(it.value)
        v.pop("style", None)  # 예전에 남긴 번역 요구(지금은 받지 않음)
        ts = float(v.pop("time", None) or 0)
        v["when"] = time.strftime("%m-%d %H:%M", time.localtime(ts))
        out.append(v)
    return out
