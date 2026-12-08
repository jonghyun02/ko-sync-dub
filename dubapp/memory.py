"""에이전트 장기 기억(LangGraph Store, SQLite).

대화(단기 기억)는 작업마다 chat.json 에 있고, 여기는 작업·영상을 넘어 남는 것만 둔다.
  prefs  사용자가 더빙을 시작할 때 고른 번역 요구·입모양 설정(최근 순). "지난번처럼 해 줘"에 쓴다.
  examples|terms (채널별)  대화로 확정한 번역 예시와 용어(fewshot.py). 같은 채널의 다음 영상 번역에 쓴다.
파일은 jobs/_agent/memory.sqlite. 대화 차례마다 짧게 열고 닫는다(서버 스레드 여러 개가 같이 써도 되게).
"""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager

from langgraph.store.sqlite import SqliteStore

from config import JOBS_DIR

STORE_PATH = JOBS_DIR / "_agent" / "memory.sqlite"
PREFS = ("prefs",)
MAX_PREFS = 200


@contextmanager
def _store():
    STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SqliteStore.from_conn_string(str(STORE_PATH)) as store:
        store.setup()
        yield store


def remember_pref(video_id: str, title: str, style: str, lipsync: bool, start: int, end: int | None) -> None:
    with _store() as s:
        s.put(PREFS, f"{time.time():.3f}-{uuid.uuid4().hex[:6]}",
              {"video_id": video_id, "title": title[:120], "style": style, "lipsync": lipsync,
               "start": start, "end": end, "time": time.time()})
        items = sorted(s.search(PREFS, limit=1000), key=lambda it: it.value.get("time", 0))
        for it in items[:-MAX_PREFS]:
            s.delete(PREFS, it.key)


def recent_prefs(n: int = 5) -> list[dict]:
    with _store() as s:
        items = sorted(s.search(PREFS, limit=1000), key=lambda it: -it.value.get("time", 0))
    out = []
    for it in items[:n]:
        v = dict(it.value)
        v["when"] = time.strftime("%m-%d %H:%M", time.localtime(v.pop("time", 0)))
        out.append(v)
    return out


# ---------------------------------------------------------------- 채널별 번역 기억(퓨샷 예시·용어)
# 사용자가 대화로 확정한 번역만 남긴다. 같은 채널의 다음 영상(애니메이션 다음 화 등)에서 이름·용어가 이어지게.

MAX_CHANNEL_EXAMPLES = 100


def _chan(channel: str) -> str:
    import hashlib

    return hashlib.sha1(channel.strip().lower().encode("utf-8")).hexdigest()[:16]  # Store 이름표에 마침표 금지


def remember_examples(channel: str, items: list[dict]) -> None:
    ns = ("examples", _chan(channel))
    with _store() as s:
        for x in items:
            key = hashlib_key(x["en"])
            s.put(ns, key, {"en": x["en"], "ko": x["ko"], **({"note": x["note"]} if x.get("note") else {}),
                            "time": time.time()})
        items_all = sorted(s.search(ns, limit=1000), key=lambda it: it.value.get("time", 0))
        for it in items_all[:-MAX_CHANNEL_EXAMPLES]:
            s.delete(ns, it.key)


def channel_examples(channel: str) -> list[dict]:
    with _store() as s:
        items = sorted(s.search(("examples", _chan(channel)), limit=1000), key=lambda it: it.value.get("time", 0))
    return [{k: v for k, v in it.value.items() if k != "time"} for it in items]


def remember_terms(channel: str, entries: list[dict]) -> None:
    ns = ("terms", _chan(channel))
    with _store() as s:
        for g in entries:
            s.put(ns, hashlib_key(g["en"]), {"en": g["en"], "ko": g["ko"],
                                             **({"note": g["note"]} if g.get("note") else {}), "time": time.time()})


def channel_terms(channel: str) -> list[dict]:
    with _store() as s:
        items = sorted(s.search(("terms", _chan(channel)), limit=500), key=lambda it: it.value.get("time", 0))
    return [{k: v for k, v in it.value.items() if k != "time"} for it in items]


def hashlib_key(text: str) -> str:
    import hashlib

    return hashlib.sha1(" ".join(text.lower().split()).encode("utf-8")).hexdigest()[:16]
