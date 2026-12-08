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


def commit_job(channel: str, job_id: str, examples: list[dict], terms: list[dict]) -> None:
    """채널 기억에서 이 작업의 몫을 지금 것으로 바꾼다(옛 몫은 지우고 새로 씀).
    작업마다 따로 저장하므로(키 = 영어 + 작업) 한 작업이 자기 몫을 지워도 다른 작업이 확정한 것은 남는다."""
    with _store() as s:
        for kind, items in (("examples", examples), ("terms", terms)):
            ns = (kind, _chan(channel))
            for it in s.search(ns, limit=2000):
                if it.value.get("job") == job_id:
                    s.delete(ns, it.key)
            for x in items:
                s.put(ns, f"{hashlib_key(x['en'])}-{hashlib_key(job_id)}", {"en": x["en"], "ko": x["ko"],
                                                  **({"note": x["note"]} if x.get("note") else {}),
                                                  "job": job_id, "time": time.time()})
        ns = ("examples", _chan(channel))
        items_all = sorted(s.search(ns, limit=2000), key=lambda it: it.value.get("time", 0))
        for it in items_all[:-MAX_CHANNEL_EXAMPLES]:
            s.delete(ns, it.key)


def _read(kind: str, channel: str, exclude_job: str) -> list[dict]:
    with _store() as s:
        items = sorted(s.search((kind, _chan(channel)), limit=2000), key=lambda it: it.value.get("time", 0))
    latest: dict[str, dict] = {}  # 같은 영어(대소문자·띄어쓰기 무시)는 가장 최근에 확정한 것 하나만
    for it in items:
        if not it.value.get("job"):  # 834393a 판이 대화 중에 바로 쓴 옛 기록(작업 표시 없음, note 가 빠졌을 수 있음)
            continue
        if exclude_job and it.value.get("job") == exclude_job:
            continue
        latest[" ".join(str(it.value.get("en", "")).lower().split())] = it.value
    vals = sorted(latest.values(), key=lambda v: v.get("time", 0))
    return [{k: v for k, v in val.items() if k not in ("time", "job")} for val in vals]


def channel_examples(channel: str, exclude_job: str = "") -> list[dict]:
    return _read("examples", channel, exclude_job)


def channel_terms(channel: str, exclude_job: str = "") -> list[dict]:
    return _read("terms", channel, exclude_job)


def hashlib_key(text: str) -> str:
    import hashlib

    return hashlib.sha1(" ".join(text.lower().split()).encode("utf-8")).hexdigest()[:16]
