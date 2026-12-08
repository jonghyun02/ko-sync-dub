"""퓨샷 예시와 문맥 용어(수업 11.04 FewShotPromptTemplate·예시 선택기).

왜: 용어표(Knife → 나이프)는 낱말이 나오기만 하면 그 한국어를 강요한다. 캐릭터 이름이 흔한 낱말과 같으면
('Knife'라는 인물과 물건 knife) 물건까지 '나이프'가 되고, 용어표가 없으면 단서 없는 줄에서 이름이 '칼'이 된다.
그래서 이런 용어는 조건(note)을 붙여 번역 모델이 문맥으로 판단하게 하고, 사용자가 확정한 번역을 예시로 보여 준다.

예시 모음
  work/examples.json                  이 작업: 대화로 고친 줄(source=chat), 같은 채널 기억에서 온 것(source=channel)
  memory.sqlite (examples|terms, 채널)  작업을 넘어 남는 것. 같은 채널의 다음 영상(다음 화)에서 쓴다
고르기(예시 선택기): 번역할 줄과 가까운 예시만 k 개. 낱말 검색 BM25 와 뜻 검색(e5) 순위를 RRF 로 합치고
  (자막 검색과 같은 방식), 번역할 줄에 나오는 문맥 용어가 든 예시를 먼저 둔다.
"""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path

from jsonio import read_json, write_json_atomic

EX_FILE = "examples.json"
MAX_EXAMPLES = 200      # 작업 하나에 쌓아 둘 예시 상한(오래된 것부터 버림)
K = 4                   # 번역 묶음 하나에 넣을 예시 수(프롬프트 길이 때문에 작게)

_vec_cache: dict[str, object] = {}
_vec_lock = threading.Lock()


# ---------------------------------------------------------------- 용어 맞추기

def term_in(term: str, text: str) -> bool:
    """낱말 단위로(대소문자 무시) 나오는지. 'Al' 이 'also' 에 걸리지 않게."""
    term = term.strip()
    if not term:
        return False
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", text, re.IGNORECASE) is not None


def relevant_notes(notes: list[dict] | None, texts: list[str]) -> list[dict]:
    """번역할 줄에 실제로 나오는 문맥 용어만."""
    return [n for n in notes or [] if any(term_in(n["en"], t) for t in texts)]


# ---------------------------------------------------------------- 작업 예시 모음

def _key(en: str) -> str:
    return " ".join(en.lower().split())


def load(work: Path) -> list[dict]:
    return list((read_json(work / EX_FILE) or {}).get("examples") or [])


def add(work: Path, items: list[dict], source: str) -> int:
    """예시를 더한다(같은 영어 문장은 새것으로 바꿈). 더한 개수."""
    items = [{"en": str(x.get("en", "")).strip(), "ko": str(x.get("ko", "")).strip(),
              **({"note": str(x["note"]).strip()} if str(x.get("note") or "").strip() else {}),
              "source": source, "time": time.time()} for x in items]
    items = [x for x in items if x["en"] and x["ko"]]
    if not items:
        return 0
    old = load(work)
    new_keys = {_key(x["en"]) for x in items}
    kept = [x for x in old if _key(x["en"]) not in new_keys]
    merged = (kept + items)[-MAX_EXAMPLES:]
    write_json_atomic(work / EX_FILE, {"examples": merged})
    return len(items)


# ---------------------------------------------------------------- 예시 선택기

def _dense_rank(pool: list[dict], texts: list[str]) -> list[int]:
    import numpy as np

    import media_tools

    model = media_tools._get_embedder()
    if model is None:
        return []
    with _vec_lock:
        need = [x["en"] for x in pool if x["en"] not in _vec_cache]
        if need:
            for t, v in zip(need, model.encode([f"query: {t}" for t in need], normalize_embeddings=True,
                                               show_progress_bar=False)):
                _vec_cache[t] = v
        vecs = np.stack([_vec_cache[x["en"]] for x in pool])
    q = model.encode([f"query: {t}" for t in texts], normalize_embeddings=True, show_progress_bar=False)
    sims = (vecs @ q.T).max(axis=1)  # 예시마다 번역할 줄 중 가장 가까운 것
    return [int(i) for i in np.argsort(-sims)]


def select(pool: list[dict], texts: list[str], k: int = K, notes: list[dict] | None = None) -> list[dict]:
    """번역할 줄(texts)에 가까운 예시 k 개(BM25 + e5, RRF). 그 줄에 나오는 문맥 용어가 든 예시가 먼저."""
    if not pool or not texts:
        return []
    import media_tools

    hot = [n["en"] for n in relevant_notes(notes, texts)]
    first = [i for i, x in enumerate(pool) if any(term_in(h, x["en"]) for h in hot)]
    if len(pool) <= k:
        order = list(range(len(pool)))
    else:
        rankings = [media_tools._bm25_rank([{"text": x["en"]} for x in pool], " ".join(texts))]
        try:
            rankings.append(_dense_rank(pool, texts))
        except Exception as e:  # noqa: BLE001  뜻 검색이 안 되면 낱말 검색만
            print(f"[예시] 뜻 검색 실패, 낱말 검색만 씀: {e}", flush=True)
        order = [i for i, _ in media_tools.rrf_merge([r for r in rankings if r])]
        order += [i for i in range(len(pool)) if i not in order]
    picked = [i for i in order if i in first][:k]
    picked += [i for i in order if i not in picked][: k - len(picked)]
    return [{"en": pool[i]["en"], "ko": pool[i]["ko"], **({"note": pool[i]["note"]} if pool[i].get("note") else {})}
            for i in picked]


# ---------------------------------------------------------------- 채널 기억과 이어 주기

def seed_from_channel(work: Path, channel: str) -> list[dict]:
    """새 번역을 시작할 때: 같은 채널에서 사용자가 확정한 예시를 이 작업 모음에 넣고, 그 채널의 용어를 돌려준다."""
    if not channel:
        return []
    import memory

    try:
        ex = memory.channel_examples(channel)
        have = {_key(x["en"]) for x in load(work)}
        add(work, [x for x in ex if _key(x["en"]) not in have], "channel")
        return memory.channel_terms(channel)
    except Exception as e:  # noqa: BLE001  기억을 못 읽어도 번역은 한다
        print(f"[예시] 채널 기억을 못 읽음: {e}", flush=True)
        return []


def remember(work: Path, channel: str, examples: list[dict], terms: list[dict]) -> None:
    """대화로 확정한 번역(고친 줄)과 용어를 이 작업과 채널 기억에 남긴다."""
    if examples:
        add(work, examples, "chat")
    if not channel:
        return
    import memory

    try:
        if examples:
            memory.remember_examples(channel, examples)
        if terms:
            memory.remember_terms(channel, terms)
    except Exception as e:  # noqa: BLE001
        print(f"[예시] 채널 기억에 못 씀: {e}", flush=True)
