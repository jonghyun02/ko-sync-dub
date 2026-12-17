"""화자 분리 결과(diar.json)를 받아쓰기 문장에 붙입니다. 외부 라이브러리 없이 돌아서 어느 환경에서나 불러 씁니다.


<하는 일 정리>
1) 남길 화자 고르기(select_speakers): 모델은 최대 8채널을 내지만 이 판은 많아야 2명입니다. 채널마다 '낱말이 있는 시간 중
   다른 채널과 겹치지 않고 그 채널만 말한 시간'을 재서 큰 순서로 고릅니다. 낱말과 겹치지 않는 채널(웃음·잡음·음악이
   만든 가짜 화자)은 0초라 저절로 빠지고, 실제로 1명이면 1명만 남습니다. 짧은 대답만 한 사람도 MIN_SPEAKER_SEC 이상이면 남깁니다.
   빠진 채널의 구간을 가까운 사람에게 몰아 주지 않습니다(한 사람이 두 채널로 갈렸는지, 가짜인지 시간만으로는 모르기 때문).
2) 낱말마다 화자 정하기: 남긴 화자 중 낱말 구간과 가장 많이 겹치는 화자. 동률이면 앞 낱말의 화자, 겹치는 화자가 없으면
   MAX_GAP_SEC 안의 가장 가까운 구간의 화자, 그것도 없으면 앞 낱말의 화자를 따릅니다(근거 없음으로 표시).
3) 문장 나누기: 한 문장 안에서 화자가 바뀌면 바뀌는 낱말에서 나눕니다. 더빙은 한 줄을 한 목소리로 합성하기 때문입니다.
   문장 양 끝의 토막("You ready? / Yes.")은 짧아도 그대로 둡니다. 문장 가운데 A-B-A 의 B 가 한 낱말·짧은 시간이고
   B 라는 근거도 약할 때(낱말 길이의 절반도 안 겹침)만 경계 오차로 보고 A 에 붙입니다.
4) 원문 보존: 낱말을 이어 붙인 글이 원문과 (띄어쓰기 빼고) 다르면 나누지 않고 문장 전체를 다수 화자에게 줍니다.
"""

from __future__ import annotations

import re
from typing import Any

DEFAULT_SPEAKER = "SPEAKER_00"
MIN_SPEAKER_SEC = 0.3      # 이보다 적게(낱말 기준, 혼자) 말한 채널은 화자로 치지 않음
MAX_GAP_SEC = 1.0          # 겹치는 구간이 없는 낱말을 가까운 구간 화자에게 줄 때의 최대 거리
INNER_RUN_MAX_SEC = 0.6    # 문장 가운데 끼어든 토막을 경계 오차로 볼 수 있는 최대 길이
WEAK_EVIDENCE = 0.5        # 낱말 길이 대비 겹친 비율이 이보다 작으면 '근거 약함'
MIN_PIECE_SEC = 0.05       # 혼자 말한 조각의 최소 길이(TTS 가 참고 음성을 이을 때 이보다 짧은 조각은 버림)

Interval = tuple[float, float]


def _f(v: Any) -> float | None:
    """숫자로 읽고 밀리초에 맞춰 반올림합니다(2.3 - 2.0 = 0.2999… 같은 오차로 문턱을 넘나들지 않게)."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return round(x, 3) if x == x and x not in (float("inf"), float("-inf")) else None


def _ge(a: float, b: float) -> bool:
    return a >= b - 1e-6


def _union(iv: list[Interval]) -> list[Interval]:
    out: list[Interval] = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _overlap(a: float, b: float, iv: list[Interval]) -> float:
    """[a, b] 와 서로 겹치지 않는(합집합한) 구간 목록의 겹친 길이."""
    tot = 0.0
    for x, y in iv:
        if x >= b:
            break
        o = min(b, y) - max(a, x)
        if o > 0:
            tot += o
    return tot


def _gap(t: float, iv: list[Interval]) -> float:
    best = float("inf")
    for x, y in iv:
        best = min(best, 0.0 if x <= t <= y else min(abs(x - t), abs(y - t)))
    return best


def _subtract(base: list[Interval], minus: list[Interval]) -> list[Interval]:
    out: list[Interval] = []
    for a, b in base:
        cur = a
        for x, y in minus:
            if y <= cur or x >= b:
                continue
            if x > cur:
                out.append((cur, x))
            cur = max(cur, y)
            if cur >= b:
                break
        if cur < b:
            out.append((cur, b))
    return out


def _length(iv: list[Interval]) -> float:
    return sum(b - a for a, b in iv)


def load_turns(diar: dict[str, Any]) -> dict[str, list[Interval]]:
    """diar.json → {채널: 합집합한 구간 목록}. 길이 0 이하 구간은 뺍니다."""
    by: dict[str, list[Interval]] = {}
    for s in diar.get("segments") or []:
        a, b, spk = _f(s.get("start")), _f(s.get("end")), str(s.get("speaker") or "").strip()
        if a is None or b is None or b <= a or not spk:
            continue
        by.setdefault(spk, []).append((a, b))
    return {k: _union(v) for k, v in by.items()}


def _word_spans(detail: list[dict[str, Any]]) -> list[Interval]:
    spans = []
    for seg in detail:
        for w in seg.get("words") or []:
            a, b = _f(w.get("start")), _f(w.get("end"))
            if a is not None and b is not None and b > a:
                spans.append((a, b))
    return _union(spans)


def select_speakers(turns: dict[str, list[Interval]], detail: list[dict[str, Any]],
                    max_speakers: int) -> tuple[dict[str, str], dict[str, Any]]:
    """남길 채널 → SPEAKER_00.. 이름(처음 말한 순서). 두 번째 값은 판단 근거(로그·기록용)."""
    words = _word_spans(detail)
    stats: dict[str, dict[str, float]] = {}
    for spk, iv in turns.items():
        others = _union([x for k, v in turns.items() if k != spk for x in v])
        own_words = _union([(max(a, x), min(b, y)) for a, b in iv for x, y in words if min(b, y) > max(a, x)])
        # 참고 음성으로 쓸 수 있는 조각(50ms 넘는 것)만 셉니다(exclusive_windows·TTS 와 같은 기준)
        excl = [(a, b) for a, b in _subtract(own_words, others) if b - a > MIN_PIECE_SEC]
        stats[spk] = {"total_sec": round(_length(iv), 3), "word_sec": round(_length(own_words), 3),
                      "exclusive_word_sec": round(_length(excl), 3)}
    key = "exclusive_word_sec" if words else "total_sec"   # 낱말 시각이 하나도 없으면 전체 말한 시간으로
    ranked = sorted(turns, key=lambda k: (-stats[k][key], -stats[k]["total_sec"], k))
    kept = [k for k in ranked if _ge(stats[k][key], MIN_SPEAKER_SEC)][:max(1, max_speakers)]
    if not kept and ranked:
        kept = ranked[:1]
    first_word_time = {}
    for k in kept:
        hits = [max(a, x) for a, b in turns[k] for x, y in words if min(b, y) > max(a, x)]
        first_word_time[k] = min(hits) if hits else turns[k][0][0]
    order = sorted(kept, key=lambda k: first_word_time[k])
    names = {k: f"SPEAKER_{i:02d}" for i, k in enumerate(order)}
    info = {"channels": stats, "ranked_by": key, "kept": names,
            "dropped": [k for k in ranked if k not in names]}
    return names, info


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "").lower()


def _word_scores(w: dict[str, Any], kept: dict[str, list[Interval]]) -> tuple[dict[str, float], float | None, float | None]:
    a, b = _f(w.get("start")), _f(w.get("end"))
    if a is None or b is None or b <= a:
        return {}, a, b
    return {k: _overlap(a, b, iv) for k, iv in kept.items()}, a, b


def _assign_words(words: list[dict[str, Any]], kept: dict[str, list[Interval]],
                  prev_spk: str | None) -> tuple[list[str | None], list[float]]:
    """낱말마다 (화자, 근거 비율 0~1). 시각으로 정할 수 없는 낱말은 None 으로 돌려주고(근거 0),
    채우기는 assign_and_split 이 문장 안의 이웃 낱말로 합니다. 동률이면 앞 낱말(또는 앞 문장)의 화자."""
    spks: list[str | None] = []
    ev: list[float] = []
    prev = prev_spk
    for w in words:
        a, b = _f(w.get("start")), _f(w.get("end"))
        spk, e = None, 0.0
        if a is not None and b is not None and b > a:
            sc = {k: _overlap(a, b, iv) for k, iv in kept.items()}
            top = max(sc.values()) if sc else 0.0
            if top > 0:
                tied = sorted(k for k, v in sc.items() if abs(v - top) < 1e-6)
                spk = prev if prev in tied else tied[0]
                e = top / (b - a)
        if spk is None and (a is not None or b is not None):
            t = (a + b) / 2.0 if (a is not None and b is not None) else (a if a is not None else b)
            near = min(sorted(kept), key=lambda k: _gap(t, kept[k]), default=None)
            if near is not None and _gap(t, kept[near]) <= MAX_GAP_SEC:
                spk = near
        spks.append(spk)
        ev.append(e)
        prev = spk or prev
    return spks, ev


def _fill(spks: list[str | None], fallback: str) -> list[str]:
    """None 을 문장 안에서 메웁니다: 앞 낱말 화자, 맨 앞 None 들은 문장 안 첫 화자, 하나도 없으면 fallback."""
    first = next((x for x in spks if x), fallback)
    out, cur = [], first
    for x in spks:
        cur = x or cur
        out.append(cur)
    return out


def _runs(spks: list[Any]) -> list[list[int]]:
    runs: list[list[int]] = []
    for i, s in enumerate(spks):
        if runs and spks[runs[-1][0]] == s:
            runs[-1].append(i)
        else:
            runs.append([i])
    return runs


def _run_sec(words: list[dict[str, Any]], idx: list[int]) -> float:
    ts = [t for i in idx for t in (_f(words[i].get("start")), _f(words[i].get("end"))) if t is not None]
    return (max(ts) - min(ts)) if ts else 0.0


def _smooth_inner(words: list[dict[str, Any]], spks: list[str], ev: list[float]) -> list[str]:
    """문장 가운데 A-B-A 의 B 가 한 낱말·짧음·근거 약함이면 A 로. 양 끝 토막은 건드리지 않습니다."""
    spks = list(spks)
    changed = True
    while changed:
        changed = False
        runs = _runs(spks)
        for k in range(1, len(runs) - 1):
            r, left, right = runs[k], runs[k - 1], runs[k + 1]
            if spks[left[0]] != spks[right[0]] or len(r) > 1 or _run_sec(words, r) >= INNER_RUN_MAX_SEC:
                continue
            if max(ev[i] for i in r) >= WEAK_EVIDENCE:
                continue
            for i in r:
                spks[i] = spks[left[0]]
            changed = True
            break
    return spks


def _join(words: list[dict[str, Any]]) -> str:
    return " ".join(str(w.get("word") or "").strip() for w in words if str(w.get("word") or "").strip())


def _bounds(words: list[dict[str, Any]], runs: list[list[int]], s0: float | None, e0: float | None) -> list[Interval]:
    """토막마다 (시작, 끝). 시각 없는 끝은 옆 토막의 시각이나 문장 시각으로 메웁니다."""
    raw = []
    for r in runs:
        st = [x for x in (_f(words[i].get("start")) for i in r) if x is not None]
        en = [x for x in (_f(words[i].get("end")) for i in r) if x is not None]
        raw.append([min(st) if st else None, max(en) if en else None])
    if raw:
        raw[0][0] = s0 if s0 is not None else raw[0][0]
        raw[-1][1] = e0 if e0 is not None else raw[-1][1]
    for k in range(len(raw)):
        if raw[k][0] is None:
            raw[k][0] = raw[k - 1][1] if k > 0 and raw[k - 1][1] is not None else (raw[k][1] or s0 or 0.0)
        if raw[k][1] is None:
            nxt = raw[k + 1][0] if k + 1 < len(raw) else None
            raw[k][1] = nxt if nxt is not None else (e0 if e0 is not None else raw[k][0])
    return [(float(a), float(max(a, b))) for a, b in raw]


def assign_and_split(detail: list[dict[str, Any]], diar: dict[str, Any], *,
                     max_speakers: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """WhisperX 정렬 문장 [{start,end,text,words}] → 화자("speaker")를 붙이고 화자가 바뀌는 곳에서 나눈 문장 목록.

    두 번째 값은 기록용 요약(남긴 화자, 채널별 시간, 나눈 문장 수, 근거 없이 붙인 낱말 수)."""
    turns = load_turns(diar)
    names, info = select_speakers(turns, detail, max_speakers)
    kept = {names[k]: turns[k] for k in names}
    out: list[dict[str, Any]] = []
    n_split = n_noevidence = 0
    prev: str | None = None
    for idx, seg in enumerate(detail):
        words = list(seg.get("words") or [])
        s0, e0 = _f(seg.get("start")), _f(seg.get("end"))
        if not kept:
            out.append({**seg, "speaker": DEFAULT_SPEAKER, "src_index": idx})
            continue
        raw, ev = _assign_words(words, kept, prev) if words else ([], [])
        n_noevidence += sum(1 for e in ev if e <= 0)
        # 문장 전체로 본 화자: 낱말 시각이 하나도 없을 때와 메울 때의 기본값
        sc = {k: _overlap(s0, e0, iv) for k, iv in kept.items()} if (s0 is not None and e0 is not None and e0 > s0) else {}
        whole = max(sorted(sc), key=lambda k: sc[k]) if sc and max(sc.values()) > 0 else (prev or sorted(kept)[0])
        if not any(raw):
            out.append({**seg, "speaker": whole, "src_index": idx})
            prev = whole
            continue
        spks = _smooth_inner(words, _fill(raw, whole), ev)
        runs = _runs(spks)
        if len(runs) == 1 or _norm(_join(words)) != _norm(str(seg.get("text") or "")):
            if len(runs) == 1:
                spk = spks[0]
            else:  # 낱말 근거 시간이 가장 긴 화자(동률이면 먼저 나온 화자)
                dur: dict[str, float] = {}
                for w, k, e in zip(words, spks, ev):
                    a, b = _f(w.get("start")), _f(w.get("end"))
                    dur[k] = dur.get(k, 0.0) + ((b - a) * e if (a is not None and b is not None and b > a) else 0.0)
                spk = max(dict.fromkeys(spks), key=lambda k: round(dur.get(k, 0.0), 3))
            out.append({**seg, "speaker": spk, "src_index": idx})
            prev = spks[-1]
            continue
        n_split += 1
        for r, (a, b) in zip(runs, _bounds(words, runs, s0, e0)):
            ws = [words[i] for i in r]
            out.append({"start": a, "end": b, "text": _join(ws), "words": ws, "speaker": spks[r[0]],
                        "src_index": idx, "split_from": str(seg.get("text") or "").strip()})
        prev = spks[-1]
    info.update({"split_sentences": n_split, "words_without_evidence": n_noevidence,
                 "speakers": sorted(set(names.values())) or [DEFAULT_SPEAKER],
                 "kept_turns": {k: [list(x) for x in v] for k, v in kept.items()},
                 "raw_turns": {k: [list(x) for x in v] for k, v in turns.items()},
                 "channel_of": {v: k for k, v in names.items()}})
    return out, info


def speech_by_speaker(rows: list[dict[str, Any]]) -> dict[str, float]:
    """화자별 실제 말한 시간(낱말 구간 합집합, 낱말 시각이 없으면 문장 구간). 많이 말한 순서."""
    by: dict[str, list[Interval]] = {}
    for r in rows:
        spk = str(r.get("speaker") or r.get("speaker_id") or DEFAULT_SPEAKER)
        spans = [(_f(w.get("start")), _f(w.get("end"))) for w in r.get("words") or []]
        spans = [(a, b) for a, b in spans if a is not None and b is not None and b > a]
        if not spans:
            a, b = _f(r.get("start", r.get("start_sec"))), _f(r.get("end", r.get("end_sec")))
            spans = [(a, b)] if a is not None and b is not None and b > a else []
        by.setdefault(spk, []).extend(spans)
    tot = {k: round(_length(_union(v)), 2) for k, v in by.items()}
    return dict(sorted(tot.items(), key=lambda kv: -kv[1]))


def exclusive_windows(rows: list[dict[str, Any]], raw_turns: dict[str, list[Interval]], channel: str,
                      spk: str) -> list[Interval]:
    """참고 음성 후보: (그 화자로 붙은 낱말 구간) ∩ (그 화자 채널이 말한 구간) − (다른 모든 원래 채널이 말한 구간).

    다른 채널에는 버린 채널(웃음·제3자)도 들어가므로 그 소리가 섞이지 않습니다. 근거 없이 메운 낱말은 그 화자 채널
    구간과 겹치지 않아 저절로 빠집니다. 가까운 낱말(0.25초 안)은 이어 붙이고, 길이 문턱은 여기서 두지 않습니다
    (짧은 조각 여러 개를 이은 뒤 전체 길이로 판단하도록)."""
    spans = []
    for r in rows:
        if str(r.get("speaker") or r.get("speaker_id")) != spk:
            continue
        for w in r.get("words") or []:
            a, b = _f(w.get("start")), _f(w.get("end"))
            if a is not None and b is not None and b > a:
                spans.append((a, b))
    merged: list[Interval] = []
    for a, b in sorted(spans):
        if merged and a - merged[-1][1] <= 0.25:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    own = _union(raw_turns.get(channel) or [])
    mine = _union([(max(a, x), min(b, y)) for a, b in merged for x, y in own if min(b, y) > max(a, x)])
    others = _union([x for k, v in raw_turns.items() if k != channel for x in v])
    return [(round(a, 3), round(b, 3)) for a, b in _subtract(mine, others) if b - a > MIN_PIECE_SEC]
