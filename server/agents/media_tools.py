"""영상 바깥 정보를 가져오는 도구(시작 전 에이전트가 쓴다).

  video_meta(vid)                 제목·채널·길이·챕터·자막 유무 (yt-dlp -J, 영상별로 한 번만)
  captions(vid)                   유튜브 영어 자막(사람 자막 우선, 없으면 자동 자막) 줄 목록
  search_captions(vid, query, k)  자막에서 내용으로 구간 찾기: BM25(낱말) + 다국어 임베딩(뜻)을 RRF 로 합침

자막은 받아쓰기 전에 '어디를 더빙할지' 정하는 근거로만 쓴다. 더빙 대본은 여전히 Whisper 받아쓰기에서 나온다.
결과는 jobs/_src/<영상 id>/ 에 둔다(영상 받기 단계와 같은 폴더, 파일 이름은 겹치지 않음).
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from config import JOBS_DIR, YTDLP_CMD
from jsonio import read_json, replace_file_retry, write_json_atomic

SRC_DIR = JOBS_DIR / "_src"
META_FILE = "meta.json"
CAPTION_FILE = "captions_en.json"
WINDOW_S = 20.0          # 검색 조각 길이(초)
STRIDE_S = 10.0          # 조각을 이만큼씩 겹쳐 민다(문장이 조각 경계에 걸려도 찾게)
RRF_K = 60               # RRF 상수(Cormack et al. 2009 의 기본값)
EMBED_MODEL = "intfloat/multilingual-e5-small"   # 한국어 질문으로 영어 자막을 찾을 수 있게 다국어 모델
YTDLP_TIMEOUT_S = 90
_lock = threading.Lock()
_encode_lock = threading.Lock()
_VID_LOCK_STRIPES = tuple(threading.Lock() for _ in range(32))
_MAX_DENSE_CHUNKS = 360  # 약 1시간 분량 초과 시 CPU 임베딩 헤드오브라인 차단을 피하고 BM25 만 사용
_MAX_CAPTION_SEC = 86400.0 * 7  # 비정상 .json3 타임스탬프에 의한 과다/무한 루프 차단 상한(7일)
_embedder: Any = None
_embedder_failed_at: float = 0.0
_EMBEDDER_RETRY_S = 300.0
_STRIP_ENV_KEYS = (
    "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY",
    "LANGSMITH_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN",
)


def _vid_lock(vid: str) -> threading.Lock:
    # 고정 크기 스트라이프 락 테이블로 메모리 누적과 evict 레이스를 모두 방지
    h = 0
    for ch in vid:
        h = (h * 31 + ord(ch)) & 0xFFFFFFFF
    return _VID_LOCK_STRIPES[h % len(_VID_LOCK_STRIPES)]


def _ytdlp_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in _STRIP_ENV_KEYS:
        env.pop(k, None)
    return env


def _ytdlp_timeout() -> float:
    try:
        import llm

        left = llm.deadline_left()
        if left is not None:
            if left <= 5.0:
                raise MediaToolError("이번 대화 차례의 시간이 다 됐습니다.")
            return max(5.0, min(float(YTDLP_TIMEOUT_S), left - 5.0))
    except MediaToolError:
        raise
    except Exception:  # noqa: BLE001
        pass
    return float(YTDLP_TIMEOUT_S)


class MediaToolError(RuntimeError):
    pass


def _url(vid: str) -> str:
    return f"https://www.youtube.com/watch?v={vid}"


def _ytdlp_base() -> list[str]:
    cmd = [*YTDLP_CMD, "--no-playlist", "--no-warnings"]
    if shutil.which("node"):
        cmd += ["--js-runtimes", "node"]
    return cmd


def _vid_dir(vid: str) -> Path:
    d = SRC_DIR / vid
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- 영상 정보

def video_meta(vid: str, refresh: bool = False) -> dict:
    path = _vid_dir(vid) / META_FILE
    with _vid_lock(vid):
        saved = read_json(path)
        if saved and not refresh and not saved.get("is_live"):
            return saved
        try:
            proc = subprocess.run(
                [*_ytdlp_base(), "-J", "--skip-download", _url(vid)],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=_ytdlp_timeout(), env=_ytdlp_env(),
            )
        except subprocess.TimeoutExpired as e:
            raise MediaToolError("영상 정보를 받는 데 너무 오래 걸립니다.") from e
        except OSError as e:
            raise MediaToolError(f"yt-dlp 를 실행하지 못했습니다: {e}") from e
        if proc.returncode != 0:
            why = next((ln for ln in reversed(proc.stderr.splitlines()) if ln.startswith("ERROR")), proc.stderr[-200:])
            raise MediaToolError(f"영상 정보를 받지 못했습니다: {why[:200]}")
        try:
            info = json.loads(proc.stdout)
        except json.JSONDecodeError as e:
            raise MediaToolError("영상 정보 JSON 을 읽지 못했습니다.") from e
        subs = info.get("subtitles") or {}
        autos = info.get("automatic_captions") or {}
        meta = {
            "video_id": vid,
            "title": info.get("title") or "",
            "channel": info.get("channel") or info.get("uploader") or "",
            "duration_sec": info.get("duration"),
            "is_live": bool(info.get("is_live")),
            "chapters": [{"title": c.get("title", ""), "start_sec": round(float(c.get("start_time") or 0), 1),
                          "end_sec": round(float(c.get("end_time") or 0), 1)} for c in info.get("chapters") or []],
            "en_captions": "manual" if any(k == "en" or k.startswith("en-") for k in subs)
            else ("auto" if any(k == "en" or k.startswith("en-") for k in autos) else "none"),
            "description": (info.get("description") or "")[:600],
            "fetched": time.time(),
        }
        write_json_atomic(path, meta)
        return meta


# ---------------------------------------------------------------- 자막

def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _parse_json3(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: list[dict] = []
    for ev in data.get("events") or []:
        if not isinstance(ev, dict):
            continue
        segs = ev.get("segs")
        t_ms = _finite_float(ev.get("tStartMs"))
        if not segs or t_ms is None:
            continue
        text = "".join(str(s.get("utf8") or "") for s in segs if isinstance(s, dict)).replace("\n", " ").strip()
        if not text:
            continue
        d_ms = _finite_float(ev.get("dDurationMs")) or 0.0
        start = max(0.0, min(_MAX_CAPTION_SEC, t_ms / 1000.0))
        dur = max(0.0, min(_MAX_CAPTION_SEC - start, d_ms / 1000.0))
        end = start + dur
        if out and out[-1]["text"] == text:   # 자동 자막의 되풀이 줄
            out[-1]["end"] = max(out[-1]["end"], round(end, 2))
            continue
        out.append({"start": round(start, 2), "end": round(end, 2), "text": text})
    return out


def captions(vid: str) -> list[dict]:
    """영어 자막 줄. 없으면 빈 목록(자막 없는 영상)."""
    d = _vid_dir(vid)
    with _vid_lock(vid):
        saved = read_json(d / CAPTION_FILE)
        if saved is not None:
            return saved.get("lines") or []
        tmp = Path(tempfile.mkdtemp(dir=d, prefix="_cap_"))
        lines: list[dict] = []
        kind = "none"
        failed = False
        try:
            for flag, label in (("--write-subs", "manual"), ("--write-auto-subs", "auto")):
                cmd = [*_ytdlp_base(), "--skip-download", flag, "--sub-langs", "en,en-US,en-GB,en.*", "--sub-format", "json3",
                       "-o", str(tmp / f"{label}.%(ext)s"), _url(vid)]
                try:
                    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                       timeout=_ytdlp_timeout(), env=_ytdlp_env())
                    failed = failed or r.returncode != 0
                except (subprocess.TimeoutExpired, OSError, MediaToolError):
                    failed = True
                    continue
                files = sorted(
                    tmp.glob(f"{label}*.json3"),
                    key=lambda p: (0 if p.name.endswith(".en.json3") else 1, p.name),
                )
                for fp in files:
                    try:
                        parsed = _parse_json3(fp)
                    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                        continue
                    if parsed:
                        lines, kind = parsed, label
                        break
                if lines:
                    break
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if lines or not failed:  # 네트워크가 잠깐 끊겨 못 받은 것을 '자막 없음'으로 굳히지 않는다
            write_json_atomic(d / CAPTION_FILE, {"lines": lines, "kind": kind, "fetched": time.time()})
        return lines


# ---------------------------------------------------------------- 하이브리드 검색

def _windows(lines: list[dict]) -> list[dict]:
    cleaned: list[dict] = []
    for x in lines:
        if not isinstance(x, dict):
            continue
        text = str(x.get("text") or "").strip()
        if not text:
            continue
        s = _finite_float(x.get("start"))
        e = _finite_float(x.get("end"))
        s = max(0.0, min(_MAX_CAPTION_SEC, s if s is not None else 0.0))
        e = max(s, min(_MAX_CAPTION_SEC, e if e is not None else s))
        cleaned.append({"start": s, "end": e, "text": text})
    if not cleaned:
        return []
    ordered = sorted(cleaned, key=lambda x: x["start"])
    end_all = max(x["end"] for x in ordered)
    if end_all <= 0.0:
        return [{"start": ordered[0]["start"], "end": ordered[-1]["end"],
                 "text": " ".join(x["text"] for x in ordered)}]
    out: list[dict] = []
    n = len(ordered)
    lo = 0
    hi = 0
    t = 0.0
    while lo < n and t <= end_all:
        while lo < n and ordered[lo]["start"] < t:
            lo += 1
        if lo >= n:
            break
        if hi < lo:
            hi = lo
        while hi < n and ordered[hi]["start"] < t + WINDOW_S:
            hi += 1
        if hi > lo:
            inside = ordered[lo:hi]
            out.append({"start": inside[0]["start"], "end": max(x["end"] for x in inside),
                        "text": " ".join(x["text"] for x in inside)})
            t += STRIDE_S
        else:
            # 빈 구간은 다음 자막 시작 시각으로 바로 건너뛰어 비정상 타임스탬프에서도 O(N) 을 보장한다
            t = max(t + STRIDE_S, ordered[lo]["start"])
    return out


_TOKEN = re.compile(r"[a-z0-9']+|[가-힣]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _get_embedder():
    global _embedder, _embedder_failed_at
    with _lock:
        if _embedder is None and (time.monotonic() - _embedder_failed_at >= _EMBEDDER_RETRY_S or _embedder_failed_at == 0.0):
            try:
                from sentence_transformers import SentenceTransformer

                # GPU 는 더빙 단계가 쓰므로 검색은 CPU 로(조각 수백 개라 몇 초)
                rev = (os.environ.get("DUBAPP_EMBED_REVISION") or "").strip()
                kw: dict[str, Any] = {"device": "cpu"}
                if rev:
                    kw["revision"] = rev
                _embedder = SentenceTransformer(EMBED_MODEL, **kw)
            except Exception as e:  # noqa: BLE001  모델을 못 받으면 낱말 검색만(5분 뒤 재시도)
                print(f"[검색] 임베딩 모델을 못 불러와 낱말 검색만 씁니다: {e}", flush=True)
                _embedder_failed_at = time.monotonic()
        return _embedder


def _dense_rank(vid: str, chunks: list[dict], query: str) -> list[int]:
    import numpy as np

    if len(chunks) > _MAX_DENSE_CHUNKS:
        return []
    model = _get_embedder()
    if model is None:
        return []
    cache = _vid_dir(vid) / "captions_e5.npy"
    vecs = None
    with _vid_lock(vid):
        if cache.is_file():
            try:
                loaded = np.load(cache)
                if getattr(loaded, "ndim", 0) == 2 and loaded.shape[0] == len(chunks):
                    vecs = loaded
            except Exception:  # noqa: BLE001
                cache.unlink(missing_ok=True)
                vecs = None
        if vecs is None:
            try:
                import llm

                if llm.deadline_left() is not None and llm.deadline_left() < 15.0:
                    return []
            except Exception:  # noqa: BLE001
                pass
            with _encode_lock:
                vecs = model.encode([f"passage: {c['text']}" for c in chunks], normalize_embeddings=True,
                                    batch_size=32, show_progress_bar=False)
            tmp = cache.with_name(f"{cache.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                with open(tmp, "wb") as f:
                    np.save(f, vecs)
                replace_file_retry(tmp, cache)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
    with _encode_lock:
        q = model.encode([f"query: {query}"], normalize_embeddings=True)[0]
    if getattr(vecs, "ndim", 0) != 2 or vecs.shape[1] != q.shape[0]:
        with _vid_lock(vid):
            try:
                cache.unlink(missing_ok=True)
            except OSError:
                pass
        return []
    sims = vecs @ q
    return [int(i) for i in np.argsort(-sims)]


def _bm25_rank(chunks: list[dict], query: str) -> list[int]:
    corpus = [_tokens(c["text"]) or ["_"] for c in chunks]
    q = _tokens(query)
    if not q:
        return []
    try:
        from rank_bm25 import BM25Plus

        scores = BM25Plus(corpus).get_scores(q)
        # BM25Plus 는 매칭 없는 문서에도 delta 가산이 있으므로 실제 겹치는 토큰이 있는 문서만 반환
        q_set = set(q)
        matched = [i for i, doc in enumerate(corpus) if q_set.intersection(doc)]
        return sorted(matched, key=lambda i: -scores[i])
    except ImportError:
        q_set = set(q)
        scored = [(sum(1 for tok in doc if tok in q_set), i) for i, doc in enumerate(corpus)]
        scored = [(sc, i) for sc, i in scored if sc > 0]
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [i for _, i in scored]


def rrf_merge(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: 점수 크기가 다른 검색기들을 순위만으로 합친다. score = Σ 1/(k + rank)."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            score[idx] = score.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(score.items(), key=lambda kv: -kv[1])


def search_captions(vid: str, query: str, k: int = 5) -> dict:
    lines = captions(vid)
    if not lines:
        return {"found": False, "reason": "이 영상에는 영어 자막이 없어 내용으로 찾을 수 없습니다.", "hits": []}
    chunks = _windows(lines)
    if not chunks:
        return {"found": False, "reason": "자막 시각 정보가 없어 구간을 찾을 수 없습니다.", "hits": []}
    sparse = _bm25_rank(chunks, query)
    try:
        dense = _dense_rank(vid, chunks, query)
    except Exception as e:  # noqa: BLE001
        print(f"[검색] 임베딩 검색 실패(BM25 만 사용): {e}", flush=True)
        dense = []
    merged = rrf_merge([r for r in (sparse, dense) if r])
    hits = []
    taken: list[tuple[float, float]] = []
    for idx, sc in merged:
        c = chunks[idx]
        if any(not (c["end"] <= a or c["start"] >= b) for a, b in taken):
            continue  # 겹치는 조각은 하나만
        taken.append((c["start"], c["end"]))
        hits.append({"start_sec": round(c["start"], 1), "end_sec": round(c["end"], 1), "text": c["text"][:300],
                     "score": round(sc, 4), "by": [n for n, r in (("bm25", sparse), ("dense", dense)) if idx in r[:10]]})
        if len(hits) >= max(1, min(int(k), 10)):
            break
    return {"found": bool(hits), "hits": hits, "searched_chunks": len(chunks),
            "methods": ["bm25"] + (["dense"] if dense else [])}


def fmt(sec: float | None) -> str:
    if sec is None or (isinstance(sec, float) and math.isnan(sec)):
        return "?"
    sec = int(sec)
    return f"{sec // 60}:{sec % 60:02d}"
