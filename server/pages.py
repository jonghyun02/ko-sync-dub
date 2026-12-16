"""서버가 보여 주는 웹 화면(HTML·CSS): 결과 재생 화면(/play/…)과 다 만든 더빙 목록(/).

token 은 결과 주소에 붙는 비밀 값(?t=)으로, server.py 가 만들어 넘겨줍니다.
"""

from __future__ import annotations

import html
import socket
import time

from config import JOB_ID_RE, JOBS_DIR, SUBS_FILE, job_vid, result_name, video_url
from jsonio import read_json

PAGE_CSS = """
:root{color-scheme:dark}*{box-sizing:border-box}
body{margin:0;background:#0f0f10;color:#e8e8ea;font:15px/1.5 system-ui,-apple-system,"Malgun Gothic",sans-serif}
a{color:#8ab4ff;text-decoration:none}a:hover{text-decoration:underline}
.wrap{max-width:1100px;margin:0 auto;padding:20px 20px 40px}
h1{font-size:19px;margin:0 0 4px;font-weight:650}.meta{color:#9a9aa2;font-size:13px;margin-bottom:14px}
video{display:block;width:100%;max-height:78vh;background:#000;border-radius:10px}
.links{display:flex;gap:16px;flex-wrap:wrap;margin-top:12px;font-size:14px}
.top{display:flex;justify-content:space-between;align-items:baseline;gap:12px;margin-bottom:16px}
ul.list{list-style:none;margin:0;padding:0;display:grid;gap:8px}
ul.list li{background:#1a1a1d;border-radius:10px;padding:12px 14px}
ul.list .t{font-weight:600}ul.list .m{color:#9a9aa2;font-size:13px}
.empty{color:#9a9aa2;padding:30px 0}
"""
#결과 나온 후 보여주는 웹페이지 화면 CSS, 다 만든 더빙 목록 화면 CSS


def page(title: str, body: str) -> bytes:
    return (f'<!doctype html><html lang="ko"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>'
            f"<style>{PAGE_CSS}</style></head><body><div class=\"wrap\">{body}</div></body></html>").encode("utf-8")


def fmt_sec(sec) -> str: #초 변환용, 75 -> 1:15, 3675 -> 1:01:15
    sec = max(0, int(sec or 0))
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def job_info(job_id: str, lipsync: bool) -> dict:
    job_dir = JOBS_DIR / job_id
    job = read_json(job_dir / "job.json") or {}
    st = read_json(job_dir / "state.json") or {}
    start, end = job.get("start", 0), job.get("end")
    source = f"{video_url(job_vid(job_id) or '')}&t={int(start or 0)}s"
    return {"title": st.get("title") or job_id, "range": f"{fmt_sec(start)}~{fmt_sec(end) if end else '끝'}",
            "lipsync": lipsync, "source": source}


def play_page(job_id: str, name: str, token: str, subs: bool = False) -> bytes: #결과 재생 화면 제작
    lipsync = name == result_name(True)
    info = job_info(job_id, lipsync)
    media = f"/media/{job_id}/{name}?t={token}"
    track = (f'<track kind="subtitles" srclang="ko" label="한국어" src="{html.escape(f"/media/{job_id}/{SUBS_FILE}?t={token}")}"'
             + (" default" if subs else "") + ">")
    meta = f"{info['range']} · 입모양 {'O' if lipsync else 'X'}"
    body = (f'<h1>{html.escape(info["title"])}</h1><div class="meta">{html.escape(meta)}</div>'
            f'<video src="{html.escape(media)}" controls autoplay playsinline>{track}</video>'
            f'<div class="links"><a href="{html.escape(media)}&amp;dl=1">영상 파일 받기</a>'
            f'<a href="{html.escape(info["source"])}" target="_blank" rel="noopener noreferrer">원본 영상</a>'
            f'<a href="/">더빙 목록</a></div>')
    return page(f"{info['title']} · 한국어 더빙", body)


def index_page(token: str, top_extra: str = "") -> bytes: #더빙 목록 화면, 200개까지 보여주게 제작. top_extra: 시연판의 확장 받기 링크(HTML)
    items = []
    for d in JOBS_DIR.iterdir() if JOBS_DIR.is_dir() else []:
        if not (d.is_dir() and JOB_ID_RE.match(d.name)):
            continue
        for lipsync in (True, False):
            f = d / result_name(lipsync)
            try:
                items.append((f.stat().st_mtime, d.name, lipsync))
            except OSError:
                continue
    items.sort(reverse=True)
    rows = []
    for mtime, job_id, lipsync in items[:200]:
        info = job_info(job_id, lipsync)
        href = f"/play/{job_id}/{result_name(lipsync)}?t={token}"
        made = time.strftime("%m-%d %H:%M", time.localtime(mtime))
        rows.append(f'<li><a class="t" href="{html.escape(href)}">{html.escape(info["title"])}</a>'
                    f'<div class="m">{html.escape(info["range"])} · 입모양 {"O" if lipsync else "X"} · {made}</div></li>')
    listing = f'<ul class="list">{"".join(rows)}</ul>' if rows else '<div class="empty">아직 다 만든 더빙이 없습니다.</div>'
    body = f'<div class="top"><h1>한국어 더빙 결과 · {html.escape(socket.gethostname())}</h1>{top_extra}</div>{listing}'
    return page("한국어 더빙 결과", body)
