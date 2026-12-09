"""더빙 도구를 MCP 서버로 내놓는다(stdio). Claude Code·Claude Desktop 같은 MCP 클라이언트가
확장 프로그램 대신 더빙을 시작하고, 대본을 보고, 대본 대화를 할 수 있다.

    dubpipe\\.venv\\Scripts\\python.exe dubapp\\mcp_server.py        (dubapp 서버 start_server.cmd 가 켜져 있어야 함)

Claude Code 에 붙이기:
    claude mcp add dubapp -- D:\\project\\ko-sync-dub\\dubpipe\\.venv\\Scripts\\python.exe D:\\project\\ko-sync-dub\\dubapp\\mcp_server.py

HTTP 로 띄우기(도커 compose 의 mcp 서비스, 더빙 서버와 다른 컨테이너):
    python mcp_server.py --http [--host 0.0.0.0] [--port 8766]      (더빙 서버 주소는 DUBAPP_URL, 예: http://dub:8765)
    claude mcp add --transport http dubapp http://127.0.0.1:8766/mcp

도구는 더빙 서버(기본 127.0.0.1:PORT)의 HTTP API 를 부르는 얇은 겉이라, 대본 확인 관문·잠금·차례 같은 규칙은
확장에서 쓸 때와 똑같이 서버가 지킨다. 자막 검색·음절 세기는 서버 없이 바로 한다.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcp.server.mcpserver import MCPServer  # noqa: E402

from config import PORT  # noqa: E402

# 더빙 서버 주소. 같은 PC 면 127.0.0.1, compose 안 다른 컨테이너에서는 서비스 이름(http://dub:8765)
BASE = os.environ.get("DUBAPP_URL", f"http://127.0.0.1:{PORT}").rstrip("/")

mcp = MCPServer(
    "dubapp",
    instructions=("영어 유튜브·쇼츠·인스타 릴스를 한국어로 더빙하는 로컬 서버의 도구. start_dub 로 시작하면 대본까지 만들고 "
                  "멈춘다. get_script 로 대본을 보고 script_chat 으로 고친 뒤, script_chat 에 '이대로 만들어'라고 하면 "
                  "목소리·입모양을 만든다. job_status 로 진행을 본다."),
)


def _http(method: str, path: str, body: dict | None = None, timeout: float = 30) -> dict:
    data = json.dumps(body or {}).encode("utf-8") if method == "POST" else None
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Content-Type": "application/json", "X-Dubapp": "1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as e:
        try:
            return {"error": json.loads(e.read().decode("utf-8")).get("error", str(e)), "http": e.code}
        except Exception:  # noqa: BLE001
            return {"error": str(e), "http": e.code}
    except urllib.error.URLError as e:
        return {"error": f"dubapp 서버({BASE})에 닿지 않습니다. start_server.cmd(도커면 docker compose up)로 켜 주세요. ({e.reason})"}


def _brief(st: dict) -> dict:
    keep = ("job_id", "lipsync", "state", "percent", "stage_label", "detail", "error", "result_url", "play_url",
            "position", "note")
    return {k: st[k] for k in keep if k in st}


@mcp.tool()
def dub_health() -> dict:
    """더빙 서버가 켜져 있는지, 어떤 LLM 을 쓰는지, 지금 돌고 있는 작업."""
    return _http("GET", "/api/health")


@mcp.tool()
def video_overview(video_id: str) -> dict:
    """유튜브 영상 id(11자)의 제목·길이·챕터·영어 자막 유무."""
    import media_tools

    with contextlib.redirect_stdout(sys.stderr):  # stdout 은 MCP 통신 자리
        m = media_tools.video_meta(video_id)
    return {k: m.get(k) for k in ("title", "channel", "duration_sec", "chapters", "en_captions", "is_live")}


@mcp.tool()
def search_transcript(video_id: str, query: str, k: int = 5) -> dict:
    """유튜브 영상의 영어 자막에서 내용으로 구간을 찾는다(BM25 + 임베딩, RRF). query 는 영어 낱말."""
    import media_tools

    with contextlib.redirect_stdout(sys.stderr):
        return media_tools.search_captions(video_id, query, k)


@mcp.tool()
def count_syllables(text: str) -> int:
    """한국어 대사의 음절 수(공백·문장부호 제외 한글 글자 수). 더빙 길이 맞추기에 쓴다."""
    import tts_qa

    return tts_qa.syllables(text)


@mcp.tool()
def start_dub(video_url: str, start_sec: int = 0, end_sec: int = 0, lipsync: bool = True, style: str = "") -> dict:
    """더빙을 시작한다. 영상 받기·분리·받아쓰기·번역까지 하고 대본 확인에서 멈춘다(end_sec 0 은 끝까지).
    style 은 번역 요구(말투·대상·용어 등, 300자 안). 돌려준 job_id 로 job_status·get_script·script_chat 을 쓴다."""
    body = {"url": video_url, "start": start_sec, "end": end_sec or None, "lipsync": lipsync, "until": "translate"}
    if style:
        body["style"] = style
    return _brief(_http("POST", "/api/jobs", body))


@mcp.tool()
def job_status(job_id: str, lipsync: bool = True) -> dict:
    """작업 진행 상태: state 는 queued·running·script(대본 확인 대기)·done·error·canceled."""
    return _brief(_http("GET", f"/api/jobs/{job_id}?lipsync={int(lipsync)}"))


@mcp.tool()
def get_script(job_id: str, lipsync: bool = True, messages: int = 6) -> dict:
    """대본(줄 번호·원문·대사·음절)과 최근 대화."""
    d = _http("GET", f"/api/jobs/{job_id}/chat?lipsync={int(lipsync)}")
    if "error" in d:
        return d
    lines = [{k: s.get(k) for k in ("n", "t", "en", "ko", "syllables", "target")} for s in d.get("script") or []]
    return {"lines": lines, "messages": [{"role": m.get("role"), "text": m.get("text")}
                                         for m in (d.get("messages") or [])[-messages:]],
            "busy": d.get("busy"), "state": (d.get("job") or {}).get("state")}


@mcp.tool()
def script_chat(job_id: str, message: str, lipsync: bool = True, wait_s: int = 240) -> dict:
    """대본 대화 에이전트에게 말한다(예: '3번 줄 더 짧게', 'action 은 작용으로', '이대로 만들어'). 답이 올 때까지 기다린다."""
    r = _http("POST", f"/api/jobs/{job_id}/chat", {"message": message, "lipsync": lipsync})
    if "error" in r:
        return r
    t0 = time.time()
    while time.time() - t0 < wait_s:
        time.sleep(2)
        d = _http("GET", f"/api/jobs/{job_id}/chat?lipsync={int(lipsync)}")
        if "error" in d:
            return d
        if not d.get("busy"):
            last = next((m for m in reversed(d.get("messages") or []) if m.get("role") == "agent"), {})
            return {k: last.get(k) for k in ("text", "action", "changes", "note", "tools")}
    return {"error": f"{wait_s}초 안에 답이 오지 않았습니다. get_script 로 나중에 확인하세요."}


def main() -> None:
    ap = argparse.ArgumentParser(description="dubapp MCP 서버(기본 stdio)")
    ap.add_argument("--http", action="store_true", help="streamable HTTP 로 띄움(경로 /mcp)")
    ap.add_argument("--host", default=os.environ.get("DUBAPP_MCP_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("DUBAPP_MCP_PORT", "8766")))
    args = ap.parse_args()
    if not args.http:
        mcp.run(transport="stdio")
        return
    from mcp.server.transport_security import TransportSecuritySettings

    # 0.0.0.0 에서 들으면 SDK 가 Host 검사를 끄므로 직접 켠다(다른 사이트가 DNS 리바인딩으로 부르지 못하게).
    # 바깥에는 compose 가 호스트의 127.0.0.1 로만 연다.
    local = ("127.0.0.1", "localhost", "[::1]")
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[f"{h}:*" for h in local],
        allowed_origins=[f"http://{h}:*" for h in local],
    )
    print(f"[mcp] http://{args.host}:{args.port}/mcp  (더빙 서버 {BASE})", file=sys.stderr, flush=True)
    mcp.run(transport="streamable-http", host=args.host, port=args.port, transport_security=security)


if __name__ == "__main__":
    main()
