"""LLM·GPU 없이 도는 시험. 저장소 가상환경(.venv) 파이썬으로, 저장소 루트에서:

    .venv\\Scripts\\python.exe -X utf8 tests\\test_offline.py

작업 폴더는 임시 폴더를 쓴다(DUBAPP_JOBS_DIR). 진짜 jobs 는 건드리지 않는다.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TMP = Path(tempfile.mkdtemp(prefix="dubapp_offline_"))
os.environ["DUBAPP_JOBS_DIR"] = str(TMP / "jobs")
os.environ["DUBAPP_LLM_CONFIG"] = str(TMP / "llm.json")  # 없는 파일 = claude 백엔드(시험에서는 가짜로 바꿔 끼움)
APP = Path(__file__).resolve().parents[1] / "server"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402,F401  (server/agents 와 pipeline 을 sys.path 에 넣는다)

import agent_kit  # noqa: E402
import chat_agent  # noqa: E402
import intake_agent  # noqa: E402
import llm  # noqa: E402
import media_tools  # noqa: E402
from config import JOBS_DIR  # noqa: E402
from jsonio import read_json, write_json_atomic  # noqa: E402
from scripted import ScriptedChat, call  # noqa: E402
from langchain_core.messages import HumanMessage  # noqa: E402

VID = "AAAAAAAAAAA"
SAMPLE = APP / "devkit" / "sample"


def seed_video() -> None:
    d = JOBS_DIR / "_src" / VID
    d.mkdir(parents=True, exist_ok=True)
    write_json_atomic(d / "meta.json", {"video_id": VID, "title": "Test talk", "channel": "TED", "duration_sec": 900,
                                        "chapters": [{"title": "Intro", "start_sec": 0, "end_sec": 120},
                                                     {"title": "Batteries", "start_sec": 120, "end_sec": 400}],
                                        "en_captions": "manual"})
    lines = [{"start": float(t), "end": float(t + 4), "text": txt} for t, txt in [
        (5, "Welcome everyone to this talk about the future."),
        (130, "Now let's talk about lithium batteries and why they degrade."),
        (134, "Battery chemistry is the key to electric cars."),
        (300, "Finally, a joke about my dog who ate my slides."),
    ]]
    write_json_atomic(d / "captions_en.json", {"lines": lines, "kind": "manual"})


def make_job(job_id: str) -> Path:
    job_dir = JOBS_DIR / job_id
    (job_dir / "work").mkdir(parents=True, exist_ok=True)
    segs = json.loads((SAMPLE / "manifest_translate.json").read_text(encoding="utf-8"))["segments"]
    write_json_atomic(job_dir / "work" / "manifest_translate.json", {"segments": segs})
    write_json_atomic(job_dir / "state.json", {"done": ["download", "separate", "asr", "translate"], "title": "Test"})
    write_json_atomic(job_dir / "job.json", {"url": "x", "video_id": VID, "start": 0, "end": 30})
    return job_dir


CTX = {"title": "Test talk", "current_time": 42, "duration": 900, "is_live": False, "platform": "youtube"}


# ---------------------------------------------------------------- 시작 전 대화

def test_intake_search_then_start() -> None:
    seed_video()
    intake_agent.add_user_message(VID, "배터리 얘기 나오는 데부터 1분, 반말로")
    m = ScriptedChat(script=[
        [call("search_transcript", query="lithium batteries", k=3)],
        [call("start_dubbing", start_sec=130, end_sec=190, lipsync=True, style="반말로",
              reply="2:10부터 1분 더빙할게요.")],
    ])
    out = intake_agent.run(VID, "배터리 얘기 나오는 데부터 1분, 반말로", CTX, [], model_override=m)
    assert out["action"] == "start", out
    assert (out["start"], out["end"], out["style"], out["lipsync"]) == (130, 190, "반말로", True), out
    assert out["tools"] == ["search_transcript", "start_dubbing"], out["tools"]
    # 검색 결과가 두 번째 모델 호출에 들어갔는지(ReAct: 관찰 → 다음 행동)
    tool_msgs = [x for x in m.seen[1] if x.type == "tool"]
    assert tool_msgs and "130" in str(tool_msgs[0].content), tool_msgs
    # 지금 상태(현재 위치)가 시스템 프롬프트 뒤쪽에 들어갔는지
    assert '"current_sec": 42' in m.systems[0]
    assert m.systems[0].index("규칙") < m.systems[0].rindex("[지금 상태]")  # 고정 규칙이 앞(접두부 캐시)


def test_intake_recall_preferences() -> None:
    m = ScriptedChat(script=[[call("recall_preferences")], "지난번엔 '반말로'였어요. 그대로 할까요?"])
    out = intake_agent.run(VID, "지난번처럼 해줘", CTX, [], model_override=m)
    assert out["action"] == "answer" and "반말" in out["reply"], out
    tool_msgs = [x for x in m.seen[1] if x.type == "tool"]
    assert "반말로" in str(tool_msgs[0].content), tool_msgs  # 장기 기억(Store)에서 꺼냄


def test_intake_long_needs_confirmation() -> None:
    m = ScriptedChat(script=[[call("start_dubbing", start_sec=0, end_sec=0, lipsync=True, style="",
                                   reply="처음부터 끝까지 할게요.")]])
    out = intake_agent.run(VID, "전체 다 해줘", CTX, [], model_override=m)
    assert out["action"] == "answer" and out.get("long_warn") == {"start": 0, "end": None}, out


def test_intake_call_limit_stops_loop() -> None:
    m = ScriptedChat(script=[[call("video_overview")] for _ in range(12)])
    t0 = time.time()
    out = intake_agent.run(VID, "챕터 알려줘", CTX, [], model_override=m)
    calls = 12 - len(m.script)
    assert calls <= 5, f"모델 호출 상한(5)을 넘었습니다: {calls}"
    assert out["action"] == "answer", out
    assert out["reply"] == agent_kit.LIMIT_REPLY, out["reply"]  # 영어 내부 문구가 사용자에게 가지 않음
    assert time.time() - t0 < 30


# ---------------------------------------------------------------- 대본 대화

def test_chat_find_edit_reflect() -> None:
    job_dir = make_job(f"{VID}_0-30")
    orig = chat_agent.load_script(job_dir)
    long_ko = "그것은 입자의 질량과 그 입자가 이동하는 동안 겪는 모든 일과 관련이 있는 아주 길고 긴 대사입니다 정말로요"
    m = ScriptedChat(script=[
        [call("find_lines", text="action")],
        [call("edit_lines", edits=[{"n": 6, "ko": long_ko}], glossary=[{"en": "action", "ko": "작용"}])],
        [call("edit_lines", edits=[{"n": 6, "ko": "작용이라는 양을 써요."}])],
        "6번 줄을 '작용'으로 고쳤어요.",
    ])
    msg = chat_agent.run_turn(job_dir, "action 은 작용으로", lambda d: None, dub_state="script", lipsync=True,
                              model_override=m)
    assert msg["action"] == "edit", msg
    assert msg["tools"] == ["find_lines", "edit_lines", "edit_lines"], msg["tools"]
    first_edit_obs = [x for x in m.seen[2] if x.type == "tool"][-1]
    assert '"verdict": "long"' in str(first_edit_obs.content), first_edit_obs.content  # 검사 결과를 보고 다시 고침
    assert len(msg["changes"]) == 1 and msg["changes"][0]["before"] == orig[5]["translated_ko"], msg["changes"]
    assert msg["changes"][0]["after"] == "작용이라는 양을 써요."
    now = chat_agent.load_script(job_dir)
    assert now[5]["translated_ko"] == "작용이라는 양을 써요." and now[5].get("edited_in_chat")
    st = read_json(job_dir / "state.json")
    assert st["style_agent"]["glossary"] == {"action": "작용"}, st.get("style_agent")
    assert len(chat_agent._snaps(job_dir / "work")) == 1  # 한 차례에 되돌리기 기록은 하나
    # 다음 차례: 고친 상태가 [지금 상태] 에 보인다(previous_ko 포함)
    m2 = ScriptedChat(script=["네, 6번은 이제 작용이에요."])
    chat_agent.run_turn(job_dir, "6번 어떻게 됐어?", lambda d: None, dub_state="script", model_override=m2)
    assert "previous_ko" in m2.systems[0] and "작용이라는 양을 써요." in m2.systems[0]


def test_chat_make_refused_after_edit_same_turn() -> None:
    job_dir = JOBS_DIR / f"{VID}_0-30"
    m = ScriptedChat(script=[
        [call("edit_lines", edits=[{"n": 1, "ko": "제가 아는 가장 기본은 파인만 버전이에요"}])],
        [call("make_dub", reply="만들게요.")],
    ])
    msg = chat_agent.run_turn(job_dir, "1번 고치고 바로 만들어", lambda d: None, dub_state="script",
                              model_override=m)
    assert msg["action"] == "edit" and "확인" in msg["text"], msg


def test_chat_undo_and_make() -> None:
    job_dir = JOBS_DIR / f"{VID}_0-30"
    before = chat_agent.load_script(job_dir)[0]["translated_ko"]
    m = ScriptedChat(script=[[call("undo", reply="되돌렸어요.")]])
    msg = chat_agent.run_turn(job_dir, "방금 거 되돌려", lambda d: None, dub_state="script", model_override=m)
    assert msg["action"] == "undo" and msg["changes"], msg
    assert chat_agent.load_script(job_dir)[0]["translated_ko"] != before
    m = ScriptedChat(script=[[call("make_dub", reply="입모양까지 만들게요.")]])
    msg = chat_agent.run_turn(job_dir, "이대로 만들어", lambda d: None, dub_state="script", lipsync=True,
                              model_override=m)
    assert msg["action"] == "make" and msg["text"] == "입모양까지 만들게요.", msg


def test_trace_written() -> None:
    job_dir = JOBS_DIR / f"{VID}_0-30"
    lines = (job_dir / "work" / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    events = [json.loads(x)["event"] for x in lines]
    assert "agent_start" in events and "tool_end" in events and "llm" in events, set(events)


# ---------------------------------------------------------------- LLM 계층(가짜 OpenAI 호환 서버)

class _Stub(BaseHTTPRequestHandler):
    calls: list[dict] = []

    def log_message(self, *a) -> None:
        pass

    def _json(self, code: int, data: dict) -> None:
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.endswith("/models"):
            return self._json(200, {"object": "list", "data": [{"id": "google/gemma-4-12b-it", "object": "model"}]})
        self._json(404, {})

    def do_POST(self) -> None:  # noqa: N802
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Stub.calls.append(req)
        if req.get("tools"):
            if any(m.get("role") == "tool" for m in req["messages"]):
                msg = {"role": "assistant", "content": "도구 결과를 봤어요."}
            else:
                msg = {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": req["tools"][0]["function"]["name"], "arguments": json.dumps({"text": "action"})}}]}
        else:
            msg = {"role": "assistant", "content": json.dumps({"lines": [{"id": 1, "ko": "안녕"}]}, ensure_ascii=False)}
        self._json(200, {"id": "x", "object": "chat.completion", "created": 0, "model": req["model"],
                         "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})


def test_llm_openai_structured_and_tools() -> None:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    write_json_atomic(TMP / "llm.json", {"backend": "openai", "base_url": url, "api_key": "k",
                                         "model": "google/gemma-4-12b-it"})
    try:
        data, meta = llm.structured("sys", "user", {"type": "object"}, thinking=True)
        assert data == {"lines": [{"id": 1, "ko": "안녕"}]} and meta["backend"] == "gemma", (data, meta)
        req = _Stub.calls[-1]
        assert req["response_format"]["type"] == "json_schema", req
        assert req["chat_template_kwargs"] == {"enable_thinking": True}, req  # extra_body 가 본문에 펼쳐짐
        # 에이전트: Gemma 가 주 모델, claude 가 대체 모델
        model, fallbacks = llm.agent_models()
        assert type(model).__name__ == "ChatOpenAI" and type(fallbacks[0]).__name__ == "ClaudeCLIChat"
        job_dir = JOBS_DIR / f"{VID}_0-30"
        msg = chat_agent.run_turn(job_dir, "action 어디 나와?", lambda d: None, dub_state="script")
        assert msg["tools"] == ["find_lines"] and msg["text"] == "도구 결과를 봤어요.", msg
        assert msg["backends"] == ["gemma"], msg
    finally:
        srv.shutdown()
        write_json_atomic(TMP / "llm.json", {})


def test_llm_fallback_to_claude_when_down() -> None:
    write_json_atomic(TMP / "llm.json", {"backend": "openai", "base_url": "http://127.0.0.1:9/v1", "api_key": "k",
                                         "model": "google/gemma-4-12b-it"})
    real = llm.call_claude
    llm.call_claude = lambda system, user, schema, **kw: ({"ok": True}, {"backend": "claude", "duration_s": 0})
    try:
        data, meta = llm.structured("s", "u", {"type": "object"})
        assert data == {"ok": True} and meta.get("fallback_from") == "gemma", meta
        model, fallbacks = llm.agent_models()
        assert type(model).__name__ == "ClaudeCLIChat" and not fallbacks  # 죽은 서버를 매번 기다리지 않는다
    finally:
        llm.call_claude = real
        write_json_atomic(TMP / "llm.json", {})


def test_rrf_and_search() -> None:
    assert [i for i, _ in media_tools.rrf_merge([[3, 1, 2], [1, 3]])][:2] in ([1, 3], [3, 1])
    r = media_tools.search_captions(VID, "dog joke slides", 2)
    assert r["found"] and r["hits"][0]["start_sec"] == 300.0, r


# ---------------------------------------------------------------- 목소리 점검 고리(가짜 부품)

def test_tts_qa_loop() -> None:
    import tts_qa

    segs = [
        {"segment_id": 1, "translated_ko": "안녕하세요 여러분 반갑습니다", "source_en": "Hello everyone",
         "raw_tts_duration_sec": 2.0, "allowed_duration_sec": 2.5, "orig_duration_sec": 2.0},
        {"segment_id": 2, "translated_ko": "이 문장은 너무 길어서 자리를 넘칩니다 정말로 길어요", "source_en": "Too long",
         "raw_tts_duration_sec": 6.0, "allowed_duration_sec": 3.0, "orig_duration_sec": 3.0},
        {"segment_id": 3, "translated_ko": "발음이 흐려지는 줄입니다", "source_en": "Mumbled",
         "raw_tts_duration_sec": 1.8, "allowed_duration_sec": 2.0, "orig_duration_sec": 1.8},
    ]
    heard_round = {"n": 0}

    def transcribe(todo):
        heard_round["n"] += 1
        out = {}
        for s in todo:
            if s["segment_id"] == 3 and heard_round["n"] == 1:
                out[3] = "바르미 흐르"          # 첫 회차만 웅얼거림
            else:
                out[s["segment_id"]] = s["translated_ko"]
        return out

    synth_calls = []

    def synthesize(todo):
        synth_calls.append([s["segment_id"] for s in todo])
        for s in todo:  # 줄인 대사는 짧게 나온다
            s["raw_tts_duration_sec"] = 0.2 * tts_qa.syllables(s["translated_ko"])

    def shorten(todo, manifest):
        assert [s["segment_id"] for s in todo] == [2]
        assert tts_qa.target_syllables(todo[0]) < tts_qa.syllables(todo[0]["translated_ko"])
        return {2: "너무 길어 자리를 넘쳐요"}

    rep = tts_qa.run(segs, transcribe=transcribe, synthesize=synthesize, shorten=shorten)
    assert rep["first_bad"] == 2 and rep["fixed"] == [2, 3] and not rep["remaining"], rep
    assert synth_calls == [[2, 3]], synth_calls
    assert rep["shortened"] == [{"id": 2, "before": "이 문장은 너무 길어서 자리를 넘칩니다 정말로 길어요",
                                 "after": "너무 길어 자리를 넘쳐요"}], rep["shortened"]
    assert segs[1]["qa"]["verdict"] == "ok" and segs[2]["qa"]["verdict"] == "ok"
    assert "2줄에 문제" in tts_qa.summary_text(rep)
    # 고쳐지지 않으면 상한에서 멈추고 남은 줄로 알린다
    segs2 = [dict(segs[1], translated_ko="이 문장은 너무 길어서 자리를 넘칩니다 정말로 길어요", raw_tts_duration_sec=6.0)]
    rep2 = tts_qa.run(segs2, transcribe=None, synthesize=lambda t: None, shorten=lambda t, m: {})
    assert rep2["rounds"] == tts_qa.MAX_ROUNDS and rep2["remaining"][0]["verdict"] == "long", rep2
    assert tts_qa.cer("가나다라", "가나다라") == 0 and tts_qa.cer("가나다라", "가나") == 0.5


# ---------------------------------------------------------------- 작업 그래프(개발 모드 실행기)

def _dev_worker(job_dir: Path, *extra: str) -> tuple[int, str]:
    import subprocess

    env = dict(os.environ, DUBAPP_DEV_TRANSLATE="sample", DUBAPP_DEV_STAGE_S="0", PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "-X", "utf8", str(APP / "devkit" / "dev_worker.py"), "--job-dir", str(job_dir),
                        *extra], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=300)
    return r.returncode, r.stdout + r.stderr


def test_graph_pause_and_resume() -> None:
    import job_graph

    job_dir = JOBS_DIR / f"{VID}_30-60"
    job_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(job_dir / "job.json", {"url": "x", "video_id": VID, "start": 30, "end": 60})
    rc, log = _dev_worker(job_dir, "--lipsync", "--until", "translate")
    assert rc == 0, log[-2000:]
    prog = read_json(job_dir / "progress_ls.json")
    assert prog["state"] == "script", prog
    assert "face_prep_start" in log and "[멈춤] 대본 확인 대기" in log, log[-1500:]
    hist = job_graph.history(job_dir)
    assert hist and hist[0]["next"] == ["script_gate"], hist[:2]   # 관문에서 멈춘 체크포인트
    # 만들기: 서버처럼 --from tts 로 다시 띄우면 관문 뒤부터 이어 간다
    rc, log = _dev_worker(job_dir, "--lipsync", "--from", "tts")
    assert rc == 0, log[-2000:]
    assert "관문에서 이어 감" in log, log[-1500:]
    nodes = log.split("지나간 노드:")[-1].splitlines()[0]
    assert "download" not in nodes and "tts" in nodes and "face_prep" in nodes and "finish" in nodes, nodes
    assert nodes.index("lipsync") > nodes.index("mix"), nodes
    prog = read_json(job_dir / "progress_ls.json")
    assert prog["state"] == "done" and (job_dir / "result_ls.mp4").is_file(), prog
    assert all(x["status"] in ("done", "skipped") for x in prog["stages"]), prog["stages"]  # 이어 가도 앞 단계 표시
    st = read_json(job_dir / "state.json")
    assert st["done"][-1] == "finish" and "tts_qa" in st["done"], st["done"]
    # 번역부터 다시(스타일 바꿈): 멈춘 관문이 없어도 처음부터 돌고 다시 관문에서 멈춘다
    rc, log = _dev_worker(job_dir, "--lipsync", "--from", "translate", "--until", "translate")
    assert rc == 0 and read_json(job_dir / "progress_ls.json")["state"] == "script", log[-1500:]
    assert job_graph.history(job_dir)[0]["next"] == ["script_gate"]


# ---------------------------------------------------------------- 리뷰에서 나온 결함의 되풀이 시험

def _texts(job_dir: Path) -> dict[int, str]:
    return {x["segment_id"]: x["translated_ko"] for x in chat_agent.load_script(job_dir)}


def _snap_count(job_dir: Path) -> int:
    return len(list((job_dir / "work" / "chat_snap").glob("*.json")))


def test_chat_make_with_edit_same_response() -> None:
    # 한 응답에 만들기와 고치기(도구는 동시에 돈다): 고친 줄은 반영되고, 만들기는 '먼저 확인' 으로 바뀐다
    for _ in range(3):
        job_dir = make_job(f"{VID}_60-90")
        shutil.rmtree(job_dir / "work" / "chat_snap", ignore_errors=True)
        m = ScriptedChat(script=[[call("make_dub", reply="만들게요."),
                                  call("edit_lines", edits=[{"n": 2, "ko": "바꾼 줄"}])], "네."])
        msg = chat_agent.run_turn(job_dir, "2번 고치고 만들어", lambda d: None, dub_state="script", model_override=m)
        assert msg["action"] == "edit" and "확인" in msg["text"], msg
        assert [c["id"] for c in msg["changes"]] == [2] and _texts(job_dir)[2] == "바꾼 줄", msg


def test_chat_undo_with_edit_same_response_is_consistent() -> None:
    # 앞 차례에 1번을 고쳐 둔 뒤, 한 응답에 되돌리기와 2번 고치기. 어느 쪽이 먼저 돌든 파일·보고·되돌리기 기록이 맞아야 한다
    seen = set()
    for k in range(6):
        job_dir = make_job(f"{VID}_60-90")
        shutil.rmtree(job_dir / "work" / "chat_snap", ignore_errors=True)
        orig = _texts(job_dir)
        m = ScriptedChat(script=[[call("edit_lines", edits=[{"n": 1, "ko": "첫번째 수정"}])], "고쳤어요."])
        chat_agent.run_turn(job_dir, "1번 고쳐", lambda d: None, dub_state="script", model_override=m)
        assert _snap_count(job_dir) == 1
        pre = _texts(job_dir)
        pair = [call("undo", reply="되돌렸어요."), call("edit_lines", edits=[{"n": 2, "ko": "둘"}])]
        m = ScriptedChat(script=[pair if k % 2 == 0 else pair[::-1], "네."])  # 부르는 순서를 바꿔 가며
        msg = chat_agent.run_turn(job_dir, "되돌리고 2번 고쳐", lambda d: None, dub_state="script", model_override=m)
        now = _texts(job_dir)
        for c in msg["changes"]:  # 보고한 변경은 파일과 같다
            assert now[c["id"]] == c["after"] and pre[c["id"]] == c["before"], (c, now)
        untouched = set(now) - {c["id"] for c in msg["changes"]}
        assert all(now[i] == pre[i] for i in untouched), (msg, now)
        assert "하지 않았어요" in msg["note"], msg
        seen.add(msg["action"])
        if msg["action"] == "undo":  # 되돌리기가 먼저: 1번은 원본, 2번은 그대로, 기록 하나 씀
            assert now[1] == orig[1] and now[2] == pre[2] and _snap_count(job_dir) == 0, (msg, now)
        else:  # 고치기가 먼저: 되돌리기는 거절, 앞 차례 기록(원본)은 남고 새 기록이 하나 더
            assert msg["action"] == "edit" and now[1] == "첫번째 수정" and now[2] == "둘", (msg, now)
            assert _snap_count(job_dir) == 2
            m = ScriptedChat(script=[[call("undo", reply="되돌렸어요.")]])
            chat_agent.run_turn(job_dir, "되돌려", lambda d: None, dub_state="script", model_override=m)
            m = ScriptedChat(script=[[call("undo", reply="되돌렸어요.")]])
            chat_agent.run_turn(job_dir, "한 번 더 되돌려", lambda d: None, dub_state="script", model_override=m)
            assert _texts(job_dir) == orig  # 두 번 되돌리면 원본까지 돌아간다
    assert seen == {"undo", "edit"}, seen  # 두 경우를 다 봤다


def test_chat_error_after_edit_keeps_report() -> None:
    # 줄을 고친 뒤 다음 모델 호출 전에 차례 마감이 지나면: 오류로 버리지 않고 바뀐 줄을 그대로 보고한다
    job_dir = make_job(f"{VID}_60-90")
    shutil.rmtree(job_dir / "work" / "chat_snap", ignore_errors=True)
    calls = {"n": 0}
    real = llm.deadline_left

    def fake_left():
        calls["n"] += 1
        return None if calls["n"] == 1 else 0.0

    llm.deadline_left = fake_left
    try:
        m = ScriptedChat(script=[[call("edit_lines", edits=[{"n": 3, "ko": "셋째 줄"}])], "고쳤어요."])
        msg = chat_agent.run_turn(job_dir, "3번 고쳐", lambda d: None, dub_state="script", model_override=m)
    finally:
        llm.deadline_left = real
    assert [c["id"] for c in msg["changes"]] == [3] and "도중에 멈췄어요" in msg["note"], msg
    assert _texts(job_dir)[3] == "셋째 줄"
    # 바꾼 것이 없으면 그대로 오류(서버가 '처리하지 못했어요'로 알림)
    llm.deadline_left = lambda: 0.0
    try:
        chat_agent.run_turn(job_dir, "안녕", lambda d: None, dub_state="script",
                            model_override=ScriptedChat(script=["안녕하세요"]))
        raise AssertionError("마감이 지났는데 모델을 불렀습니다")
    except llm.LLMError:
        pass
    finally:
        llm.deadline_left = real


def test_undo_of_qa_shortening_sticks() -> None:
    import tts_qa

    job_dir = make_job(f"{VID}_60-90")
    shutil.rmtree(job_dir / "work" / "chat_snap", ignore_errors=True)
    work = job_dir / "work"
    st = read_json(job_dir / "state.json")
    orig = _texts(job_dir)
    tts_qa.save_shortened_to_script(work, st, [{"id": 4, "before": orig[4], "after": "짧게"}])
    assert _texts(job_dir)[4] == "짧게"
    m = ScriptedChat(script=[[call("undo", reply="되돌렸어요.")]])
    chat_agent.run_turn(job_dir, "줄인 거 되돌려", lambda d: None, dub_state="script", model_override=m)
    seg = next(x for x in chat_agent.load_script(job_dir) if x["segment_id"] == 4)
    assert seg["translated_ko"] == orig[4] and seg.get("qa_keep"), seg
    # 다음 점검: 그 줄이 길어도 줄이지 않는다
    long_seg = dict(seg, raw_tts_duration_sec=9.0, allowed_duration_sec=2.0)
    rep = tts_qa.run([long_seg], transcribe=None, synthesize=lambda t: (_ for _ in ()).throw(AssertionError("합성 안 됨")),
                     shorten=lambda t, m: (_ for _ in ()).throw(AssertionError("줄이면 안 됨")))
    assert rep["remaining"][0].get("user_edit"), rep


def test_claude_cli_long_system_goes_to_stdin() -> None:
    from langchain_core.messages import SystemMessage

    seen = {}

    def fake(system, user, schema, **kw):
        seen.update(system=system, user=user, kw=kw)
        return {"reply": "ok", "tool_calls": []}, {"backend": "claude"}

    real = llm.call_claude
    llm.call_claude = fake
    try:
        big = "대본 " * 30000  # 명령줄 한도(32,767자)를 넘는 시스템 글
        out = llm.ClaudeCLIChat().invoke([SystemMessage(big), HumanMessage("안녕")])
        assert out.content == "ok"
        assert seen["system"] == llm.CLI_SYSTEM and len(seen["system"]) < 1000, len(seen["system"])
        assert big[:100] in seen["user"]
        with llm.turn_deadline(5):  # 마감이 거의 지났으면 부르지 않고 끝낸다
            try:
                llm.ClaudeCLIChat().invoke([HumanMessage("x")])
                raise AssertionError("마감이 지났는데 불렀습니다")
            except llm.LLMError:
                pass
    finally:
        llm.call_claude = real


def test_history_merges_consecutive_agent_messages() -> None:
    msgs = agent_kit.history_messages([
        {"role": "user", "text": "만들어"}, {"role": "agent", "text": "만들게요"},
        {"role": "agent", "text": "다 만들었어요", "action": "status"}, {"role": "user", "text": "고마워"}])
    assert [m.type for m in msgs] == ["human", "ai", "human"], [m.type for m in msgs]
    assert "[알림] 다 만들었어요" in msgs[1].content


def test_tts_qa_rules_from_review() -> None:
    import tts_qa

    def seg(n, ko, raw, allowed=2.0, **kw):
        return {"segment_id": n, "translated_ko": ko, "source_en": "x", "raw_tts_duration_sec": raw,
                "allowed_duration_sec": allowed, **kw}

    # 영어·숫자가 든 줄은 발음(CER)을 보지 않는다
    assert "cer" not in tts_qa.judge(seg(1, "GPU 를 씁니다 정말로", 1.0), "지피유를 씁니다")
    # 대화로 직접 고친 긴 줄은 줄이지도 다시 합성하지도 않는다
    segs = [seg(1, "사용자가 일부러 길게 쓴 아주 긴 대사입니다 정말로", 6.0, edited_in_chat=True)]
    calls = []
    rep = tts_qa.run(segs, transcribe=None, synthesize=lambda t: calls.append(t),
                     shorten=lambda t, m: (_ for _ in ()).throw(AssertionError("줄이면 안 됨")))
    assert not calls and rep["remaining"][0].get("user_edit"), rep
    # 같은 대사로 다시 합성했더니 더 나빠지면 앞 테이크를 되살린다
    segs = [seg(2, "발음이 흐려지는 줄입니다", 1.8)]
    heard = iter(["바르미 흐려지는 줄", "완전히 다른 말", "완전히 다른 말"])
    rep = tts_qa.run(segs, transcribe=lambda t: {2: next(heard)}, synthesize=lambda t: None,
                     shorten=lambda t, m: {}, max_rounds=1)
    assert segs[0]["qa"].get("restored") and rep["remaining"][0]["cer"] < 0.6, (segs[0]["qa"], rep)
    # 다시 합성이 실패하면 고리를 멈추고, 소리가 안 바뀐 줄의 줄인 대사는 되돌린다
    segs = [seg(3, "이 문장은 너무 길어서 자리를 넘칩니다 정말로 길어요", 6.0, allowed=3.0)]
    rep = tts_qa.run(segs, transcribe=None, synthesize=lambda t: (_ for _ in ()).throw(RuntimeError("OOM")),
                     shorten=lambda t, m: {3: "짧게 줄인 줄"})
    assert segs[0]["translated_ko"] == "이 문장은 너무 길어서 자리를 넘칩니다 정말로 길어요", segs[0]
    assert not rep["shortened"] and rep["errors"], rep
    # 받아쓰기가 도중에 실패하면 길이만으로 계속한다
    segs = [seg(4, "괜찮은 줄입니다", 1.0)]
    rep = tts_qa.run(segs, transcribe=lambda t: (_ for _ in ()).throw(RuntimeError("cuda")),
                     synthesize=lambda t: None, shorten=lambda t, m: {})
    assert rep["asr"] is False and rep["errors"] and segs[0]["qa"]["verdict"] == "ok", rep


# ---------------------------------------------------------------- 퓨샷 예시·문맥 용어(이름 Knife 와 물건 knife)

def test_fewshot_select_and_terms() -> None:
    import fewshot
    import style_agent

    assert fewshot.term_in("Knife", "i can't find knife anywhere.") and not fewshot.term_in("Al", "also fine")
    pool = [{"en": f"Unrelated line number {i} about weather.", "ko": f"날씨 {i}"} for i in range(10)]
    pool += [{"en": "Knife, run!", "ko": "나이프, 도망쳐!"}, {"en": "The battery is dead.", "ko": "배터리가 다 됐어."}]
    notes = [{"en": "Knife", "ko": "나이프", "note": "캐릭터 이름일 때만"}]
    got = fewshot.select(pool, ["tell knife to charge the battery."], k=2, notes=notes)
    assert [g["en"] for g in got] == ["Knife, run!", "The battery is dead."], got  # 문맥 용어 예시가 먼저
    assert fewshot.relevant_notes(notes, ["battery only"]) == []
    plan = style_agent.normalize_plan({"summary": "s", "speech_level": "반말", "rules": ["r"],
                                       "glossary": [{"en": "Knife", "ko": "나이프", "note": "캐릭터 이름일 때만"},
                                                    {"en": "TED", "ko": "테드", "note": ""}]})
    assert style_agent.strict_terms(plan) == {"TED": "테드"}
    assert style_agent.noted_terms(plan) == [{"en": "Knife", "ko": "나이프", "note": "캐릭터 이름일 때만"}]
    merged = style_agent.merge_entries(plan["glossary"], [{"en": "knife", "ko": "나이프 형"}])
    assert {"en": "knife", "ko": "나이프 형", "note": "캐릭터 이름일 때만"} in merged and len(merged) == 2  # note 는 지킴


def test_translator_payload_has_notes_and_examples() -> None:
    import asyncio

    import claude_translate

    seen = []

    def fake(system, user, schema, *, thinking=False, purpose=""):
        req = json.loads(user)
        seen.append(req)
        return {"lines": [{"id": x["id"], "candidates": ["가", "나", "다"]} for x in req["lines"]]}, {"duration_s": 0}

    real = llm.structured
    llm.structured = fake
    try:
        tr = claude_translate.make_cli_translator(
            title="Ep 3", salt="t", term_notes=[{"en": "Knife", "ko": "나이프", "note": "캐릭터 이름일 때만"},
                                                {"en": "Rose", "ko": "로즈", "note": "사람 이름일 때만"}],
            examples=[{"en": "Knife, run!", "ko": "나이프, 도망쳐!"}])
        segs = [{"segment_id": 1, "source_en": "knife is gone.", "allowed_duration_sec": 2, "target_ko_syllables": 8},
                {"segment_id": 2, "source_en": "give me that.", "allowed_duration_sec": 2, "target_ko_syllables": 8}]
        asyncio.run(tr(segs, glossary={"TED": "테드"}))
    finally:
        llm.structured = real
    req = seen[0]
    assert req["glossary"] == {"TED": "테드"}  # 재순위기 용어표에는 문맥 용어가 없다
    assert [n["en"] for n in req["glossary_notes"]] == ["Knife"], req  # 나오는 문맥 용어만
    assert req["examples"] == [{"en": "Knife, run!", "ko": "나이프, 도망쳐!"}], req
    assert "glossary_notes" in claude_translate.SYSTEM_PROMPT and "examples" in claude_translate.SYSTEM_PROMPT


def test_chat_teaches_name_and_remembers_for_channel() -> None:
    import fewshot

    job_dir = make_job(f"{VID}_120-150")
    shutil.rmtree(job_dir / "work" / "chat_snap", ignore_errors=True)
    (job_dir / "work" / fewshot.EX_FILE).unlink(missing_ok=True)
    segs = chat_agent.load_script(job_dir)
    segs[0].update(source_en="knife is gone.", translated_ko="칼이 없어졌어.")
    segs[1].update(source_en="don't touch the knife.", translated_ko="그 칼 만지지 마.")
    write_json_atomic(job_dir / "work" / "manifest_translate.json", {"segments": segs})
    st = read_json(job_dir / "state.json")
    st["channel"] = "Anime Channel"
    write_json_atomic(job_dir / "state.json", st)
    m = ScriptedChat(script=[[call("edit_lines", edits=[{"n": 1, "ko": "나이프가 없어졌어."}],
                                   glossary=[{"en": "Knife", "ko": "나이프", "note": "캐릭터 이름일 때만. 물건 칼은 칼"}])],
                             [call("check_lines")], "1번만 이름이라 고쳤어요."])
    msg = chat_agent.run_turn(job_dir, "knife 는 캐릭터 이름이야", lambda d: None, dub_state="script", model_override=m)
    assert [c["id"] for c in msg["changes"]] == [1], msg
    check = next(json.loads(x.content) for x in m.seen[-1]
                 if x.type == "tool" and "problem_lines" in str(x.content))  # 2번(물건 칼)은 용어 위반이 아님
    assert not any(x["n"] == 2 and x.get("glossary_missing") for x in check["problem_lines"]), check
    plan = chat_agent.current_plan(job_dir / "work", read_json(job_dir / "state.json"))
    assert {"en": "Knife", "ko": "나이프", "note": "캐릭터 이름일 때만. 물건 칼은 칼"} in plan["glossary"], plan
    ex = fewshot.load(job_dir / "work")
    assert ex and ex[-1]["en"] == "knife is gone." and ex[-1]["ko"] == "나이프가 없어졌어.", ex
    # 확정 전에는 채널 기억에 없다. 목소리를 만들 때(대본 확정) 들어가고, 같은 채널의 다음 영상이 이어받는다
    nxt = TMP / "next_ep" / "work"
    nxt.mkdir(parents=True, exist_ok=True)
    assert fewshot.seed_from_channel(nxt, "Anime Channel", "next") == []
    fewshot.commit_to_channel(job_dir / "work", "Anime Channel", job_dir.name)
    terms = fewshot.seed_from_channel(nxt, "Anime Channel", "next")
    assert any(t["en"] == "Knife" and t.get("note") for t in terms), terms
    assert [x["en"] for x in fewshot.load(nxt)] == ["knife is gone."]
    assert fewshot.seed_from_channel(TMP / "other", "Other Channel", "x") == []
    assert fewshot.seed_from_channel(job_dir / "work", "Anime Channel", job_dir.name) == []  # 자기 몫은 빼고 읽음


def _knife_job(name: str, channel: str) -> Path:
    import fewshot

    job_dir = make_job(name)
    shutil.rmtree(job_dir / "work" / "chat_snap", ignore_errors=True)
    shutil.rmtree(job_dir / "work" / "s3_agent", ignore_errors=True)
    (job_dir / "work" / fewshot.EX_FILE).unlink(missing_ok=True)
    segs = chat_agent.load_script(job_dir)
    segs[0].update(source_en="knife is gone.", translated_ko="칼이 없어졌어.")
    segs[1].update(source_en="don't touch the knife.", translated_ko="그 칼 만지지 마.")
    write_json_atomic(job_dir / "work" / "manifest_translate.json", {"segments": segs})
    st = read_json(job_dir / "state.json")
    st["channel"] = channel
    write_json_atomic(job_dir / "state.json", st)
    return job_dir


def test_review_note_kept_in_channel_memory() -> None:
    import fewshot
    import style_agent

    job_dir = _knife_job(f"{VID}_150-180", "Chan A")
    note = "캐릭터 이름일 때만. 물건 칼은 칼"
    m = ScriptedChat(script=[[call("edit_lines", edits=[{"n": 1, "ko": "나이프가 없어졌어."}],
                                   glossary=[{"en": "Knife", "ko": "나이프", "note": note}])], "네."])
    chat_agent.run_turn(job_dir, "knife 는 이름", lambda d: None, dub_state="script", model_override=m)
    # 다음 차례에 note 없이 한국어만 바꿈: 지침·가르친 용어·채널 기억 모두 note 를 지켜야 한다
    m = ScriptedChat(script=[[call("edit_lines", edits=[{"n": 1, "ko": "나이프맨이 없어졌어."}],
                                   glossary=[{"en": "Knife", "ko": "나이프맨"}])], "네."])
    chat_agent.run_turn(job_dir, "이름은 나이프맨으로", lambda d: None, dub_state="script", model_override=m)
    assert fewshot.taught_terms(job_dir / "work") == [{"en": "Knife", "ko": "나이프맨", "note": note}]
    fewshot.commit_to_channel(job_dir / "work", "Chan A", job_dir.name)
    nxt = TMP / "chan_a_next" / "work"
    nxt.mkdir(parents=True, exist_ok=True)
    known = fewshot.seed_from_channel(nxt, "Chan A", "next")
    assert known == [{"en": "Knife", "ko": "나이프맨", "note": note}], known
    assert style_agent.strict_terms({"glossary": known}) == {}  # 다음 화에서 글자로 강요되지 않음
    # note 를 '-' 로 주면 조건이 지워진다(늘 이 한국어)
    m = ScriptedChat(script=[[call("edit_lines", edits=[], glossary=[{"en": "Knife", "ko": "나이프맨", "note": "-"}])],
                             "네."])
    chat_agent.run_turn(job_dir, "knife 는 늘 나이프맨", lambda d: None, dub_state="script", model_override=m)
    plan = chat_agent.current_plan(job_dir / "work", read_json(job_dir / "state.json"))
    assert style_agent.strict_terms(plan) == {"Knife": "나이프맨"}, plan


def test_review_undo_forgets_learned_examples() -> None:
    import fewshot

    job_dir = _knife_job(f"{VID}_180-210", "Chan B")
    m = ScriptedChat(script=[[call("edit_lines", edits=[{"n": 2, "ko": "그 나이프 만지지 마."}],
                                   glossary=[{"en": "Knife", "ko": "나이프", "note": "이름일 때만"}])], "네."])
    chat_agent.run_turn(job_dir, "2번 고쳐", lambda d: None, dub_state="script", model_override=m)
    assert fewshot.load(job_dir / "work") and fewshot.taught_terms(job_dir / "work")
    m = ScriptedChat(script=[[call("undo", reply="되돌렸어요.")]])
    chat_agent.run_turn(job_dir, "아니 되돌려", lambda d: None, dub_state="script", model_override=m)
    assert fewshot.load(job_dir / "work") == [] and fewshot.taught_terms(job_dir / "work") == []
    fewshot.commit_to_channel(job_dir / "work", "Chan B", job_dir.name)
    nxt = TMP / "chan_b_next" / "work"
    nxt.mkdir(parents=True, exist_ok=True)
    assert fewshot.seed_from_channel(nxt, "Chan B", "next") == [] and fewshot.load(nxt) == []
    # 확정한 뒤에 되돌리고 다시 확정하면 그 작업 몫이 지금 상태로 바뀐다
    m = ScriptedChat(script=[[call("edit_lines", edits=[{"n": 1, "ko": "나이프가 없어졌어."}],
                                   glossary=[{"en": "Knife", "ko": "나이프", "note": "이름일 때만"}])], "네."])
    chat_agent.run_turn(job_dir, "1번 고쳐", lambda d: None, dub_state="script", model_override=m)
    fewshot.commit_to_channel(job_dir / "work", "Chan B", job_dir.name)
    assert [x["en"] for x in __import__("memory").channel_examples("Chan B")] == ["knife is gone."]
    m = ScriptedChat(script=[[call("undo", reply="되돌렸어요.")]])
    chat_agent.run_turn(job_dir, "되돌려", lambda d: None, dub_state="script", model_override=m)
    fewshot.commit_to_channel(job_dir / "work", "Chan B", job_dir.name)
    assert __import__("memory").channel_examples("Chan B") == []


def test_review_other_job_undo_keeps_earlier_commit() -> None:
    import memory

    ep1 = [{"en": "Knife", "ko": "나이프", "note": "이름일 때만"}]
    memory.commit_job("Chan E", "ep1", [{"en": "Knife, run!", "ko": "나이프, 도망쳐!"}], ep1)
    memory.commit_job("Chan E", "ep2", [{"en": "Knife, run!", "ko": "나이프, 튀어!"}],
                      [{"en": "knife", "ko": "나이프맨", "note": "이름일 때만"}])
    assert memory.channel_terms("Chan E") == [{"en": "knife", "ko": "나이프맨", "note": "이름일 때만"}]  # 최근 것
    assert memory.channel_examples("Chan E") == [{"en": "Knife, run!", "ko": "나이프, 튀어!"}]
    memory.commit_job("Chan E", "ep2", [], [])  # 2화가 되돌리고 다시 확정: 1화 확정분이 다시 보인다
    assert memory.channel_terms("Chan E") == ep1
    assert memory.channel_examples("Chan E") == [{"en": "Knife, run!", "ko": "나이프, 도망쳐!"}]
    assert memory.channel_terms("Chan E", exclude_job="ep1") == []

def test_review_plan_keeps_known_note_when_llm_drops_it() -> None:
    import style_agent

    def fake(system, user, schema, *, thinking=False, purpose=""):
        return {"summary": "반말", "speech_level": "반말", "rules": ["반말로"],
                "glossary": [{"en": "Knife", "ko": "나이프"}]}, {"duration_s": 0}

    real = llm.structured
    llm.structured = fake
    try:
        d = TMP / "plan_test"
        d.mkdir(parents=True, exist_ok=True)
        plan = style_agent.make_plan("반말로", [{"source_en": "knife is gone."}], None, "Ep", {}, d, 1,
                                     known_terms=[{"en": "Knife", "ko": "나이프", "note": "이름일 때만"}])
    finally:
        llm.structured = real
    assert style_agent.noted_terms(plan) == [{"en": "Knife", "ko": "나이프", "note": "이름일 때만"}], plan
    assert style_agent.strict_terms(plan) == {}


def test_review_default_translation_saves_known_terms_as_plan() -> None:
    import fewshot
    import pipeline.translate as s3
    import memory
    import worker

    memory.commit_job("Chan D", "other_job", [{"en": "Knife, run!", "ko": "나이프, 도망쳐!"}],
                      [{"en": "Knife", "ko": "나이프", "note": "이름일 때만"}])
    job_dir = make_job(f"{VID}_210-240")
    work = job_dir / "work"
    shutil.rmtree(work / "s3_agent", ignore_errors=True)
    (work / fewshot.EX_FILE).unlink(missing_ok=True)
    segs = chat_agent.load_script(job_dir)
    write_json_atomic(work / "manifest_asr.json", {"segments": segs})
    seen = {}

    def fake_rerank(segs_, **kw):
        seen["glossary"] = kw.get("glossary")
        for x in segs_:
            x["translated_ko"] = "번역"

    class P:
        def update(self, *a, **k):
            pass

    real = s3.stage3_translate_and_rerank
    s3.stage3_translate_and_rerank = fake_rerank
    try:
        st = {"channel": "Chan D", "title": "Ep 4"}
        worker.stage_translate({}, work, st, P(), 0)
    finally:
        s3.stage3_translate_and_rerank = real
    assert seen["glossary"] == {}, seen  # 조건 붙은 이름은 재순위에서 글자로 강요하지 않음
    plan = chat_agent.current_plan(work, {"translate_gen": 0})
    assert plan and style_agent_noted(plan) == [{"en": "Knife", "ko": "나이프", "note": "이름일 때만"}], plan
    assert [x["en"] for x in fewshot.load(work)] == ["Knife, run!"]


def style_agent_noted(plan: dict) -> list[dict]:
    import style_agent

    return style_agent.noted_terms(plan)


def main() -> int:
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        t0 = time.time()
        try:
            fn()
            print(f"PASS {fn.__name__} ({time.time() - t0:.1f}s)", flush=True)
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}", flush=True)
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} 통과", flush=True)
    shutil.rmtree(TMP, ignore_errors=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
