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
SAMPLE = Path(__file__).resolve().parent / "sample"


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


# ---------------------------------------------------------------- LLM 계층: OpenAI(가짜 OpenAI 서버)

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

    def do_POST(self) -> None:  # noqa: N802
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Stub.calls.append(dict(req, _path=self.path))
        if self.path.endswith("/responses"):  # 에이전트(Responses API): 처음엔 도구를 부르고, 결과를 받으면 답한다
            items = req["input"] if isinstance(req["input"], list) else []
            if any(i.get("type") == "function_call_output" for i in items):
                out = [{"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": "도구 결과를 봤어요.", "annotations": []}]}]
            else:
                out = [{"type": "function_call", "id": "fc_1", "call_id": "call_1", "status": "completed",
                        "name": req["tools"][0]["name"], "arguments": json.dumps({"text": "action"})}]
            self._json(200, {"id": f"resp_{len(_Stub.calls)}", "object": "response", "created_at": 0,
                             "model": req["model"],
                             "status": "completed", "output": out, "parallel_tool_calls": True,
                             "tool_choice": "auto", "tools": [],
                             "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
                                       "input_tokens_details": {"cached_tokens": 0},
                                       "output_tokens_details": {"reasoning_tokens": 0}}})
            return
        msg = {"role": "assistant", "content": json.dumps({"lines": [{"id": 1, "ko": "안녕"}]}, ensure_ascii=False)}
        self._json(200, {"id": "x", "object": "chat.completion", "created": 0, "model": req["model"],
                         "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})


class _Env:
    """시험 동안만 환경변수를 바꾼다(None 은 지움)."""

    def __init__(self, **kv: str | None) -> None:
        self.kv, self.old = kv, {}

    def __enter__(self) -> None:
        for k, v in self.kv.items():
            self.old[k] = os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v

    def __exit__(self, *a) -> None:
        for k, v in self.old.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def test_llm_provider_choice() -> None:
    # Claude 키가 있으면 claude, 없고 OpenAI 키만 있으면 openai, 둘 다 없으면 '키가 없다'
    with _Env(ANTHROPIC_API_KEY="a", OPENAI_API_KEY="o"):
        assert llm.provider() == "claude" and type(llm.chat_model()).__name__ == "ClaudeChat"
    with _Env(ANTHROPIC_API_KEY="", OPENAI_API_KEY="o"):  # .env 에 빈 값으로 둔 키는 없는 것
        assert llm.provider() == "openai"
    with _Env(ANTHROPIC_API_KEY=None, OPENAI_API_KEY=None):
        assert llm.provider() == "" and "API 키 없음" in llm.describe()
        for call in (lambda: llm.structured("s", "u", {"type": "object"}), llm.chat_model):
            try:
                call()
                raise AssertionError("키 없이 불렀습니다")
            except llm.LLMError as e:
                assert str(e) == llm.NO_KEY_HELP, e
    with _Env(ANTHROPIC_API_KEY=None, OPENAI_API_KEY="o"):
        real = llm.OPENAI_MODEL
        llm.OPENAI_MODEL = ""
        try:
            llm.structured("s", "u", {"type": "object"})
            raise AssertionError("모델 없이 불렀습니다")
        except llm.LLMError as e:
            assert "DUBAPP_OPENAI_MODEL" in str(e), e
        finally:
            llm.OPENAI_MODEL = real


def test_llm_openai_structured_and_tools() -> None:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    real = llm.OPENAI_MODEL, llm.OPENAI_AGENT_MODEL
    llm.OPENAI_MODEL = llm.OPENAI_AGENT_MODEL = "gpt-test"
    llm._openai_obj = None  # 가짜 서버 주소로 새로 만들게
    try:
        with _Env(ANTHROPIC_API_KEY=None, OPENAI_API_KEY="k", OPENAI_BASE_URL=url):
            data, meta = llm.structured("sys", "user", {"type": "object"})
            assert data == {"lines": [{"id": 1, "ko": "안녕"}]} and meta["backend"] == "openai", (data, meta)
            req = _Stub.calls[-1]
            assert req["response_format"]["type"] == "json_schema" and req["model"] == "gpt-test", req
            assert req["_path"].endswith("/chat/completions") and req["reasoning_effort"] == llm.OPENAI_EFFORT, req
            from langchain_openai import ChatOpenAI
            assert isinstance(llm.chat_model(), ChatOpenAI)
            with llm.turn_deadline(100):
                assert llm._deadline_kwargs({})["timeout"] <= 50  # 한 번 다시 해도 마감 안
            job_dir = JOBS_DIR / f"{VID}_0-30"
            msg = chat_agent.run_turn(job_dir, "action 어디 나와?", lambda d: None, dub_state="script")
            assert msg["tools"] == ["find_lines"] and msg["text"] == "도구 결과를 봤어요.", msg
            assert msg["backends"] == ["openai"], msg
            agent_req = _Stub.calls[-1]
            assert agent_req["_path"].endswith("/responses") and agent_req["model"] == "gpt-test", agent_req
            assert agent_req["reasoning"] == {"effort": llm.OPENAI_AGENT_EFFORT}, agent_req
            assert any(i.get("type") == "function_call_output" for i in agent_req["input"]), agent_req["input"]
    finally:
        llm.OPENAI_MODEL, llm.OPENAI_AGENT_MODEL = real
        llm._openai_obj = None
        srv.shutdown()


def test_rrf_and_search() -> None:
    assert [i for i, _ in media_tools.rrf_merge([[3, 1, 2], [1, 3]])][:2] in ([1, 3], [3, 1])
    r = media_tools.search_captions(VID, "dog joke slides", 2)
    assert r["found"] and r["hits"][0]["start_sec"] == 300.0, r


# ---------------------------------------------------------------- 작업 그래프(시험용 실행기 fake_worker.py)

def _fake_worker(job_dir: Path, *extra: str) -> tuple[int, str]:
    import subprocess

    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "-X", "utf8", str(SAMPLE.parent / "fake_worker.py"), "--job-dir", str(job_dir),
                        *extra], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=300)
    return r.returncode, r.stdout + r.stderr


def test_graph_pause_and_resume() -> None:
    import job_graph

    job_dir = JOBS_DIR / f"{VID}_30-60"
    job_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(job_dir / "job.json", {"url": "x", "video_id": VID, "start": 30, "end": 60})
    rc, log = _fake_worker(job_dir, "--lipsync", "--until", "translate")
    assert rc == 0, log[-2000:]
    prog = read_json(job_dir / "progress_ls.json")
    assert prog["state"] == "script", prog
    assert "face_prep_start" in log and "[멈춤] 대본 확인 대기" in log, log[-1500:]
    hist = job_graph.history(job_dir)
    assert hist and hist[0]["next"] == ["script_gate"], hist[:2]   # 관문에서 멈춘 체크포인트
    # 만들기: 서버처럼 --from tts 로 다시 띄우면 관문 뒤부터 이어 간다
    rc, log = _fake_worker(job_dir, "--lipsync", "--from", "tts")
    assert rc == 0, log[-2000:]
    assert "관문에서 이어 감" in log, log[-1500:]
    nodes = log.split("지나간 노드:")[-1].splitlines()[0]
    assert "download" not in nodes and "tts" in nodes and "face_prep" in nodes and "finish" in nodes, nodes
    assert nodes.index("lipsync") > nodes.index("mix"), nodes
    prog = read_json(job_dir / "progress_ls.json")
    assert prog["state"] == "done" and (job_dir / "result_ls.mp4").is_file(), prog
    assert all(x["status"] in ("done", "skipped") for x in prog["stages"]), prog["stages"]  # 이어 가도 앞 단계 표시
    st = read_json(job_dir / "state.json")
    assert st["done"][-1] == "finish" and "tts" in st["done"] and "tts_qa" not in st["done"], st["done"]
    # 번역부터 다시(스타일 바꿈): 멈춘 관문이 없어도 처음부터 돌고 다시 관문에서 멈춘다
    rc, log = _fake_worker(job_dir, "--lipsync", "--from", "translate", "--until", "translate")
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


def test_claude_chat_api_messages() -> None:
    # LangChain 메시지가 Claude API 모양으로 바뀌는지(도구 결과 합치기, thinking 빼기), 답이 tool_calls 로 오는지
    from types import SimpleNamespace as NS

    from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
    from langchain_core.tools import tool

    @tool
    def find_lines(text: str) -> str:
        """대본에서 낱말을 찾는다."""
        return text

    seen = {}

    def fake(timeout, retries=3, **req):
        seen.update(req=req, timeout=timeout, retries=retries)
        return NS(stop_reason="tool_use", model=req["model"], usage=NS(input_tokens=7, output_tokens=3),
                  content=[NS(type="thinking", thinking=""), NS(type="text", text="찾아볼게요."),
                           NS(type="tool_use", id="toolu_2", name="find_lines", input={"text": "action"})])

    real = llm._create
    llm._create = fake
    try:
        msgs = [SystemMessage("규칙"), HumanMessage("action 어디?"),
                AIMessage(content=[{"type": "thinking", "thinking": "속생각"}, {"type": "text", "text": "볼게요"}],
                          tool_calls=[{"id": "toolu_a", "name": "find_lines", "args": {"text": "a"}},
                                      {"id": "toolu_b", "name": "find_lines", "args": {"text": "b"}}]),
                ToolMessage("1번", tool_call_id="toolu_a"), ToolMessage("", tool_call_id="toolu_b", status="error")]
        out = llm.ClaudeChat().bind_tools([find_lines]).invoke(msgs)
        req = seen["req"]
        assert req["system"] == "규칙" and req["model"] == llm.CLAUDE_AGENT_MODEL, req
        assert req["output_config"] == {"effort": llm.CLAUDE_AGENT_EFFORT}, req
        assert [m["role"] for m in req["messages"]] == ["user", "assistant", "user"], req["messages"]
        assert req["messages"][1]["content"] == [
            {"type": "text", "text": "볼게요"},  # thinking 은 다시 보내지 않는다
            {"type": "tool_use", "id": "toolu_a", "name": "find_lines", "input": {"text": "a"}},
            {"type": "tool_use", "id": "toolu_b", "name": "find_lines", "input": {"text": "b"}}], req["messages"][1]
        results = req["messages"][2]["content"]  # 동시에 부른 두 도구의 결과는 한 user 메시지에
        assert [r["tool_use_id"] for r in results] == ["toolu_a", "toolu_b"] and results[1].get("is_error"), results
        assert req["tools"][0]["name"] == "find_lines" and req["tools"][-1]["cache_control"], req["tools"]
        assert out.content == "찾아볼게요." and out.tool_calls[0]["args"] == {"text": "action"}, out
        assert out.usage_metadata["total_tokens"] == 10 and out.response_metadata["backend"] == "claude", out
        assert seen["timeout"] == 180 and seen["retries"] == 3, seen  # 마감 없으면 기본값
        with llm.turn_deadline(400):  # 두 번(180초씩)이 남은 시간에 들면 한 번 다시 한다
            llm.ClaudeChat().invoke([HumanMessage("x")])
        assert seen["timeout"] == 180 and seen["retries"] == 1, seen
        with llm.turn_deadline(100):  # 들지 않으면 남은 시간만큼 한 번만
            llm.ClaudeChat().invoke([HumanMessage("")])
        assert seen["timeout"] <= 100 and seen["retries"] == 0, seen
        assert seen["req"]["messages"] == [{"role": "user", "content": [{"type": "text", "text": "(빈 메시지)"}]}], seen
        with llm.turn_deadline(5):  # 마감이 거의 지났으면 부르지 않고 끝낸다
            try:
                llm.ClaudeChat().invoke([HumanMessage("x")])
                raise AssertionError("마감이 지났는데 불렀습니다")
            except llm.LLMError:
                pass
    finally:
        llm._create = real


def test_api_schema_for_structured_output() -> None:
    # 구조화 출력: 모든 object 에 additionalProperties false, 안 받는 배열·글자 제약은 뺀다(속성 이름은 그대로)
    s = {"type": "object", "properties": {
        "lines": {"type": "array", "minItems": 1, "items": {"type": "object", "properties": {
            "candidates": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3},
            "format": {"type": "string", "maxLength": 5}}}}}}
    out = llm.api_schema(s)
    item = out["properties"]["lines"]["items"]
    assert out["additionalProperties"] is False and item["additionalProperties"] is False, out
    assert out["properties"]["lines"]["minItems"] == 1, out
    assert item["properties"]["candidates"] == {"type": "array", "items": {"type": "string"}}, item
    assert item["properties"]["format"] == {"type": "string"}, item
    assert "additionalProperties" not in s, s  # 원본 스키마는 바꾸지 않는다


def test_history_merges_consecutive_agent_messages() -> None:
    msgs = agent_kit.history_messages([
        {"role": "user", "text": "만들어"}, {"role": "agent", "text": "만들게요"},
        {"role": "agent", "text": "다 만들었어요", "action": "status"}, {"role": "user", "text": "고마워"}])
    assert [m.type for m in msgs] == ["human", "ai", "human"], [m.type for m in msgs]
    assert "[알림] 다 만들었어요" in msgs[1].content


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


# ---------------------------------------------------------------- 역할 나누기: 길이 맞추기·줄 미리듣기·MOSS 합성 단계

FAKE_MOSS = Path(__file__).resolve().parent / "fake_moss.py"
FAKE_FRONT = Path(__file__).resolve().parent / "fake_front.py"


def test_length_fit_after_user_edit() -> None:
    """사용자는 뜻만 고치고(길이 무시), target 을 벗어난 줄은 시스템이 맞춘다. 판정은 코드, 다시 쓰기만 LLM."""
    import length_fit

    job_dir = make_job(f"{VID}_90-120")
    seg6 = next(x for x in chat_agent.load_script(job_dir) if x["segment_id"] == 6)
    target = seg6["target_ko_syllables"]
    long_ko = "그것은 입자의 질량과 그 입자가 이동하는 동안 겪는 모든 일과 관련이 있는 아주 길고 긴 대사입니다 정말로요"
    fitted_ko = "가" * target
    asked = []

    def fitter(lines):
        asked.extend(lines)
        return {x["id"]: fitted_ko for x in lines}

    m = ScriptedChat(script=[[call("edit_lines", edits=[{"n": 6, "ko": long_ko}])], "6번을 고쳤어요."])
    msg = chat_agent.run_turn(job_dir, "6번 더 친근하게", lambda d: None, dub_state="script", model_override=m,
                              fitter=fitter)
    assert [x["id"] for x in asked] == [6] and asked[0]["ko"] == long_ko, asked
    lo, hi = length_fit.window(target)
    assert asked[0]["min"] == lo and asked[0]["max"] == hi, asked[0]
    assert msg["changes"][0]["after"] == fitted_ko and "길이를 맞췄어요" in msg["note"], msg
    obs = [x for x in m.seen[1] if x.type == "tool"][-1].content
    assert "length_fitted" in str(obs) and '"verdict": "ok"' in str(obs), obs
    assert chat_agent.load_script(job_dir)[5]["translated_ko"] == fitted_ko
    # 범위 안의 고침은 LLM 을 부르지 않는다
    asked.clear()
    ok_ko = "나" * target
    m = ScriptedChat(script=[[call("edit_lines", edits=[{"n": 6, "ko": ok_ko}])], "고쳤어요."])
    chat_agent.run_turn(job_dir, "6번 말투만", lambda d: None, dub_state="script", model_override=m, fitter=fitter)
    assert not asked and chat_agent.load_script(job_dir)[5]["translated_ko"] == ok_ko
    # 맞추기가 실패하거나 더 나빠지면 사용자가 고친 대사를 그대로 둔다
    for bad in (lambda lines: (_ for _ in ()).throw(RuntimeError("llm down")), lambda lines: {6: long_ko + "더"}):
        m = ScriptedChat(script=[[call("edit_lines", edits=[{"n": 6, "ko": long_ko}])], "고쳤어요."])
        chat_agent.run_turn(job_dir, "6번 길게", lambda d: None, dub_state="script", model_override=m, fitter=bad)
        assert chat_agent.load_script(job_dir)[5]["translated_ko"] == long_ko


def _wait_dead(work: Path, timeout: float = 60.0) -> None:
    import preview

    t0 = time.time()
    while preview.state(work)["status"] == "running":
        assert time.time() - t0 < timeout, "미리듣기 프로세스가 안 끝남"
        time.sleep(0.2)


def test_preview_lines_spawn_and_stale() -> None:
    import preview

    job_dir = make_job(f"{VID}_120-150")
    work = job_dir / "work"
    for name in ("vocals.wav", "ref.wav"):
        (work / name).write_bytes(b"RIFF")
    st = read_json(job_dir / "state.json")
    st.update(vocals_wav=str(work / "vocals.wav"), ref_wav=str(work / "ref.wav"))
    write_json_atomic(job_dir / "state.json", st)
    real = (preview.MOSS_PY, preview.TTS_SCRIPT, preview.moss_missing)
    try:
        preview.moss_missing = lambda: ["MOSS-TTS 가상환경 파이썬: 없음"]
        code, out = preview.start(job_dir, [3])
        assert code == 503 and "MOSS" in out["error"], (code, out)
        preview.MOSS_PY, preview.TTS_SCRIPT, preview.moss_missing = Path(sys.executable), FAKE_MOSS, lambda: []
        code, out = preview.start(job_dir, [3, 4, 999])
        assert code == 202 and out["ids"] == [3, 4], (code, out)
        _wait_dead(work)
        script = chat_agent.load_script(job_dir)
        ready = preview.ready(work, script)
        assert set(ready) == {3, 4} and preview.state(work)["status"] == "idle", (ready, preview.state(work))
        # 이미 들은 줄은 다시 만들지 않는다
        assert preview.start(job_dir, [3]) == (200, {"status": "ready", "ids": [3]})
        # 대사가 바뀐 줄은 옛 소리를 보여 주지 않는다
        script[2]["translated_ko"] += " 바뀜"
        write_json_atomic(work / "manifest_translate.json", {"segments": script})
        assert set(preview.ready(work, chat_agent.load_script(job_dir))) == {4}
        code, out = preview.start(job_dir, [3])
        assert code == 202, (code, out)
        _wait_dead(work)
        assert set(preview.ready(work, chat_agent.load_script(job_dir))) == {3, 4}  # 앞서 들은 4번도 남음
        model = preview.MOSS_MODEL
        try:  # 모델(또는 원본 목소리)이 바뀌면 옛 소리를 보여 주지 않는다
            preview.MOSS_MODEL = "other/model"
            assert preview.ready(work, chat_agent.load_script(job_dir)) == {}
        finally:
            preview.MOSS_MODEL = model
        # 줄 구간이 바뀌면(받아쓰기를 다시 함) 대사가 같아도 옛 소리를 보여 주지 않는다
        script = chat_agent.load_script(job_dir)
        script[3]["start_sec"] += 0.5
        write_json_atomic(work / "manifest_translate.json", {"segments": script})
        assert set(preview.ready(work, chat_agent.load_script(job_dir))) == {3}
        # 빈 소리로 끝난 줄은 실패로 알리고, 같은 대사로는 다시 띄우지 않는다
        os.environ["FAKE_MOSS_FAIL"] = "5"
        code, out = preview.start(job_dir, [5])
        _wait_dead(work)
        assert preview.lines(work, chat_agent.load_script(job_dir))[5] == {"failed": True}
        assert preview.start(job_dir, [5])[0] == 200
        # 끝 표시 없이 죽은 미리듣기는 failed
        os.environ["FAKE_MOSS_CRASH"] = "1"
        code, out = preview.start(job_dir, [6])
        assert code == 202, (code, out)
        _wait_dead(work)
        assert preview.state(work)["status"] == "failed" and preview.state(work)["ids"] == [6], preview.state(work)
        # 만들기·취소로 일부러 끈 것은 실패로 보이지 않는다
        os.environ.pop("FAKE_MOSS_CRASH")
        os.environ["FAKE_MOSS_SLEEP"] = "30"
        code, out = preview.start(job_dir, [7])
        assert code == 202 and preview.state(work)["status"] == "running", (code, out)
        assert preview.kill(work) and preview.state(work)["status"] == "idle", preview.state(work)
    finally:
        for k in ("FAKE_MOSS_FAIL", "FAKE_MOSS_CRASH", "FAKE_MOSS_SLEEP"):
            os.environ.pop(k, None)
        preview.MOSS_PY, preview.TTS_SCRIPT, preview.moss_missing = real


def _voiced_job(job_id: str) -> Path:
    job_dir = make_job(job_id)
    work = job_dir / "work"
    for name in ("vocals.wav", "ref.wav"):
        (work / name).write_bytes(b"RIFF")
    st = read_json(job_dir / "state.json")
    st.update(vocals_wav=str(work / "vocals.wav"), ref_wav=str(work / "ref.wav"))
    write_json_atomic(job_dir / "state.json", st)
    return job_dir


def test_preview_waits_for_gpu_then_starts() -> None:
    """그래픽카드가 바쁘면 고친 줄을 기다리는 줄로 남기고, 대본 보기를 부를 때 비어 있으면 이어서 만든다.
    미리듣기는 전체에서 하나만 돌고, 기다려도 안 풀리는 거절은 남기지 않으며, 만들기를 누르면 기다림을 비운다."""
    import preview
    import server

    job_dir = _voiced_job(f"{VID}_180-210")
    work = job_dir / "work"
    real = (preview.MOSS_PY, preview.TTS_SCRIPT, preview.moss_missing, server.gpu_used_mib)
    try:
        preview.MOSS_PY, preview.TTS_SCRIPT, preview.moss_missing = Path(sys.executable), FAKE_MOSS, lambda: []
        runner = server.JobRunner()
        server.gpu_used_mib = lambda: 9000
        code, out = runner.preview_start(job_id := job_dir.name, [2, 3])
        assert code == 409 and out["busy"] == "gpu", (code, out)
        v = runner.chat_view(job_id, True)
        assert v["preview"]["waiting"] == [2, 3] and v["preview_available"], v["preview"]
        server.gpu_used_mib = lambda: 1000
        runner._gpu_seen = (0.0, None)  # 10초 저장값 무효화
        v = runner.chat_view(job_id, True)   # 비었으니 이어서 띄움
        assert v["preview"]["waiting"] == [] and v["preview"]["status"] in ("running", "idle"), v["preview"]
        _wait_dead(work)
        v = runner.chat_view(job_id, True)
        assert [x["n"] for x in v["script"] if x.get("audio")] == [2, 3], [x.get("audio") for x in v["script"]]
        assert "/preview/line_0002.wav?t=" in v["script"][1]["audio"]
        # 원본 목소리가 없는 작업(기다려도 안 풀림)은 기다리는 줄로 남기지 않는다
        bare = make_job(f"{VID}_210-240")
        code, out = runner.preview_start(bare.name, [2])
        assert code == 409 and not out.get("busy") and bare.name not in runner.preview_wait, (code, out)
        # 다른 구간 미리듣기가 도는 동안은 띄우지 않고 기다린다(모델 올리는 동안엔 메모리로 못 막음)
        other = _voiced_job(f"{VID}_240-270")
        os.environ["FAKE_MOSS_SLEEP"] = "30"
        assert runner.preview_start(job_id, [5])[0] == 202
        code, out = runner.preview_start(other.name, [2])
        assert code == 409 and out["busy"] == "preview" and runner.preview_wait[other.name] == [2], (code, out)
        # 만들기를 누르면 기다리던 미리듣기는 버린다(실행기 스레드가 실제로 돌리지 않게 다른 작업이 도는 척)
        with runner.lock:
            runner.current = ("dummy", False)
        try:
            assert runner.submit({"url": f"https://www.youtube.com/watch?v={VID}", "start": 240, "end": 270,
                                  "lipsync": False})[0] == 200
            assert other.name not in runner.preview_wait, runner.preview_wait
        finally:
            with runner.lock:
                runner.queue.clear()
                runner.current = None
        runner._stop_previews()
        assert preview.state(work)["status"] == "idle", preview.state(work)
    finally:
        os.environ.pop("FAKE_MOSS_SLEEP", None)
        preview.MOSS_PY, preview.TTS_SCRIPT, preview.moss_missing, server.gpu_used_mib = real


def test_stage_tts_moss_subprocess() -> None:
    """목소리 단계: MOSS 합성기를 따로 띄우고 결과로 manifest_tts 를 채운다. 실패한 줄은 기록, 다 실패면 멈춤."""
    import worker

    job_dir = _voiced_job(f"{VID}_150-180")
    work = job_dir / "work"
    st = read_json(job_dir / "state.json")

    class P:
        def update(self, *a, **k):
            pass

    real = (config.MOSS_PY, config.TTS_SCRIPT, config.moss_missing)
    try:
        config.MOSS_PY, config.TTS_SCRIPT, config.moss_missing = Path(sys.executable), FAKE_MOSS, lambda: []
        worker.BASE_ENV["FAKE_MOSS_FAIL"] = "2"  # 실행기는 시작 때 환경을 BASE_ENV 로 잡아 둔다
        worker.stage_tts(work, st, "cuda", P())
        tts = read_json(work / "manifest_tts.json")["segments"]
        assert all(s["raw_tts_path"].endswith(f"seg_{s['segment_id']:04d}_raw.wav") for s in tts), tts[0]
        assert tts[0]["tts_engine"] == "fake" and st["tts_failed"] == [2], st.get("tts_failed")
        n = len(tts)
        worker.BASE_ENV["FAKE_MOSS_FAIL"] = ",".join(str(i) for i in range(1, n + 2))
        try:
            worker.stage_tts(work, st, "cuda", P())
            raise AssertionError("다 실패했는데 멈추지 않음")
        except worker.StageError as e:
            assert "빈 소리" in str(e), e
    finally:
        worker.BASE_ENV.pop("FAKE_MOSS_FAIL", None)
        config.MOSS_PY, config.TTS_SCRIPT, config.moss_missing = real



def test_tts_cache_records_and_source() -> None:
    """pipeline/tts.py 를 가짜 processor·모델(CPU)로: 바뀐 줄만 생성, 깨진 캐시는 다시, 원본 소리가 바뀌면 전부 다시,
    미리듣기는 본 합성과 캐시를 같이 쓰고 앞서 들은 줄 기록을 남긴다."""
    import numpy as np
    import soundfile as sf
    import torch

    from pipeline import tts

    work = TMP / "tts_unit" / "work"
    work.mkdir(parents=True, exist_ok=True)
    sr = 16000
    rng = np.random.default_rng(0)
    sf.write(str(work / "vocals.wav"), (0.1 * rng.standard_normal(sr * 6)).astype(np.float32), sr)
    sf.write(str(work / "ref.wav"), (0.1 * rng.standard_normal(sr * 3)).astype(np.float32), sr)
    segs = [{"segment_id": i, "start_sec": 2.0 * (i - 1), "end_sec": 2.0 * i, "allowed_duration_sec": 1.8,
             "orig_duration_sec": 2.0, "translated_ko": f"대사 {i}", "actual_ko_syllables": 3} for i in (1, 2)]

    def write_script() -> None:
        write_json_atomic(work / "manifest_translate.json", {"segments": segs})

    calls = {"gen": 0, "enc": 0}

    class Tok:
        def to(self, _dev):
            return self

    class Cfg:
        audio_pad_token_id = 0
        sampling_rate = 24000

    class Proc:
        audio_tokenizer = Tok()
        model_config = Cfg()

        def encode_audios_from_wav(self, wavs, _sr):
            calls["enc"] += 1
            return [torch.tensor([len(wavs[0])])]

        def build_user_message(self, text, reference, language, tokens):
            return {"text": text, "tokens": tokens}

        def __call__(self, msgs, mode):
            return {"input_ids": torch.zeros(1, 3), "attention_mask": torch.ones(1, 3)}

        def _parse_text_codes(self, start, ids):
            return "x"

        def _parse_audio_codes(self, start, codes, return_stereo):
            return [torch.zeros(2, 2400)]

    class LM:
        def generate(self, **kw):
            calls["gen"] += 1
            return [(3, torch.ones(5, 3, dtype=torch.long))]

    def run(*extra: str) -> None:
        argv = sys.argv
        sys.argv = ["tts.py", "--work", str(work), "--vocals", str(work / "vocals.wav"), "--ref", str(work / "ref.wav"),
                    *extra]
        try:
            assert tts.main() == 0
        finally:
            sys.argv = argv

    real = (tts.DEV, tts.load_processor, tts.load_lm)
    tts.DEV, tts.load_processor, tts.load_lm = "cpu", lambda m, c: Proc(), lambda m: LM()
    try:
        write_script()
        run()
        rows = read_json(work / "s4_tts" / "result.json")["lines"]
        assert calls["gen"] == 2 and [r["text"] for r in rows] == ["대사 1", "대사 2"], (calls, rows)
        assert all(r["gen"].startswith(f"gen_{r['segment_id']:04d}_") and r["duration_sec"] == 0.1 for r in rows), rows
        run()
        assert calls["gen"] == 2, calls  # 그대로면 생성·복원 둘 다 건너뜀
        # 미리듣기: 바뀐 2번만 생성, 1번은 캐시. 미리 들은 2번은 본 합성에서 다시 생성하지 않는다
        segs[1]["translated_ko"] = "바뀐 대사"
        write_script()
        run("--only", "1,2", "--out", str(work / "preview"))
        assert calls["gen"] == 3, calls
        prev = {r["segment_id"]: r["text"] for r in read_json(work / "preview" / "result.json")["lines"]}
        assert prev == {1: "대사 1", 2: "바뀐 대사"}, prev
        run("--only", "1", "--out", str(work / "preview"))
        assert len(read_json(work / "preview" / "result.json")["lines"]) == 2  # 앞서 들은 2번 기록도 남음
        run()
        assert calls["gen"] == 3, calls
        assert read_json(work / "s4_tts" / "result.json")["lines"][1]["text"] == "바뀐 대사"
        # 깨진 생성 캐시(끊긴 쓰기)는 지우고 다시 만든다
        g = Path(read_json(work / "s4_tts" / "result.json")["lines"][0]["gen"])
        (work / "s4_moss" / g.name).write_bytes(b"broken")
        (work / "s4_tts" / "seg_0001_raw.wav").unlink()
        run()
        assert calls["gen"] == 4, calls
        # 원본 목소리가 바뀌면(분리를 다시 돌림) 참고 코드·생성 전부 다시
        enc = calls["enc"]
        sf.write(str(work / "vocals.wav"), (0.2 * rng.standard_normal(sr * 6)).astype(np.float32), sr)
        run()
        assert calls["gen"] == 6 and calls["enc"] > enc, calls
        # 대본에서 없어진 줄의 기록은 버린다
        del segs[1]
        write_script()
        run()
        assert [r["segment_id"] for r in read_json(work / "s4_tts" / "result.json")["lines"]] == [1]
    finally:
        tts.DEV, tts.load_processor, tts.load_lm = real


def test_asr_manifest_rules() -> None:
    """받아쓰기 결과 → 줄 목록: 빈 문장은 빼고, 시각 없는 문장은 앞 문장 끝에 붙이며, 허용 시간·목표 음절은 옛 규칙 그대로."""
    from pipeline.transcribe import build_manifest

    m = build_manifest([
        {"start": 1.0, "end": 3.0, "text": " First line. "},
        {"start": 3.4, "end": 3.4, "text": "Hi."},           # 길이 0 → 0.2초
        {"start": None, "end": None, "text": "Lost timing."},  # 정렬이 시각을 못 줌 → 앞 문장 끝
        {"start": 9.0, "end": 10.0, "text": "   "},           # 빈 문장
        {"start": 12.0, "end": 14.5, "text": "Last."},
    ])
    assert [x["segment_id"] for x in m] == [1, 2, 3, 4] and m[0]["source_en"] == "First line.", m
    assert m[0]["allowed_duration_sec"] == 2.2 and m[0]["target_ko_syllables"] == 11, m[0]  # 2.0 + min(0.4/2, 0.6)
    assert (m[1]["start_sec"], m[1]["end_sec"]) == (3.4, 3.6) and m[1]["target_ko_syllables"] == 6, m[1]  # 최소 6음절
    assert m[2]["start_sec"] == 3.6 and m[2]["end_sec"] == 3.8, m[2]
    assert m[3]["allowed_duration_sec"] == 2.9, m[3]  # 마지막 줄은 다음 쉼을 0.8 로 보고 그 절반 0.4 를 더함


def test_front_stages_subprocess() -> None:
    """분리·받아쓰기 단계: 앞단 환경의 도구를 따로 띄우고 결과 파일로 상태·manifest_asr 를 채운다. 없거나 실패하면 멈춤."""
    import numpy as np
    import soundfile as sf

    import pipeline.media
    import worker

    job_dir = make_job(f"{VID}_270-300")
    work = job_dir / "work"
    raw = work / "input" / "raw_44k.wav"
    raw.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(44100 * 6) / 44100
    sf.write(str(raw), (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), 44100)
    st = {"input_video": str(work / "input" / "video.mp4")}

    class P:
        def update(self, *a, **k):
            pass

    real = (config.FRONT_PY, config.SEPARATE_SCRIPT, config.ASR_SCRIPT, config.front_missing,
            pipeline.media.stage0_extract_media)
    try:
        config.front_missing = lambda: ["앞단 가상환경 파이썬: 없음"]
        try:
            worker.stage_separate(work, st, "cpu", P())
            raise AssertionError("앞단 환경 없이 넘어감")
        except worker.StageError as e:
            assert "앞단 환경" in str(e), e
        config.FRONT_PY, config.SEPARATE_SCRIPT, config.ASR_SCRIPT = Path(sys.executable), FAKE_FRONT, FAKE_FRONT
        config.front_missing = lambda: []
        pipeline.media.stage0_extract_media = lambda video, w: (raw, work / "input" / "silent.mp4")
        worker.stage_separate(work, st, "cpu", P())
        assert Path(st["vocals_wav"]).name == "vocals.wav" and Path(st["bgm_wav"]).is_file(), st
        assert st["separate_engine"] == "fake roformer" and st["raw_44k_wav"] == str(raw), st
        worker.stage_asr(work, st, "cpu", P())
        segs = read_json(work / "manifest_asr.json")["segments"]
        assert [x["source_en"] for x in segs] == ["Hello there.", "This is a test.", "Goodbye."], segs
        assert Path(st["ref_wav"]).is_file() and st["segments"] == 3 and st["asr_engine"] == "fake whisperx", st
        # 받아쓰기 입력은 분리 전 원본 소리
        assert Path(read_json(work / "s2_asr" / "asr.json")["audio"]) == raw.resolve()
        worker.BASE_ENV["FAKE_FRONT_FAIL"] = "1"
        try:
            worker.stage_asr(work, st, "cpu", P())
            raise AssertionError("받아쓰기 실패를 넘김")
        except worker.StageError as e:
            assert "받아쓰기" in str(e), e
    finally:
        worker.BASE_ENV.pop("FAKE_FRONT_FAIL", None)
        (config.FRONT_PY, config.SEPARATE_SCRIPT, config.ASR_SCRIPT, config.front_missing,
         pipeline.media.stage0_extract_media) = real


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
