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
import chat_log  # noqa: E402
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


# ---------------------------------------------------------------- 추적 기록

def test_trace_written() -> None:
    lines = (intake_agent.intake_dir(VID) / "trace.jsonl").read_text(encoding="utf-8").splitlines()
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
            out = intake_agent.run(VID, "챕터 알려줘", CTX, [])
            assert out["tools"] == ["video_overview"] and out["reply"] == "도구 결과를 봤어요.", out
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


# ---------------------------------------------------------------- Claude API 메시지 모양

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


# ---------------------------------------------------------------- MOSS 합성 단계

FAKE_MOSS = Path(__file__).resolve().parent / "fake_moss.py"
FAKE_FRONT = Path(__file__).resolve().parent / "fake_front.py"


def _voiced_job(job_id: str) -> Path:
    job_dir = make_job(job_id)
    work = job_dir / "work"
    for name in ("vocals.wav", "ref.wav"):
        (work / name).write_bytes(b"RIFF")
    st = read_json(job_dir / "state.json")
    st.update(vocals_wav=str(work / "vocals.wav"), ref_wav=str(work / "ref.wav"))
    write_json_atomic(job_dir / "state.json", st)
    return job_dir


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
    """pipeline/tts.py 를 가짜 processor·모델(CPU)로: 바뀐 줄만 생성, 깨진 캐시는 다시, 원본 소리가 바뀌면 전부 다시."""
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
        segs[1]["translated_ko"] = "바뀐 대사"
        write_script()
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


# ---------------------------------------------------------------- 번역: 시작 전 대화의 번역 요구를 그대로 넣고 한 번에

def test_translator_payload_has_style() -> None:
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
        tr = claude_translate.make_cli_translator(title="Ep 3", style="친근한 반말로", salt="t")
        segs = [{"segment_id": 1, "source_en": "knife is gone.", "allowed_duration_sec": 2, "target_ko_syllables": 8},
                {"segment_id": 2, "source_en": "give me that.", "allowed_duration_sec": 2, "target_ko_syllables": 8}]
        asyncio.run(tr(segs, glossary={"TED": "테드"}))
    finally:
        llm.structured = real
    req = seen[0]
    assert req["style_request"] == "친근한 반말로" and req["glossary"] == {"TED": "테드"}, req
    assert len(seen) == 1 and [x["id"] for x in req["lines"]] == [1, 2], seen  # 점검·고치기 없이 한 번
    assert all(set(x) == {"id", "en", "seconds", "target_syllables"} for x in req["lines"]), req["lines"]
    assert segs[0]["generated_candidates"] == ["가", "나", "다"]


def test_stage_translate_uses_job_style() -> None:
    import pipeline.translate as s3
    import worker

    job_dir = make_job(f"{VID}_210-240")
    work = job_dir / "work"
    write_json_atomic(work / "manifest_asr.json", {"segments": chat_log.load_script(job_dir)})
    seen = {}

    def fake_rerank(segs_, **kw):
        seen["glossary"] = kw.get("glossary")
        seen["translator"] = s3.translate_all_segments_with_claude
        for x in segs_:
            x["translated_ko"] = "번역"

    class P:
        def update(self, *a, **k):
            pass

    real = s3.stage3_translate_and_rerank, s3.translate_all_segments_with_claude
    s3.stage3_translate_and_rerank = fake_rerank
    try:
        st = {"title": "Ep 4"}
        worker.stage_translate({"style": "반말로"}, work, st, P(), 0)
    finally:
        s3.stage3_translate_and_rerank, s3.translate_all_segments_with_claude = real
    assert seen["glossary"] == {} and "style_agent" not in st, (seen, st)
    assert all(x["translated_ko"] == "번역" for x in chat_log.load_script(job_dir))
    assert not (work / "s3_agent").exists()  # 지침·점검 단계 없음


def test_script_view_is_read_only() -> None:
    job_dir = make_job(f"{VID}_240-270")
    v = chat_log.view(job_dir, False)
    assert v["ready"] and v["script"] and v["script_dirty"] and not v.get("rendered"), v
    assert "can_undo" not in v and "guide" not in v, v.keys()
    assert chat_log.script_changed_since_tts(job_dir)
    write_json_atomic(job_dir / "work" / "manifest_tts.json", {"segments": chat_log.load_script(job_dir)})
    assert not chat_log.script_changed_since_tts(job_dir)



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
