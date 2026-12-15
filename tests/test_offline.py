"""LLM·GPU 없이 도는 시험. 저장소 루트(또는 도커 dub 환경)에서:

    docker compose exec dub python -X utf8 tests/test_offline.py

작업 폴더는 임시 폴더를 쓴다(DUBAPP_JOBS_DIR). 진짜 jobs 는 건드리지 않는다.
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

TMP = Path(tempfile.mkdtemp(prefix="dubapp_offline_"))
atexit.register(lambda: shutil.rmtree(TMP, ignore_errors=True))
os.environ["DUBAPP_JOBS_DIR"] = str(TMP / "jobs")
APP = Path(__file__).resolve().parents[1] / "server"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402,F401  (server/agents 와 pipeline 을 sys.path 에 넣는다)

# pytest 등으로 config 가 이미 import 된 뒤에도 반드시 임시 작업 폴더를 쓰도록 강제한다
config.JOBS_DIR = TMP / "jobs"

import agent_kit  # noqa: E402
import chat_log  # noqa: E402
import intake_agent  # noqa: E402
import llm  # noqa: E402
import media_tools  # noqa: E402
import memory  # noqa: E402
from config import JOBS_DIR  # noqa: E402
intake_agent.JOBS_DIR = JOBS_DIR
intake_agent.INTAKE_DIR = JOBS_DIR / "_intake"
media_tools.JOBS_DIR = JOBS_DIR
media_tools.SRC_DIR = JOBS_DIR / "_src"
memory.JOBS_DIR = JOBS_DIR
memory.STORE_PATH = JOBS_DIR / "_agent" / "memory.sqlite"
from jsonio import read_json, write_json_atomic  # noqa: E402
from scripted import ScriptedChat, call  # noqa: E402
from langchain_core.messages import HumanMessage  # noqa: E402

# 오프라인 테스트에서 HuggingFace 470MB 임베딩 모델 실다운로드를 막는다(BM25 하이브리드 경로 검증)
media_tools._get_embedder = lambda: None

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

def _reset_intake(vid: str = VID) -> None:
    shutil.rmtree(intake_agent.intake_dir(vid), ignore_errors=True)


def test_intake_search_then_start() -> None:
    _reset_intake()
    seed_video()
    intake_agent.add_user_message(VID, "배터리 얘기 나오는 데부터 1분")
    m = ScriptedChat(script=[
        [call("search_transcript", query="lithium batteries", k=3)],
        [call("start_dubbing", start_sec=130, end_sec=190, lipsync=True,
              reply="2:10부터 1분 더빙할게요.")],
    ])
    out = intake_agent.run(VID, "배터리 얘기 나오는 데부터 1분", CTX, [], model_override=m)
    assert out["action"] == "start", out
    assert (out["start"], out["end"], out["lipsync"]) == (130, 190, True) and "style" not in out, out
    assert out["tools"] == ["search_transcript", "start_dubbing"], out["tools"]
    # 검색 결과가 두 번째 모델 호출에 들어갔는지(ReAct: 관찰 → 다음 행동)
    tool_msgs = [x for x in m.seen[1] if x.type == "tool"]
    assert tool_msgs and "130" in str(tool_msgs[0].content), tool_msgs
    # 지금 상태(현재 위치)가 시스템 프롬프트 뒤쪽에 들어갔는지
    assert '"current_sec": 42' in m.systems[0]
    assert m.systems[0].index("규칙") < m.systems[0].rindex("[지금 상태]")  # 고정 규칙이 앞(접두부 캐시)


def test_intake_recall_preferences() -> None:
    _reset_intake()
    memory.remember_pref(VID, "Test talk", True, 130, 190)
    m = ScriptedChat(script=[[call("recall_preferences")], "지난번엔 입모양까지 했어요. 그대로 할까요?"])
    out = intake_agent.run(VID, "지난번처럼 해줘", CTX, [], model_override=m)
    assert out["action"] == "answer" and "입모양" in out["reply"], out
    tool_msgs = [x for x in m.seen[1] if x.type == "tool"]
    content = str(tool_msgs[0].content)
    assert "lipsync" in content and "130" in content and "style" not in content, content  # 장기 기억(Store)에서 꺼냄


def test_intake_long_needs_confirmation() -> None:
    _reset_intake()
    m = ScriptedChat(script=[[call("start_dubbing", start_sec=0, end_sec=0, lipsync=True,
                                   reply="처음부터 끝까지 할게요.")]])
    out = intake_agent.run(VID, "전체 다 해줘", CTX, [], model_override=m)
    assert out["action"] == "answer" and out.get("long_warn") == {"start": 0, "end": None}, out


def test_intake_call_limit_stops_loop() -> None:
    _reset_intake()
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
    trace_p = intake_agent.intake_dir(VID) / "trace.jsonl"
    if not trace_p.is_file():
        test_intake_search_then_start()
    lines = trace_p.read_text(encoding="utf-8").splitlines()
    events = [json.loads(x)["event"] for x in lines]
    assert "agent_start" in events and "tool_end" in events and "llm" in events, set(events)


# ---------------------------------------------------------------- LLM 계층: Claude 키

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


def test_llm_needs_claude_key() -> None:
    # Claude 키가 있으면 ClaudeChat, 없거나 빈 값(.env 에 빈 값으로 둔 키)이면 '키가 없다'
    with _Env(ANTHROPIC_API_KEY="a"):
        assert llm.provider() == "claude" and type(llm.chat_model()).__name__ == "ClaudeChat"
    for empty in (None, ""):
        with _Env(ANTHROPIC_API_KEY=empty):
            assert llm.provider() == "" and "API 키 없음" in llm.describe()
            try:
                llm.chat_model()
                raise AssertionError("키 없이 불렀습니다")
            except llm.LLMError as e:
                assert str(e) == llm.NO_KEY_HELP, e


def test_rrf_and_search() -> None:
    seed_video()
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
    assert nodes.index("face_prep") > nodes.index("tts"), nodes
    assert nodes.index("lipsync") > nodes.index("mix") and nodes.index("lipsync") > nodes.index("face_prep"), nodes
    prog = read_json(job_dir / "progress_ls.json")
    assert prog["state"] == "done" and (job_dir / "result_ls.mp4").is_file(), prog
    assert all(x["status"] in ("done", "skipped") for x in prog["stages"]), prog["stages"]  # 이어 가도 앞 단계 표시
    st = read_json(job_dir / "state.json")
    assert st["done"][-1] == "finish" and "tts" in st["done"] and "tts_qa" not in st["done"], st["done"]
    # 번역부터 다시(스타일 바꿈): 멈춘 관문이 없어도 처음부터 돌고 다시 관문에서 멈춘다
    rc, log = _fake_worker(job_dir, "--lipsync", "--from", "translate", "--until", "translate")
    assert rc == 0 and read_json(job_dir / "progress_ls.json")["state"] == "script", log[-1500:]
    assert job_graph.history(job_dir)[0]["next"] == ["script_gate"]


def test_graph_oneclick_defers_face_prep_after_tts() -> None:
    """원클릭 실행(until=None): MOSS-TTS 와 GPU 경합을 막기 위해 face_prep_start 를 defer 하고 tts 뒤 mix 와 병렬 실행."""
    job_dir = JOBS_DIR / f"{VID}_60-90"
    job_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(job_dir / "job.json", {"url": "x", "video_id": VID, "start": 60, "end": 90})
    rc, log = _fake_worker(job_dir, "--lipsync")
    assert rc == 0, log[-2000:]
    nodes = log.split("지나간 노드:")[-1].splitlines()[0]
    assert "face_prep_start:defer" in nodes, nodes
    assert nodes.index("face_prep") > nodes.index("tts"), nodes
    assert nodes.index("lipsync") > nodes.index("mix") and nodes.index("lipsync") > nodes.index("face_prep"), nodes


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
        # 원본 목소리가 바뀌면(분리를 다시 돌림) 참고 코드·생성 전부 다시(길이 변경으로 mtime 해상도 독립)
        enc = calls["enc"]
        sf.write(str(work / "vocals.wav"), (0.2 * rng.standard_normal(int(sr * 6.2))).astype(np.float32), sr)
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


# ---------------------------------------------------------------- 번역: 번역단(대본 전체를 한 번에) + 검사단(CED → CETC → 수정)

class _FakeTranslator:
    """번역단·검사단이 부르는 순서대로 정해 둔 답을 돌려주는 가짜 모델(translator.Claude 자리)."""

    def __init__(self, answers: list[str]) -> None:
        self.answers, self.prompts = list(answers), []
        self.tokens_in = self.tokens_out = 0

    def __call__(self, prompt: str, max_tokens: int) -> dict:
        self.prompts.append(prompt)
        return {"text": self.answers.pop(0), "stop_reason": "end_turn"}

    def cost(self) -> float:
        return 0.0


def _asr_segments() -> list[dict]:
    return json.loads((SAMPLE / "manifest_asr.json").read_text(encoding="utf-8"))["segments"]


def _first_answer(segs: list[dict], **extra: dict) -> str:
    """번역단 답: 1번 섹션(맥락 분석) → 2번 섹션 → 마지막에 최종 번역 JSON 배열."""
    final = [{"segment_id": s["segment_id"], "translation_ko": f"대사 {s['segment_id']}", **extra.get(str(s["segment_id"]), {})}
             for s in segs]
    return "1. 맥락 분석\n물리 강연, 화자 한 명.\n\n2. 줄마다 단서\n없음\n\n최종 번역:\n" + json.dumps(final, ensure_ascii=False)


def test_dub_translation_translate_then_check() -> None:
    from pipeline.translate import translator as tr

    quiet = lambda m: None  # noqa: E731
    segs = _asr_segments()
    ced = [{"segment_id": i, "error": "의심"} for i in (2, 3, 4)]
    cetc = [{"segment_id": 2, "label": "NUM", "reason": "숫자"}, {"segment_id": 3, "label": "NOT", "reason": "괜찮음"},
            {"segment_id": 4, "label": "SEN", "reason": "뜻이 뒤집힘"}]
    fix = [{"segment_id": 2, "translation_ko": "고친 대사 2"}, {"segment_id": 3, "translation_ko": "고친 대사 3"},
           {"segment_id": 4, "translation_ko": "This explains the fix"}]
    m = _FakeTranslator([_first_answer(segs, **{"1": {"asr_suspect": "Feynman?"}}),
                         *(json.dumps(x, ensure_ascii=False) for x in (ced, cetc, fix))])
    steps = []
    rows, log = tr.run(m, segs, say=quiet, on_step=steps.append)
    assert steps == ["translate", "ced", "cetc", "fix"] and log["lang"] == "en", (steps, log["lang"])
    by = {r["segment_id"]: r for r in rows}
    assert by[2]["translation_ko"] == "고친 대사 2" and by[2]["translation_before_revision"] == "대사 2", by[2]
    assert by[2]["cetc"] == {"label": "NUM", "reason": "숫자"}, by[2]
    assert by[3]["translation_ko"] == "대사 3" and "cetc" not in by[3], by[3]  # 검사자 B 가 NOT 이면 안 고침
    assert by[4]["translation_ko"] == "대사 4" and by[4]["cetc"]["label"] == "SEN", by[4]  # 영어 설명이 섞인 수정은 버림
    assert "translation_before_revision" not in by[4] and by[1]["asr_suspect"] == "Feynman?", (by[4], by[1])
    assert all(r["source_en"] == s["source_en"] for r, s in zip(rows, segs))
    # 프롬프트: 자리({{…}})는 다 채우고 '//' 설명 줄은 보내지 않는다. 대본 줄은 [번호] | 화자 | 목표 음절 | 원문
    assert all("{{" not in p and not any(x.lstrip().startswith("//") for x in p.splitlines()) for p in m.prompts)
    s1 = segs[0]
    assert f"[1] | {s1['speaker_id']} | {s1['target_ko_syllables']} | {s1['source_en']}" in m.prompts[0]
    assert "물리 강연" in m.prompts[1] and "줄마다 단서" not in m.prompts[1]  # 검사단에는 맥락 분석(1번 섹션)만

    # 원문 글자가 한자면 중국어 프롬프트. 검사자 A 가 오류 없다고 하면 호출 2번으로 끝
    zh = [{"segment_id": 1, "source_en": "我们今天讨论物理学的基本原理", "target_ko_syllables": 10}]
    m = _FakeTranslator([json.dumps([{"segment_id": 1, "translation_ko": "물리"}]), "[]"])
    rows, log = tr.run(m, zh, say=quiet)
    want = tr.fill(tr.read_prompt(tr.PROMPTS_ROOT / "chinese", "step1_translate.txt"),
                   transcript="[1] | SPEAKER | 10 | 我们今天讨论物理学的基本原理")
    assert log["lang"] == "zh" and m.prompts[0] == want and len(m.prompts) == 2, log
    assert rows[0]["translation_ko"] == "물리" and log["ced"] == [], (rows, log)

    # 앞단(전사)이 알려 준 언어를 따른다(표기가 달라도 됨). en·zh 밖이면 프롬프트가 없어 멈춘다
    assert tr.choose_language(zh, "source_en", "zh-CN", quiet) == "zh"
    assert tr.choose_language(segs, "source_en", "English", quiet) == "en"
    assert tr.choose_language(zh, "source_en", "en", quiet) == "en"  # 글자와 달라도 앞단 값
    try:
        tr.choose_language(segs, "source_en", "ja", quiet)
        raise AssertionError("지원하지 않는 언어를 넘겼습니다")
    except tr.TranslateError:
        pass

    # 답에 빠진 줄이 있으면 멈춘다
    try:
        tr.run(_FakeTranslator([_first_answer(segs[:1]), "[]"]), segs[:2], say=quiet)
        raise AssertionError("빠진 줄을 넘겼습니다")
    except tr.TranslateError as e:
        assert "2번 줄" in str(e), e


def test_stage_translate_uses_dub_translation() -> None:
    import worker
    from pipeline.translate import translator as tr

    job_dir = make_job(f"{VID}_210-240")
    work = job_dir / "work"
    segs = _asr_segments()
    write_json_atomic(work / "manifest_asr.json", {"segments": segs})
    made = []

    class FakeClaude(_FakeTranslator):
        def __init__(self, model: str, say) -> None:
            super().__init__([_first_answer(segs), "[]"])
            made.append(model)

    class P:
        def __init__(self) -> None:
            self.seen = []

        def update(self, frac=None, detail=None) -> None:
            self.seen.append(detail)

    real = tr.Claude
    tr.Claude = FakeClaude
    try:
        with _Env(ANTHROPIC_API_KEY="k"):
            p = P()
            worker.stage_translate({}, work, {}, p, 0)
        with _Env(ANTHROPIC_API_KEY=None):  # 키가 없으면 모델을 부르지 않고 알린다
            try:
                worker.stage_translate({}, work, {}, P(), 0)
                raise AssertionError("키 없이 번역했습니다")
            except worker.StageError as e:
                assert str(e) == llm.NO_KEY_HELP, e
    finally:
        tr.Claude = real
    out = chat_log.load_script(job_dir)
    assert [x["translated_ko"] for x in out] == [f"대사 {s['segment_id']}" for s in segs], out
    assert all("translation_ko" not in x for x in out) and made == [worker.CLAUDE_MODEL], made
    log = read_json(work / "s3_translate" / "log.json")
    assert log["lang"] == "en" and [c["step"] for c in log["calls"]] == ["translate", "ced"], log
    assert p.seen == [f"{len(segs)}문장 대본 전체 번역 중", "검사: 오류가 있는 줄 찾는 중"], p.seen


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
