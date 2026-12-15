"""코드 리뷰 고우선순위 수정 사항 회귀 테스트 (LLM·GPU·langchain 없이 호스트 Python 에서 바로 실행 가능).

    python -X utf8 tests/test_review_fixes.py
"""

from __future__ import annotations

import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import traceback
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "server") not in sys.path:
    sys.path.insert(1, str(REPO / "server"))

from pipeline import dubsel_bridge  # noqa: E402
from pipeline.audio_utils import compute_speech_gain_db  # noqa: E402
from pipeline.mix import RemixOptions, compute_segment_alignment_plan  # noqa: E402
from pipeline.transcribe import build_manifest  # noqa: E402
from pipeline.translate import count_ko_syllables  # noqa: E402
from pipeline.translate import translator as tr  # noqa: E402
from pipeline.utils import estimate_snr_db  # noqa: E402


class _SkipTest(Exception):
    pass


# ---------------------------------------------------------------- dubsel_bridge

def test_dubsel_numbers_to_ko_preserves_commas() -> None:
    assert dubsel_bridge.numbers_to_ko("1, 2, 3") == "일, 이, 삼"
    assert dubsel_bridge.numbers_to_ko("10, 그리고 20") == "십, 그리고 이십"
    assert dubsel_bridge.numbers_to_ko("10,000원") == "만원"
    assert dubsel_bridge.numbers_to_ko("1,234.5%") == "천이백삼십사점오 퍼센트"
    assert dubsel_bridge.numbers_to_ko("1969년 아폴로 11호") == "천구백육십구년 아폴로 십일호"


def test_dubsel_dotenv_value_comments_and_export() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="dubapp_dotenv_"))
    try:
        env_file = tmp / ".env"
        env_file.write_text(
            "# HF_TOKEN=commented_out\n"
            "export HF_TOKEN=hf_abc123 # inline comment\n"
            'QUOTED="val#with#hash" # trailing\n'
            "EMPTY=\n",
            encoding="utf-8",
        )
        assert dubsel_bridge.dotenv_value("HF_TOKEN", env_file) == "hf_abc123"
        assert dubsel_bridge.dotenv_value("QUOTED", env_file) == "val#with#hash"
        assert dubsel_bridge.dotenv_value("EMPTY", env_file) is None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_dubsel_prepare_multispeaker_and_retranslate_backup() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="dubapp_bridge_"))
    try:
        work = tmp / "work"
        (work / "s2_asr").mkdir(parents=True)
        (work / "s2_refs").mkdir(parents=True)
        vocals = work / "vocals.wav"
        ref = work / "s2_refs" / "ref_SPEAKER_00.wav"
        vocals.write_bytes(b"RIFF")
        ref.write_bytes(b"RIFF")

        segs_v1 = [
            {"segment_id": 1, "speaker_id": "SPEAKER_00", "start_sec": 0.0, "end_sec": 2.0,
             "orig_duration_sec": 2.0, "allowed_duration_sec": 2.0, "source_en": "Hello", "translated_ko": "옛 번역 일"},
            {"segment_id": 2, "speaker_id": "SPEAKER_01", "start_sec": 2.5, "end_sec": 4.5,
             "orig_duration_sec": 2.0, "allowed_duration_sec": 2.0, "source_en": "Hi", "translated_ko": "옛 번역 이"},
        ]
        dubsel_bridge.write_json(work / "s2_asr" / "asr.json", {"segments": segs_v1, "ref_wav": str(ref), "ref_segment": 1})
        dubsel_bridge.write_json(work / "s2_asr" / "whisperx.json", {
            "segments": [{"text": "Hello", "words": []}, {"text": "Hi", "words": []}]
        })
        dubsel_bridge.write_json(work / "manifest_translate.json", {"segments": segs_v1})

        clip = dubsel_bridge.prepare(work, vocals=vocals)
        refs = dubsel_bridge.read_json(clip / "refs.json")
        assert refs["speaker_map"] == {"SPEAKER_00": "SPEAKER_00", "SPEAKER_01": "SPEAKER_01"}, refs

        # 05_script_final 작성 후 apply → 백업 생성 및 target_ko_syllables 채워짐 확인
        dubsel_bridge.write_json(clip / "dubsel" / "05_script_final.json", {
            "mock": False,
            "segments": [
                {"seg_id": "s0001", "status": "ok", "text_ko": "옛 번역 일",
                 "chunks": [{"idx": 0, "start_ms": 0, "target_ms": 1800, "pause_after_ms": 200, "text": "옛 번역 일"}]},
            ],
        })
        applied = dubsel_bridge.apply(work)
        assert applied[0]["target_ko_syllables"] == 9, applied[0]
        assert (work / dubsel_bridge.SEG_BACKUP).is_file()

        # stage_translate 로 새 번역이 덮어씌워진 상황(dubsel 키 없음) → 구 백업을 무시하고 새 번역을 읽어야 함
        segs_v2 = [{**s, "translated_ko": s["translated_ko"].replace("옛", "새")} for s in segs_v1]
        dubsel_bridge.write_json(work / "manifest_translate.json", {"segments": segs_v2})
        loaded = dubsel_bridge._source_manifest(work)
        assert [r["translated_ko"] for r in loaded] == ["새 번역 일", "새 번역 이"], loaded

        # 이미 dubsel 적용본인데 백업(SEG_BACKUP)이 사라졌으면 조용히 넘기지 않고 FileNotFoundError (P-H2)
        dubsel_bridge.write_json(work / "manifest_translate.json", {"segments": applied})
        (work / dubsel_bridge.SEG_BACKUP).unlink()
        try:
            dubsel_bridge._source_manifest(work)
            raise AssertionError("백업 누락인데 _source_manifest 가 통과됨")
        except FileNotFoundError:
            pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- translator

def test_translator_json_extraction_and_acronyms() -> None:
    # 문자열 안 '}]' 및 본문 앞의 '[1]' 마커를 안전하게 통과해야 함
    raw = (
        "1. Context\n강연.\n2. Local context\n[1] 시작\n[2] 끝\n"
        '5. Final:\n[{"segment_id": 1, "translation_ko": "괄호 }] 테스트", "meta": [{"k": 1}]}]'
    )
    parsed = tr.last_json_array(raw)
    assert parsed == [{"segment_id": 1, "translation_ko": "괄호 }] 테스트", "meta": [{"k": 1}]}], parsed
    assert tr.last_json_array("결과 없음: []") == []
    assert tr.last_json_array("[1] 이건 줄 번호일 뿐") is None
    # 마크다운 체크박스 '- [ ]' 는 빈 JSON 배열로 보지 않고, 실제 최종 '[]' 가 앞선 배열을 덮어써야 함 (P-M2)
    assert tr.last_json_array("- [ ] 체크박스만 있고 JSON 깨짐 [{bad") is None
    assert tr.last_json_array('예시: [{"a": 1}]\n최종: []') == []
    # P2-M5 & P3-L3: 여러 줄 빈 배열 '[\n]' 은 허용하되, 깨진 JSON 문자열 내부의 '[]'·'[{}]' 는 배열로 오인하지 않아야 함
    assert tr.last_json_array("오류 없음:\n[\n]") == []
    assert tr.last_json_array('[{"segment_id": 1, "error": "괄호 [] 누락"}, {"segment_id": 2, "error": "broken') is None
    assert tr.last_json_array('[{"segment_id": 1, "error": "괄호 [{}] 누락"}, {"segment_id": 2, "error": "broken') is None
    assert count_ko_syllables(None) == 0

    # 기술 약어는 허용, 일반 영어 설명문은 거부
    assert not tr.has_english_word("GPU 메모리가 부족해요")
    assert not tr.has_english_word("API 키를 넣어 주세요")
    assert tr.has_english_word("This explains the fix")


def test_translator_fail_fast_and_max_tokens_check() -> None:
    calls = []

    def fake_missing(prompt: str, max_tokens: int) -> dict:
        calls.append(len(calls))
        return {"text": '[{"segment_id": 1, "translation_ko": "안녕"}]', "stop_reason": "end_turn"}

    segs = [
        {"segment_id": 1, "source_en": "Hi", "target_ko_syllables": 4},
        {"segment_id": 2, "source_en": "Bye", "target_ko_syllables": 4},
    ]
    try:
        tr.run(fake_missing, segs, lang="en", say=lambda _: None)
        raise AssertionError("누락 줄이 통과됨")
    except tr.TranslateError as e:
        assert "2번 줄" in str(e), e
    assert len(calls) == 1, f"step1 누락인데 검사단까지 호출됨: {len(calls)}"

    # CED 단계 max_tokens 잘림 감지
    answers = [
        {"text": '[{"segment_id": 1, "translation_ko": "안녕"}]', "stop_reason": "end_turn"},
        {"text": "[]", "stop_reason": "max_tokens"},
    ]
    try:
        tr.run(lambda p, max_tokens: answers.pop(0), segs[:1], lang="en", say=lambda _: None)
        raise AssertionError("CED max_tokens 잘림이 통과됨")
    except tr.TranslateError as e:
        assert "잘렸어요" in str(e), e

    # 빈 translation_ko 즉시 거부 (P-H3)
    try:
        tr.run(lambda p, max_tokens: {"text": '[{"segment_id": 1, "translation_ko": "   "}]', "stop_reason": "end_turn"},
               segs[:1], lang="en", say=lambda _: None)
        raise AssertionError("빈 번역이 통과됨")
    except tr.TranslateError as e:
        assert "비어" in str(e), e

    # CETC JSON 파싱 실패(None) 시 조용히 삼키지 않고 fail-fast (P-H4)
    cetc_bad = [
        {"text": '[{"segment_id": 1, "translation_ko": "안녕"}]', "stop_reason": "end_turn"},
        {"text": '[{"segment_id": 1, "error": "bad"}]', "stop_reason": "end_turn"},
        {"text": "JSON 이 깨진 응답 [{oops", "stop_reason": "end_turn"},
    ]
    try:
        tr.run(lambda p, max_tokens: cetc_bad.pop(0), segs[:1], lang="en", say=lambda _: None)
        raise AssertionError("CETC JSON 파싱 실패가 통과됨")
    except tr.TranslateError as e:
        assert "CETC" in str(e), e

    # P2-M4: CETC label 이 비문자열(list)이어도 TypeError 로 크래시하지 않고 안전하게 무시
    cetc_list_label = [
        {"text": '[{"segment_id": 1, "translation_ko": "안녕"}]', "stop_reason": "end_turn"},
        {"text": '[{"segment_id": 1, "error": "bad"}]', "stop_reason": "end_turn"},
        {"text": '[{"segment_id": 1, "label": ["NAM", "NUM"]}]', "stop_reason": "end_turn"},
    ]
    out_ok, _ = tr.run(lambda p, max_tokens: cetc_list_label.pop(0), segs[:1], lang="en", say=lambda _: None)
    assert out_ok[0]["translation_ko"] == "안녕"

    # 프롬프트 Rule 15 vs Example 2 일관성 확인
    for lang_dir in ("english", "chinese"):
        txt = (REPO / "pipeline" / "translate" / "prompts" / lang_dir / "step1_translate.txt").read_text(encoding="utf-8")
        assert "[11] 5분" not in txt, f"{lang_dir} 프롬프트 Example 2에 아라비아 숫자가 남아 있음"


# ---------------------------------------------------------------- audio_utils / mix

def test_true_sample_peak_and_dubsel_headroom() -> None:
    # 평균 RMS 는 작지만 단일 임펄스 피크가 0.85 인 파형 → 진피크 가드로 과도한 양수 게인을 막아야 함
    sr = 16000
    n = sr  # 1초
    frames = bytearray(n * 2)
    for i in range(n):
        val = 0.03 * math.sin(2.0 * math.pi * 220.0 * i / sr)
        if i == 8000:
            val = 0.85  # 순간 진피크
        pcm = max(-32767, min(32767, int(round(val * 32767.0))))
        struct.pack_into("<h", frames, i * 2, pcm)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))
    gain = compute_speech_gain_db(buf.getvalue(), target_rms_db=-18.0)
    # 20*log10(0.89/0.85) ≈ 0.40 dB (< 0.5 dB 데드밴드 → 0.0 dB)
    assert gain <= 0.5, f"순간 진피크(0.85)가 있는데 게인이 과도함: {gain} dB"

    # 작은 음량 클립에 peak=0.99 임펄스가 있어도 양수 부스트가 음수 감쇠로 바뀌지 않아야 함 (P-M1)
    frames2 = bytearray(frames)
    struct.pack_into("<h", frames2, 8000 * 2, int(round(0.99 * 32767.0)))
    buf2 = io.BytesIO()
    with wave.open(buf2, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames2))
    assert compute_speech_gain_db(buf2.getvalue(), target_rms_db=-18.0) == 0.0

    # P2-M6: 한쪽 채널만 큰 스테레오(L=0.90, R=0.0)에서도 모노 평균(0.45)이 아닌 실제 채널 피크(0.90)로 게인 제한
    st_frames = bytearray(n * 4)
    for i in range(n):
        l_val = 0.03 * math.sin(2.0 * math.pi * 220.0 * i / sr)
        if i == 8000:
            l_val = 0.90
        struct.pack_into("<hh", st_frames, i * 4, int(round(l_val * 32767.0)), 0)
    buf_st = io.BytesIO()
    with wave.open(buf_st, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(st_frames))
    assert compute_speech_gain_db(buf_st.getvalue(), target_rms_db=-18.0) == 0.0

    # dubsel 청크(max_headroom_sec=0.0)는 뒤 공백을 헤드룸으로 빌리지 않고 슬롯에 맞춰 가속(최대 1.35x)해야 함
    opts = RemixOptions(max_speed_clamp=1.10, max_headroom_borrow_sec=1.20)
    sp, dur = compute_segment_alignment_plan(
        2.5, slot_duration_sec=2.0, next_start_sec=3.5, seg_end_sec=2.0, options=opts, max_headroom_sec=0.0
    )
    assert sp == 1.25 and dur == 2.0, (sp, dur)

    # P3-M3: 마지막 세그먼트는 video_end_sec - seg_end_sec 범위까지만 헤드룸을 빌리고 필요 시 완만히 가속해야 함
    sp_end, dur_end = compute_segment_alignment_plan(
        2.09, slot_duration_sec=1.9, next_start_sec=None, seg_end_sec=29.9, options=opts, video_end_sec=30.0
    )
    assert sp_end > 1.0 and dur_end == 2.0, (sp_end, dur_end)


def test_transcribe_rounding_and_snr_guards() -> None:
    import numpy as np
    from pipeline.transcribe import pick_ref
    from pipeline import dubsel_bridge as db

    # 반올림 후 0초가 되지 않도록 0.2초 최소 길이 보장 (P-H5) 및 겹침 클램프 (P2-M7 I4)
    m = build_manifest([
        {"start": 1.001, "end": 1.004, "text": "Hi"},
        {"start": 1.05, "end": 2.0, "text": "Next"},
    ])
    assert m[0]["orig_duration_sec"] == 0.2 and m[0]["end_sec"] == 1.2, m[0]
    assert m[1]["start_sec"] >= m[0]["end_sec"], m

    # P2-M7 & P3-L2: dubsel_bridge._words 경계 클램핑(I3), 미정렬 정수 시각(I1), 단조 비감소(I2)
    ws = db._words(
        {"words": [{"word": "In", "start": 0.995, "end": 1.15}, {"word": "2014"}, {"word": "we", "start": 1.12, "end": 1.25}]},
        1000,
        1200,
    )
    assert ws[0] == {"w": "In", "start_ms": 1000, "end_ms": 1150}, ws
    assert ws[1]["start_ms"] == 1150 and ws[2]["start_ms"] >= ws[1]["start_ms"] and ws[2]["end_ms"] == 1200, ws

    # NaN, 무음, 25ms 미만 클립은 -50.0 dB 반환 (0.0 dB 로 정상 발화를 이기지 않아야 함)
    assert estimate_snr_db(np.array([np.nan, 0.1] * 2000, dtype=np.float32), 16000) == -50.0
    assert estimate_snr_db(np.zeros(16000, dtype=np.float32), 16000) == -50.0
    assert estimate_snr_db(np.full(100, 0.2, dtype=np.float32), 16000) == -50.0

    # P2-M1: >=1.0s 구간이 전부 무음(-50.0 dB)이면 조기 종료하지 않고 0.5s 정상 발화를 선택해야 함
    try:
        import soundfile as sf
    except ImportError:
        sf = None
    if sf is not None:
        tmp = Path(tempfile.mkdtemp(prefix="dubapp_ref_"))
        try:
            sr = 16000
            wav = np.zeros(sr * 4, dtype=np.float32)
            t = np.arange(int(0.5 * sr), dtype=np.float32) / sr
            wav[int(2.0 * sr) : int(2.5 * sr)] = 0.2 * np.sin(2.0 * np.pi * 300.0 * t)
            vpath = tmp / "vocals.wav"
            sf.write(str(vpath), wav, sr)
            segs = [
                {"segment_id": 1, "start_sec": 0.0, "end_sec": 1.5},  # 무음 1.5초
                {"segment_id": 2, "start_sec": 2.0, "end_sec": 2.5},  # 정상 발화 0.5초
            ]
            sid, snr = pick_ref(segs, vpath, tmp / "ref.wav")
            assert sid == 2 and snr > -50.0, (sid, snr)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- server / access

def test_access_docker_gate_caches_routes() -> None:
    import access

    calls = {"n": 0}
    real = access.own_networks

    def fake_nets():
        calls["n"] += 1
        return access.parse_route_table(
            "Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\n"
            "eth0\t000012AC\t00000000\t0001\t0\t0\t0\t0000FFFF\n"
        )

    access.own_networks = fake_nets
    try:
        gate = access.DockerGate(loopback_published=True)
        assert gate.client_ok("172.18.0.1")[0]
        assert gate.client_ok("172.18.0.2")[0]
        assert not gate.client_ok("192.168.1.5")[0]
        assert calls["n"] == 1, f"/proc/net/route 가 매 요청마다 열림: {calls['n']}"
    finally:
        access.own_networks = real


def test_server_subtitle_vtt_cancel_and_variant_in_use() -> None:
    import types
    import config as srv_cfg
    from jsonio import write_json_atomic

    tmp = Path(tempfile.mkdtemp(prefix="dubapp_srv_"))
    saved_mods = {k: sys.modules.get(k) for k in ("intake_agent", "llm", "server")}
    try:
        # langchain 미설치 환경에서도 server.py 핵심 로직(자막·취소·변형별 in_use·도구검사)을 검증한다
        for name in ("intake_agent", "llm"):
            if name not in sys.modules:
                sys.modules[name] = types.ModuleType(name)
        sys.modules.pop("server", None)
        import server as srv

        real_jobs = srv.JOBS_DIR
        srv.JOBS_DIR = tmp / "jobs"
        srv.JOBS_DIR.mkdir(parents=True, exist_ok=True)
        try:
            # 1) check_tools 에서 claude CLI 검사 제거 확인
            assert "claude" not in srv.check_tools()

            # 2) subtitle_vtt: mix 완료 시 manifest_mix 의 effective_start_sec 우선 + 겹침 클램프
            jid = "AAAAAAAAAAA_0-30"
            jdir = srv.JOBS_DIR / jid
            (jdir / "work").mkdir(parents=True)
            write_json_atomic(jdir / "work" / "manifest_translate.json", {"segments": [
                {"segment_id": 1, "start_sec": 0.0, "end_sec": 2.0, "translated_ko": "첫째 줄"},
                {"segment_id": 2, "start_sec": 2.0, "end_sec": 4.0, "translated_ko": "둘째 줄"},
            ]})
            write_json_atomic(jdir / "work" / "manifest_mix.json", {"segments": [
                {"segment_id": 1, "start_sec": 0.0, "end_sec": 2.0, "effective_start_sec": 0.5,
                 "synced_tts_duration_sec": 2.5, "translated_ko": "첫째 줄"},
                {"segment_id": 2, "start_sec": 2.0, "end_sec": 4.0, "effective_start_sec": 2.4,
                 "synced_tts_duration_sec": 1.5, "translated_ko": "둘째 줄"},
            ]})
            write_json_atomic(jdir / "state.json", {"done": ["translate", "tts", "mix"]})
            vtt_mixed = srv.subtitle_vtt(jid).decode("utf-8")
            assert "00:00:00.500 --> 00:00:02.400" in vtt_mixed, vtt_mixed  # 3.0s 가 다음 줄 2.4s 로 클램프됨
            assert "00:00:02.400 --> 00:00:03.900" in vtt_mixed, vtt_mixed

            # 재번역 후 mix 전(done 에 mix 없음) → manifest_translate 원본 시각으로 폴백
            write_json_atomic(jdir / "state.json", {"done": ["translate"]})
            vtt_tr = srv.subtitle_vtt(jid).decode("utf-8")
            assert "00:00:00.000 --> 00:00:02.000" in vtt_tr, vtt_tr

            # S2-L3: translate 가 done 에 없으면(재번역 진행 중) 구 대본을 자막으로 내보내지 않음
            write_json_atomic(jdir / "state.json", {"done": ["download"]})
            assert srv.subtitle_vtt(jid) is None
            write_json_atomic(jdir / "state.json", {"done": ["translate"]})

            # D2-M1: 빈 문자열 환경변수가 /app 으로 오인되지 않고 기본값을 반환해야 함
            assert srv_cfg._model_ref("", "org/default") == "org/default"
            assert srv_cfg._model_ref("   ", "org/default") == "org/default"

            # 3) variant_in_use, cancel() 즉시 canceled 반환, 취소 직후 재요청 시 queued 반환 및 중복 큐 방지 (S-H1)
            runner = srv.JobRunner.__new__(srv.JobRunner)
            runner.lock = srv.threading.RLock()
            runner.queue = srv.deque()
            runner.current = (jid, True)
            runner._run_id = 1
            runner.proc = None
            runner.canceled = False
            runner.wake = srv.threading.Event()
            assert runner.variant_in_use(jid, True) is True
            assert runner.variant_in_use(jid, False) is False
            st_after = runner.cancel(jid, True)
            assert st_after["state"] == "canceled", st_after
            assert runner.variant_in_use(jid, True) is False

            # 취소 직후(워커가 아직 정리 중) 같은 작업 재요청 → queued 반환 + 두 번 눌러도 큐 중복 안 됨
            code1, st1 = runner.submit({"url": f"https://www.youtube.com/watch?v=AAAAAAAAAAA", "start": 0, "end": 30, "lipsync": True})
            assert code1 == 200 and st1["state"] == "queued", (code1, st1)
            code2, st2 = runner.submit({"url": f"https://www.youtube.com/watch?v=AAAAAAAAAAA", "start": 0, "end": 30, "lipsync": True})
            assert code2 == 200 and st2["state"] == "queued" and len(runner.queue) == 1, (code2, st2, runner.queue)

            # 4) 실제 루프백 HTTP 서버 보안·계약 테스트 (D-H7, S-M4, L4, S2-H1, S2-M2, S2-M5)
            import http.client
            import threading

            had_describe = hasattr(srv.llm, "describe")
            orig_describe = getattr(srv.llm, "describe", None)
            srv.llm.describe = lambda: "fake-llm"  # type: ignore[attr-defined]
            real_runner = srv.RUNNER
            real_hosts = set(srv.LOCAL_HOSTS)
            srv.RUNNER = runner
            httpd = srv.ThreadingHTTPServer(("127.0.0.1", 0), srv.Handler)
            port = httpd.server_address[1]
            srv.LOCAL_HOSTS.update({f"127.0.0.1:{port}", f"localhost:{port}"})
            th = threading.Thread(target=httpd.serve_forever, daemon=True)
            th.start()
            try:
                def req(method: str, path: str, headers: dict | None = None, body: bytes | None = None):
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    try:
                        conn.request(method, path, body=body, headers=headers or {})
                        resp = conn.getresponse()
                        return resp.status, resp.read(), dict(resp.getheaders())
                    finally:
                        conn.close()

                # /api/health GET & HEAD(바디 0바이트)
                sc, b, _ = req("GET", "/api/health")
                assert sc == 200 and json.loads(b)["ok"] is True
                sc, b, _ = req("HEAD", "/api/health")
                assert sc == 200 and b == b""

                # 프록시 헤더 & DNS 리바인딩 Host 거부
                sc, _, _ = req("GET", "/api/health", headers={"X-Forwarded-For": "1.2.3.4"})
                assert sc == 403
                sc, _, _ = req("GET", "/api/health", headers={"X-Real-IP": "1.2.3.4"})
                assert sc == 403
                sc, _, _ = req("GET", "/api/health", headers={"Host": f"evil.example:{port}"})
                assert sc == 403

                # S2-M2: 초대형 job_id 요청이 ENAMETOOLONG 크래시 없이 404 반환
                sc, _, _ = req("GET", f"/api/jobs/AAAAAAAAAAA_{'9' * 200}-end")
                assert sc == 404, sc

                # POST X-Dubapp / Origin CSRF 거부
                sc, _, _ = req("POST", "/api/jobs", body=b"{}")
                assert sc == 403
                sc, _, _ = req("POST", "/api/jobs", headers={"X-Dubapp": "1", "Origin": "https://evil.com"}, body=b"{}")
                assert sc == 403

                # inf / bool 숫자 검증 → 400 (500 아님)
                sc, _, _ = req("POST", "/api/jobs", headers={"X-Dubapp": "1"},
                               body=json.dumps({"url": "https://www.youtube.com/watch?v=AAAAAAAAAAA", "start": "inf"}).encode())
                assert sc == 400
                sc, _, _ = req("POST", "/api/jobs", headers={"X-Dubapp": "1"},
                               body=json.dumps({"url": "https://www.youtube.com/watch?v=AAAAAAAAAAA", "start": True}).encode())
                assert sc == 400

                # /api/jobs/<id>/chat, /api/videos/<vid>, /media/<id>/subs.vtt, / 라우트 계약 확인
                sc, b, _ = req("GET", f"/api/jobs/{jid}/chat?lipsync=1")
                assert sc == 200 and json.loads(b)["job_id"] == jid
                sc, b, _ = req("GET", "/api/videos/AAAAAAAAAAA")
                assert sc == 200 and isinstance(json.loads(b)["jobs"], list)
                sc, b, _ = req("GET", f"/media/{jid}/subs.vtt?t={srv.MEDIA_TOKEN}")
                assert sc == 200 and b.startswith(b"WEBVTT")
                sc, _, _ = req("GET", "/")
                assert sc == 200

                # /media 및 /play 토큰·404·Range·416(S2-M5) 검증
                sc, _, _ = req("GET", f"/media/{jid}/result.mp4?t=wrong")
                assert sc == 403
                sc, _, _ = req("GET", f"/play/{jid}/result.mp4?t=wrong")
                assert sc == 403
                sc, _, _ = req("GET", f"/play/{jid}/result.mp4?t={srv.MEDIA_TOKEN}")
                assert sc == 404
                (jdir / "result.mp4").write_bytes(b"0123456789")
                sc, b, _ = req("GET", f"/media/{jid}/result.mp4?t={srv.MEDIA_TOKEN}", headers={"Range": "bytes=2-5"})
                assert sc == 206 and b == b"2345", (sc, b)
                sc, _, _ = req("GET", f"/media/{jid}/result.mp4?t={srv.MEDIA_TOKEN}", headers={"Range": "bytes=100-"})
                assert sc == 416, sc
                (jdir / "result_ls.mp4").write_bytes(b"")
                sc, _, _ = req("GET", f"/media/{jid}/result_ls.mp4?t={srv.MEDIA_TOKEN}", headers={"Range": "bytes=0-"})
                assert sc == 416, sc

                # S2-H1: 로그 포맷에서 ?t=<MEDIA_TOKEN> 마스킹 및 S3-M2: command 없는 유휴 타임아웃 안전 처리
                assert srv.MEDIA_TOKEN not in srv._LOG_TOKEN_RE.sub(r"\1***", f'"GET /play/{jid}/result.mp4?t={srv.MEDIA_TOKEN}&sub=1 HTTP/1.1" 200')
                bare_h = srv.Handler.__new__(srv.Handler)
                bare_h.log_date_time_string = lambda: "00:00:00"
                bare_h.log_message("Request timed out: %r", TimeoutError("idle"))
                # S3-L2 & 4차 검증: config 빈/공백/범위 초과 환경변수 안전 폴백 + manifest 유튜브 host_permissions 확인
                os.environ["DUBAPP_TEST_PORT_OVER"] = "99999"
                os.environ["DUBAPP_TEST_SPACE_STR"] = "   "
                try:
                    assert srv_cfg._env_int("DUBAPP_TEST_PORT_OVER", 8765, min_val=1, max_val=65535) == 8765
                    assert srv_cfg._env_str("DUBAPP_TEST_SPACE_STR", "fallback") == "fallback"
                finally:
                    os.environ.pop("DUBAPP_TEST_PORT_OVER", None)
                    os.environ.pop("DUBAPP_TEST_SPACE_STR", None)
                assert srv_cfg._env_float_str(("NON_EXISTENT_FLT_KEY",), "1.4", gt=0.0) == "1.4"
                manifest = json.loads((REPO / "extension" / "manifest.json").read_text(encoding="utf-8"))
                assert "https://www.youtube.com/*" in manifest.get("host_permissions", []), manifest
            finally:
                httpd.shutdown()
                httpd.server_close()
                th.join(timeout=5)
                srv.RUNNER = real_runner
                srv.LOCAL_HOSTS.clear()
                srv.LOCAL_HOSTS.update(real_hosts)
                if had_describe:
                    srv.llm.describe = orig_describe  # type: ignore[attr-defined]
                elif hasattr(srv.llm, "describe"):
                    delattr(srv.llm, "describe")
        finally:
            srv.JOBS_DIR = real_jobs
            _ = srv_cfg
    finally:
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        shutil.rmtree(tmp, ignore_errors=True)


def test_face_prep_stale_wait_and_fetch_models_and_mix_env() -> None:
    """S2-H3(face_prep stale 종료), D2-M1(fetch_models 빈 env), D2-M10(RemixOptions.from_env) 회귀 테스트."""
    import face_prep
    from jsonio import write_json_atomic
    from pipeline.mix import RemixOptions

    # 1) face_prep.wait(): 살아 있는 프로세스가 stale 상태면 즉시 kill 해야 함 (S2-H3)
    tmp = Path(tempfile.mkdtemp(prefix="dubapp_fp_"))
    try:
        work = tmp / "work"
        work.mkdir(parents=True)
        vid = tmp / "source.mp4"
        vid.write_bytes(b"new-video-bytes")
        write_json_atomic(work / face_prep.INFO_FILE, {
            "pid": 999999, "start": 12345, "video": str(vid.resolve()),
            "video_size": 1, "video_mtime_ns": 1,  # 현재 파일과 불일치 → stale
        })
        killed: list[int] = []
        real_pst, real_kt = face_prep.process_start_time, face_prep.kill_tree
        face_prep.process_start_time = lambda pid: 12345 if pid == 999999 else None
        face_prep.kill_tree = lambda pid: killed.append(pid)
        try:
            st = face_prep.state(work, str(vid))
            assert st["status"] == "stale" and st.get("pid") == 999999, st
            w = face_prep.wait(work, str(vid), timeout_s=5.0, poll_s=0.01)
            assert w["status"] == "stale" and killed == [999999], (w, killed)
        finally:
            face_prep.process_start_time, face_prep.kill_tree = real_pst, real_kt
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # 2) docker/fetch_models.py 빈 env 방어 (D2-M1)
    import importlib.util

    spec = importlib.util.spec_from_file_location("fetch_models_mod", REPO / "docker" / "fetch_models.py")
    assert spec and spec.loader
    fm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fm)
    seen_repos: list[tuple[str, str | None]] = []
    real_snap = fm._snapshot_cached
    saved_env = {k: os.environ.get(k) for k in ("DUBAPP_MOSS_MODEL", "DUBAPP_MOSS_CODEC", "DUBAPP_MOSS_REVISION", "DUBAPP_MOSS_CODEC_REVISION")}
    os.environ["DUBAPP_MOSS_MODEL"] = ""
    os.environ["DUBAPP_MOSS_CODEC"] = "   "
    os.environ["DUBAPP_MOSS_REVISION"] = "sha-m"
    os.environ["DUBAPP_MOSS_CODEC_REVISION"] = "sha-c"
    fm._snapshot_cached = lambda repo, revision=None, allow_patterns=None: seen_repos.append((repo, revision))
    try:
        fm.fetch_moss()
        assert seen_repos == [
            ("OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5", "sha-m"),
            ("OpenMOSS-Team/MOSS-Audio-Tokenizer-v2", "sha-c"),
        ], seen_repos
    finally:
        fm._snapshot_cached = real_snap
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # 3) RemixOptions.from_env() NaN/불리언 파싱
    saved_mix = {k: os.environ.get(k) for k in ("DUBAPP_MIX_BGM_VOLUME", "DUBAPP_MIX_DUCK_BGM")}
    os.environ["DUBAPP_MIX_BGM_VOLUME"] = "nan"
    os.environ["DUBAPP_MIX_DUCK_BGM"] = "false"
    try:
        opts = RemixOptions.from_env()
        assert opts.bgm_volume == 0.85 and opts.duck_bgm is False, opts
    finally:
        for k, v in saved_mix.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------------------------------------------------------- extension JS 로직 (node 또는 deno 가 있을 때)

def test_extension_js_validators() -> None:
    node = shutil.which("node")
    deno = shutil.which("deno")
    if not node and not deno:
        raise _SkipTest("node/deno 없음")

    if node:
        # 모든 확장 JS 파일 구문 검사
        for js in sorted((REPO / "extension").glob("*.js")):
            r = subprocess.run([node, "--check", str(js)], capture_output=True, text=True, encoding="utf-8")
            assert r.returncode == 0, f"{js.name} 구문 오류: {r.stderr}"

        # settings.js 의 ksdNormServer 와 background.js 의 apiUrlFor·playUrlOk 검증
        script = r"""
const fs = require('fs');
const vm = require('vm');
const path = require('path');
const ext = process.argv[1];

// 1) settings.js
const ctxS = { URL, chrome: { storage: { local: { get: async () => ({}) } } } };
vm.runInNewContext(fs.readFileSync(path.join(ext, 'settings.js'), 'utf8'), ctxS);
const norm = ctxS.ksdNormServer;
if (norm('8770') !== 'http://127.0.0.1:8770') throw new Error('8770 failed');
if (norm('80') !== 'http://127.0.0.1' || norm(norm('80')) !== 'http://127.0.0.1') throw new Error('port 80 idempotency failed');
if (norm('127.0.0.1') !== 'http://127.0.0.1:8765') throw new Error('bare host default port failed');
if (norm('http://localhost:8765/') !== 'http://localhost:8765') throw new Error('localhost failed');
if (norm('http://[::1]:8765') !== null) throw new Error('[::1] must be rejected');
if (norm('0') !== null) throw new Error('port 0 must fail');
if (norm('127.0.0.1:0') !== null) throw new Error('127.0.0.1:0 must fail');
if (norm('http://example.com:8765') !== null) throw new Error('remote host must fail');

// 2) background.js (apiUrlFor, playUrlOk)
const noopListener = { addListener: () => {} };
const ctxB = {
  URL,
  Set,
  crypto: { getRandomValues: (a) => a.fill(7) },
  importScripts: (f) => vm.runInContext(fs.readFileSync(path.join(ext, f), 'utf8'), vm.createContext(ctxB)),
  chrome: {
    sidePanel: { setPanelBehavior: () => Promise.resolve() },
    alarms: { onAlarm: noopListener, get: async () => null, create: async () => {}, clear: async () => {} },
    runtime: { id: 'ext-id', onMessage: noopListener, getURL: (p) => `chrome-extension://ext-id/${p}` },
    tabs: { onRemoved: noopListener, onUpdated: noopListener, query: async () => [] },
    storage: { local: { get: async () => ({}) }, session: { get: async () => ({}), set: async () => {}, remove: async () => {} }, onChanged: noopListener },
  },
};
vm.createContext(ctxB);
vm.runInContext(fs.readFileSync(path.join(ext, 'settings.js'), 'utf8'), ctxB);
const bgSrc = fs.readFileSync(path.join(ext, 'background.js'), 'utf8').replace("importScripts('settings.js');", '');
vm.runInContext(bgSrc, ctxB);

const server = 'http://127.0.0.1:8765';
if (!ctxB.apiUrlFor('/api/jobs/dQw4w9WgXcQ_0-30?lipsync=1', server)) throw new Error('valid job path rejected');
if (!ctxB.apiUrlFor('/api/videos/dQw4w9WgXcQ', server)) throw new Error('valid video path rejected');
if (ctxB.apiUrlFor('/api/jobs/dQw4w9WgXcQ_0-30/cancel', server) !== null) throw new Error('write cancel path must be blocked in ksd-api');
if (ctxB.apiUrlFor('/api/videos/dQw4w9WgXcQ/chat', server) !== null) throw new Error('chat path must be blocked in ksd-api');
if (ctxB.apiUrlFor('/api/../', server) !== null) throw new Error('traversal /api/../ allowed');
if (ctxB.apiUrlFor('/api/../../media/x', server) !== null) throw new Error('traversal media allowed');
if (ctxB.apiUrlFor('/api/jobs/dQw4w9WgXcQ_0-30\\..\\..', server) !== null) throw new Error('backslash allowed');

(async () => {
  const ok1 = await ctxB.playUrlOk('http://127.0.0.1:8765/play/dQw4w9WgXcQ_0-30/result_ls.mp4?t=abc_123-XYZ');
  const bad1 = await ctxB.playUrlOk('http://127.0.0.1:8765/play/../../evil/play/dQw4w9WgXcQ_0-30/result.mp4?t=abc');
  const bad2 = await ctxB.playUrlOk('http://127.0.0.1:8765/play/dQw4w9WgXcQ_0-30/result.mp4?t=abc#frag');
  const bad3 = await ctxB.playUrlOk('http://127.0.0.1:8765/play/dQw4w9WgXcQ_0-30/result.mp4?t=abc&dl=1');
  if (!ok1 || bad1 || bad2 || bad3) throw new Error(`playUrlOk mismatch: ${ok1},${bad1},${bad2},${bad3}`);
  console.log('JS_OK');
})().catch((e) => { console.error(e); process.exit(1); });
"""
        r = subprocess.run([node, "-e", script, str(REPO / "extension")], capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0 and "JS_OK" in r.stdout, f"JS 검증 실패: {r.stdout}\n{r.stderr}"
    else:
        # Docker 이미지에는 node 대신 deno 가 설치되어 있으므로 deno eval 로 동일 검증 수행 (D2-M6)
        deno_script = r"""
const ext = Deno.args[0];
for (const entry of Deno.readDirSync(ext)) {
  if (!entry.isFile || !entry.name.endsWith('.js')) continue;
  const src = Deno.readTextFileSync(`${ext}/${entry.name}`);
  new Function(src);  // 구문 오류 검증
}
const noopListener = { addListener: () => {} };
globalThis.chrome = {
  sidePanel: { setPanelBehavior: () => Promise.resolve() },
  alarms: { onAlarm: noopListener, get: async () => null, create: async () => {}, clear: async () => {} },
  runtime: { id: 'ext-id', onMessage: noopListener, getURL: (p) => `chrome-extension://ext-id/${p}` },
  tabs: { onRemoved: noopListener, onUpdated: noopListener, query: async () => [] },
  storage: { local: { get: async () => ({}) }, session: { get: async () => ({}), set: async () => {}, remove: async () => {} }, onChanged: noopListener },
};
globalThis.importScripts = () => {};
const settingsSrc = Deno.readTextFileSync(`${ext}/settings.js`);
const bgSrc = Deno.readTextFileSync(`${ext}/background.js`).replace("importScripts('settings.js');", '');
const exportsObj = (new Function(`${settingsSrc}\n${bgSrc}\nreturn { ksdNormServer, apiUrlFor, playUrlOk };`))();
const norm = exportsObj.ksdNormServer;
if (norm('8770') !== 'http://127.0.0.1:8770') throw new Error('8770 failed');
if (norm('80') !== 'http://127.0.0.1' || norm(norm('80')) !== 'http://127.0.0.1') throw new Error('port 80 idempotency failed');
if (norm('127.0.0.1') !== 'http://127.0.0.1:8765') throw new Error('bare host default port failed');
if (norm('http://localhost:8765/') !== 'http://localhost:8765') throw new Error('localhost failed');
if (norm('http://[::1]:8765') !== null) throw new Error('[::1] must be rejected');
if (norm('0') !== null || norm('127.0.0.1:0') !== null || norm('http://example.com:8765') !== null) throw new Error('norm guard failed');
const server = 'http://127.0.0.1:8765';
if (!exportsObj.apiUrlFor('/api/jobs/dQw4w9WgXcQ_0-30?lipsync=1', server)) throw new Error('valid job path rejected');
if (exportsObj.apiUrlFor('/api/jobs/dQw4w9WgXcQ_0-30/cancel', server) !== null) throw new Error('cancel must be blocked');
if (exportsObj.apiUrlFor('/api/../', server) !== null) throw new Error('traversal allowed');
const ok1 = await exportsObj.playUrlOk('http://127.0.0.1:8765/play/dQw4w9WgXcQ_0-30/result_ls.mp4?t=abc_123-XYZ');
const bad1 = await exportsObj.playUrlOk('http://127.0.0.1:8765/play/../../evil/play/dQw4w9WgXcQ_0-30/result.mp4?t=abc');
const bad2 = await exportsObj.playUrlOk('http://127.0.0.1:8765/play/dQw4w9WgXcQ_0-30/result.mp4?t=abc#frag');
const bad3 = await exportsObj.playUrlOk('http://127.0.0.1:8765/play/dQw4w9WgXcQ_0-30/result.mp4?t=abc&dl=1');
if (!ok1 || bad1 || bad2 || bad3) throw new Error('playUrlOk mismatch');
console.log('JS_OK');
"""
        r = subprocess.run([deno, "eval", deno_script, str(REPO / "extension")], capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0 and "JS_OK" in r.stdout, f"Deno JS 검증 실패: {r.stdout}\n{r.stderr}"


def main() -> int:
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    passed = skipped = failed = 0
    for fn in tests:
        try:
            fn()
            passed += 1
            print(f"PASS {fn.__name__}", flush=True)
        except _SkipTest as s:
            skipped += 1
            print(f"SKIP {fn.__name__} ({s})", flush=True)
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}", flush=True)
            traceback.print_exc()
    print(f"\n{passed} 통과, {skipped} 건너뜀, {failed} 실패 (전체 {len(tests)})", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
