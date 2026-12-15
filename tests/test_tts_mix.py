"""통합 TTS(pipeline/audio_utils.py, pipeline/tts.py) 및 리믹싱(pipeline/mix.py) 오프라인 검증 시험.

표준 라이브러리 + numpy + ffmpeg/ffprobe만으로(GPU·torch·soundfile 없이도 모의 어댑터로) 핵심 동작을 검증한다.

    python -X utf8 tests/test_tts_mix.py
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
import types
import wave
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "server") not in sys.path:
    sys.path.insert(1, str(REPO / "server"))

from pipeline.audio_utils import (  # noqa: E402
    MAX_REF_AUDIO_DURATION_SEC,
    analyze_wav_speech_metrics,
    build_atempo_filter,
    compute_guided_duration,
    compute_speaker_seed,
    compute_speech_gain_db,
    convert_audio_to_ref_wav,
    find_best_subwindow,
    resolve_target_tokens,
)
from pipeline.mix import (  # noqa: E402
    RemixOptions,
    TimelineSegment,
    align_segment_audio_file,
    compute_effective_timeline,
    compute_segment_alignment_plan,
    probe_media_info,
    stage5_postprocess_and_mux,
)

HAS_FFMPEG = bool(shutil.which("ffmpeg"))
HAS_FFPROBE = bool(shutil.which("ffprobe"))


def _make_wav_bytes(
    *,
    duration_sec: float = 1.5,
    amp: float = 0.2,
    sample_rate: int = 48000,
    freq: float = 220.0,
    active_ranges: list[tuple[float, float, float]] | None = None,
) -> bytes:
    n = max(1, int(round(duration_sec * sample_rate)))
    frames = bytearray(n * 2)
    for i in range(n):
        t = i / float(sample_rate)
        if active_ranges is None:
            val = amp * math.sin(2.0 * math.pi * freq * t)
        else:
            val = 0.0
            for s, e, r_amp in active_ranges:
                if s <= t <= e:
                    val = r_amp * math.sin(2.0 * math.pi * freq * t)
                    break
        pcm = max(-32767, min(32767, int(round(val * 32767.0))))
        struct.pack_into("<h", frames, i * 2, pcm)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def _make_silent_h264_mp4(dest: Path, duration_sec: float = 6.0) -> None:
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"color=c=navy:s=320x240:r=24:d={duration_sec:.2f}",
        "-an", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        str(dest),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    assert proc.returncode == 0 and dest.is_file() and dest.stat().st_size > 0, proc.stderr[-300:]


# ---------------------------------------------------------------- audio_utils 시험

def test_speaker_seed_determinism() -> None:
    s1 = compute_speaker_seed("SPEAKER_00", attempt=1)
    s2 = compute_speaker_seed("SPEAKER_00", attempt=1)
    s3 = compute_speaker_seed("SPEAKER_00", attempt=2)
    s4 = compute_speaker_seed("SPEAKER_01", attempt=1)
    assert s1 == s2 and s1 != s3 and s1 != s4, (s1, s2, s3, s4)
    assert 1 <= s1 <= (1 << 31) - 1


def test_guided_duration_and_tokens() -> None:
    # 짧은 대사에 지나치게 긴 슬롯 → 자연 속도 유지를 위해 None
    assert compute_guided_duration("네 맞아요", 5.0, "ko") is None
    assert resolve_target_tokens("네 맞아요", target_duration_sec=5.0, auto_duration_guard=True) is None
    # 가드 끄면 그대로 토큰 환산
    assert resolve_target_tokens("네 맞아요", target_duration_sec=5.0, auto_duration_guard=False) == 62
    # 지나치게 짧은 슬롯 → 최소 명료 길이(min_dur)로 상향 보정
    text = "버클리는 늘 시대를 앞섰습니다. 언론 자유 운동을 이끌었죠."
    guided = compute_guided_duration(text, 0.5, "ko")
    assert guided is not None and guided > 2.5, guided
    # 자연 범위 안 슬롯 → 그대로 유지
    mid = compute_guided_duration("안녕하세요 반갑습니다 여러분", 2.4, "ko")
    assert mid == 2.4, mid
    assert resolve_target_tokens("안녕하세요 반갑습니다 여러분", target_duration_sec=2.4) == 30


def test_best_subwindow_and_loudness_gain() -> None:
    # 15초 중 7~13초에만 뚜렷한 발화 → 6초 최적 구간이 해당 영역을 포착해야 함
    wav = _make_wav_bytes(duration_sec=15.0, sample_rate=16000, active_ranges=[(7.0, 13.0, 0.3)])
    ws, we = find_best_subwindow(wav, 0.0, 15.0, 6.0)
    assert 6.0 <= ws <= 7.5 and 12.0 <= we <= 13.5, (ws, we)

    # 아주 작은 소리 → 양수 게인(<= 9dB, 피크 안전 제한)
    quiet = _make_wav_bytes(duration_sec=1.5, amp=0.03, sample_rate=16000)
    gain = compute_speech_gain_db(quiet, target_rms_db=-18.0)
    assert 5.0 < gain <= 9.0, gain

    # 이미 큰 소리 → 음수 게인
    loud = _make_wav_bytes(duration_sec=1.5, amp=0.8, sample_rate=16000)
    gain_loud = compute_speech_gain_db(loud, target_rms_db=-18.0)
    assert gain_loud < -3.0, gain_loud

    # atempo 필터 체인
    assert build_atempo_filter(1.08) == "atempo=1.0800"
    assert build_atempo_filter(2.5) == "atempo=2.0000,atempo=1.2500"
    assert build_atempo_filter(0.4) == "atempo=0.5000,atempo=0.8000"


def test_convert_ref_wav_subwindow_cap() -> None:
    long_wav = _make_wav_bytes(duration_sec=14.0, sample_rate=16000, active_ranges=[(3.0, 11.0, 0.25)])
    norm, dur, rms = convert_audio_to_ref_wav(long_wav, filename="long.wav", max_duration_sec=MAX_REF_AUDIO_DURATION_SEC)
    assert dur <= MAX_REF_AUDIO_DURATION_SEC + 0.05 and rms >= 0.05, (dur, rms)
    _, _, _, measured = analyze_wav_speech_metrics(norm)
    assert abs(measured - dur) < 0.05


# ---------------------------------------------------------------- pipeline/mix.py 시험

def test_effective_timeline_monotonic() -> None:
    segs = [
        TimelineSegment(1, 0.5, 3.0, Path("a.wav")),
        TimelineSegment(2, 2.5, 4.0, Path("b.wav")),  # 1번과 0.5초 겹침 → 3.0s 로 밀림
        TimelineSegment(3, 5.0, 6.0, Path("c.wav")),
    ]
    tl = compute_effective_timeline(segs)
    assert tl[1] == (500, 3000, 0), tl
    assert tl[2] == (3000, 4500, 500), tl
    assert tl[3] == (5000, 6000, 0), tl


def test_asymmetric_headroom_alignment_plan() -> None:
    opts = RemixOptions(max_speed_clamp=1.10, stretch_short_audio=False, min_inter_segment_pause_sec=0.20,
                        max_headroom_borrow_sec=1.20)
    # 1) 슬롯보다 짧으면 1.0x 원속도 유지
    sp, dur = compute_segment_alignment_plan(1.5, slot_duration_sec=2.5, next_start_sec=3.0, seg_end_sec=2.5, options=opts)
    assert sp == 1.0 and dur == 2.5, (sp, dur)
    # 2) 슬롯(2.0s)보다 길지만(2.6s) 뒤 공백(1.0s → 헤드룸 0.8s) 안에 들어가면 1.0x 무왜곡 유지
    sp, dur = compute_segment_alignment_plan(2.6, slot_duration_sec=2.0, next_start_sec=3.0, seg_end_sec=2.0, options=opts)
    assert sp == 1.0 and 2.6 <= dur <= 2.8, (sp, dur)
    # 3) 공백 없이 초과(3.0s / 2.0s) → max_speed_clamp(1.10x)로 제한
    sp, dur = compute_segment_alignment_plan(3.0, slot_duration_sec=2.0, next_start_sec=2.0, seg_end_sec=2.0, options=opts)
    assert sp == 1.1 and dur == 2.0, (sp, dur)


class _SkipTest(Exception):
    pass


def test_stage5_remix_e2e_with_ffmpeg() -> None:
    if not (HAS_FFMPEG and HAS_FFPROBE):
        raise _SkipTest("ffmpeg/ffprobe 없음")
    tmp = Path(tempfile.mkdtemp(prefix="dubapp_mix_e2e_"))
    try:
        work = tmp / "work"
        (work / "s4_tts").mkdir(parents=True)
        (work / "s0_media").mkdir(parents=True)
        (work / "s1_preprocess" / "roformer").mkdir(parents=True)

        silent_video = work / "s0_media" / "video_only.mp4"
        _make_silent_h264_mp4(silent_video, duration_sec=6.0)

        bgm_wav = work / "s1_preprocess" / "roformer" / "no_vocals.wav"
        bgm_wav.write_bytes(_make_wav_bytes(duration_sec=6.0, amp=0.15, sample_rate=44100, freq=180.0))

        # 세그먼트 1: 조용한 1.4s 음성(슬롯 2.0s → 1.0x 원속도 + 라우드니스 상향)
        seg1_wav = work / "s4_tts" / "seg_0001_raw.wav"
        seg1_wav.write_bytes(_make_wav_bytes(duration_sec=1.4, amp=0.04, sample_rate=24000, freq=260.0))

        # 세그먼트 2: 슬롯(1.5s)보다 약간 긴 1.9s 음성(뒤 공백 여유 있음 → 헤드룸 차용 1.0x)
        seg2_wav = work / "s4_tts" / "seg_0002_raw.wav"
        seg2_wav.write_bytes(_make_wav_bytes(duration_sec=1.9, amp=0.25, sample_rate=48000, freq=330.0))

        manifest = [
            {"segment_id": 1, "start_sec": 0.4, "end_sec": 2.4, "orig_duration_sec": 2.0,
             "raw_tts_path": str(seg1_wav), "raw_tts_duration_sec": 1.4},
            {"segment_id": 2, "start_sec": 2.8, "end_sec": 4.3, "orig_duration_sec": 1.5,
             "raw_tts_path": str(seg2_wav), "raw_tts_duration_sec": 1.9},
        ]

        mix_wav, dubbed_mp4, manifest_json = stage5_postprocess_and_mux(
            manifest, bgm_wav, silent_video, work, options=RemixOptions(duck_bgm=True)
        )
        assert mix_wav.is_file() and dubbed_mp4.is_file() and manifest_json.is_file()
        dub_vocals = work / "s5_post_mix" / "dub_vocals.wav"
        assert dub_vocals.is_file() and dub_vocals.stat().st_size > 44

        # 48kHz 스테레오 마스터 오디오 및 보컬 스템 검증
        with wave.open(str(mix_wav), "rb") as wf:
            assert wf.getframerate() == 48000 and wf.getnchannels() == 2
        with wave.open(str(dub_vocals), "rb") as wf:
            assert wf.getframerate() == 48000 and wf.getnchannels() == 2

        # 세그먼트 메타 검증
        assert manifest[0]["applied_speed"] == 1.0 and manifest[0]["applied_gain_db"] > 3.0, manifest[0]
        assert manifest[1]["applied_speed"] == 1.0, manifest[1]

        # MP4 stream copy 및 오디오 포함 검증
        info = probe_media_info(dubbed_mp4)
        assert info["has_video"] and info["has_audio"] and info["video_codec"] == "h264", info
        mdata = json.loads(manifest_json.read_text(encoding="utf-8"))
        assert mdata["video_stream_copied"] is True and mdata["sample_rate"] == 48000, mdata

        # worker.build_dub_vocals 가 Stage 5 의 dub_vocals.wav 를 직접 재사용하는지 검증
        import worker
        st = {"dub_vocals_wav": str(dub_vocals), "bgm_wav": str(bgm_wav)}
        ls_vocals = worker.build_dub_vocals(work, st)
        assert ls_vocals.is_file() and ls_vocals.stat().st_size == dub_vocals.stat().st_size
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- pipeline/tts.py 단위 시험 (모의 torch/soundfile 지원)

class _FakeTensor:
    """torch 미설치 환경에서도 pipeline/tts.py 캐시·생성·복원 경로를 검증하는 경량 텐서 어댑터."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)

    @property
    def shape(self):
        return self._arr.shape

    def __len__(self):
        return len(self._arr)

    def __getitem__(self, item):
        return _FakeTensor(self._arr[item])

    def to(self, *a, **k):
        return self

    def detach(self):
        return self

    def cpu(self):
        return self

    def float(self):
        return _FakeTensor(self._arr.astype(np.float32))

    def numpy(self):
        return self._arr

    def numel(self):
        return int(self._arr.size)

    def eq(self, val):
        return _FakeTensor(self._arr == val)

    def __invert__(self):
        return _FakeTensor(~self._arr)

    def all(self, dim=1):
        return _FakeTensor(self._arr.all(axis=dim))

    def sum(self):
        return _FakeTensor(np.array(self._arr.sum()))

    def item(self):
        return self._arr.item()


class _FakeOOM(Exception):
    pass


def _install_fake_tts_deps():
    """torch·soundfile 이 없는 호스트 Python에서도 pipeline/tts.py 로직을 직접 검증할 수 있게 경량 어댑터를 제공한다."""
    saved: dict[str, Any] = {}

    if "soundfile" not in sys.modules:
        try:
            import soundfile  # noqa: F401
        except ImportError:
            sf_mod = types.ModuleType("soundfile")

            def _sf_read(file_obj, dtype="float32"):
                src = file_obj if hasattr(file_obj, "read") else str(file_obj)
                with wave.open(src, "rb") as wf:
                    sr = wf.getframerate()
                    ch = wf.getnchannels()
                    raw = wf.readframes(wf.getnframes())
                arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                if ch > 1:
                    arr = arr.reshape(-1, ch)
                return arr, sr

            def _sf_write(path, data, sr, subtype="PCM_16"):
                arr = np.asarray(data, dtype=np.float32)
                if arr.ndim == 1:
                    ch = 1
                else:
                    ch = arr.shape[1]
                pcm = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
                with wave.open(str(path), "wb") as wf:
                    wf.setnchannels(ch)
                    wf.setsampwidth(2)
                    wf.setframerate(int(sr))
                    wf.writeframes(pcm.tobytes())

            sf_mod.read = _sf_read  # type: ignore[attr-defined]
            sf_mod.write = _sf_write  # type: ignore[attr-defined]
            saved["soundfile"] = None
            sys.modules["soundfile"] = sf_mod

    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except ImportError:
            import pickle

            torch_mod = types.ModuleType("torch")

            class _NoGrad:
                def __enter__(self):
                    return None
                def __exit__(self, *a):
                    return False

            torch_mod.Tensor = _FakeTensor  # type: ignore[attr-defined]
            torch_mod.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
            torch_mod.float32 = "float32"  # type: ignore[attr-defined]
            torch_mod.long = np.int64  # type: ignore[attr-defined]
            torch_mod.no_grad = lambda: _NoGrad()  # type: ignore[attr-defined]
            torch_mod.from_numpy = lambda arr: _FakeTensor(arr)  # type: ignore[attr-defined]
            torch_mod.ones = lambda *shape, dtype=None: _FakeTensor(np.ones(shape, dtype=dtype or np.int64))  # type: ignore[attr-defined]
            torch_mod.zeros = lambda *shape, dtype=None: _FakeTensor(np.zeros(shape, dtype=dtype or np.float32))  # type: ignore[attr-defined]
            torch_mod.cat = lambda seq, dim=-1: _FakeTensor(np.concatenate([t.numpy() for t in seq], axis=dim))  # type: ignore[attr-defined]
            torch_mod.manual_seed = lambda s: None  # type: ignore[attr-defined]
            torch_mod.save = lambda obj, path: Path(path).write_bytes(pickle.dumps(obj))  # type: ignore[attr-defined]
            torch_mod.load = lambda path, map_location=None, weights_only=True: pickle.loads(Path(path).read_bytes())  # type: ignore[attr-defined]
            torch_mod.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
                is_available=lambda: False,
                empty_cache=lambda: None,
                manual_seed_all=lambda s: None,
                OutOfMemoryError=_FakeOOM,
            )
            saved["torch"] = None
            sys.modules["torch"] = torch_mod

    return saved


def test_tts_speaker_first_dedup_cache_and_decode_paths() -> None:
    saved = _install_fake_tts_deps()
    import torch
    from pipeline import tts

    tmp = Path(tempfile.mkdtemp(prefix="dubapp_tts_unit_"))
    try:
        work = tmp / "work"
        work.mkdir(parents=True)
        # 8초 보컬 WAV (화자 SPEAKER_00 의 2문장) + 3초 전역 참고 WAV
        (work / "vocals.wav").write_bytes(_make_wav_bytes(duration_sec=8.0, amp=0.2, sample_rate=16000))
        (work / "ref.wav").write_bytes(_make_wav_bytes(duration_sec=3.0, amp=0.15, sample_rate=16000))

        segs = [
            {"segment_id": 1, "speaker_id": "SPEAKER_00", "start_sec": 0.5, "end_sec": 2.5,
             "orig_duration_sec": 2.0, "allowed_duration_sec": 2.2,
             "translated_ko": "안녕하세요 여러분 반갑습니다", "actual_ko_syllables": 13},
            {"segment_id": 2, "speaker_id": "SPEAKER_00", "start_sec": 3.0, "end_sec": 5.5,
             "orig_duration_sec": 2.5, "allowed_duration_sec": 2.7,
             "translated_ko": "오늘은 재미있는 이야기를 해볼게요", "actual_ko_syllables": 15},
        ]

        def write_script() -> None:
            (work / "manifest_translate.json").write_text(
                json.dumps({"segments": segs}, ensure_ascii=False), encoding="utf-8"
            )

        stats = {"enc": 0, "gen": 0, "decode_public": 0, "temps": [], "tokens": []}

        class Tok:
            def to(self, _dev):
                return self
            def eval(self):
                return self

        class Cfg:
            audio_pad_token_id = 0
            sampling_rate = 24000

        class Proc:
            audio_tokenizer = Tok()
            model_config = Cfg()

            def encode_audios_from_wav(self, wavs, _sr):
                stats["enc"] += 1
                return [torch.from_numpy(np.array([len(wavs[0])], dtype=np.int64))]

            def build_user_message(self, text, reference, language, tokens=None):
                stats["tokens"].append(tokens)
                return {"text": text, "tokens": tokens}

            def __call__(self, msgs, mode):
                return {"input_ids": torch.zeros(1, 3), "attention_mask": torch.ones(1, 3)}

            def _parse_text_codes(self, start, ids):
                return "ok"

            def decode(self, outputs):
                stats["decode_public"] += 1
                # (2, 2400) 스테레오 → 24000Hz 기준 0.1초
                return [types.SimpleNamespace(audio_codes_list=[torch.zeros(2, 2400)])]

        class LM:
            def generate(self, **kw):
                stats["gen"] += 1
                stats["temps"].append(kw["audio_temperature"])
                return [(3, torch.ones(5, 3, dtype=torch.long))]

        def run_cli(*extra: str) -> None:
            argv = sys.argv
            tts_env_keys = (
                "DUBAPP_TTS_REF_STRATEGY", "MOSS_TTS_REF_STRATEGY",
                "DUBAPP_TTS_TEMPERATURE", "MOSS_TTS_TEMPERATURE",
                "DUBAPP_TTS_TOP_P", "MOSS_TTS_TOP_P",
                "DUBAPP_TTS_TOP_K", "MOSS_TTS_TOP_K",
                "DUBAPP_TTS_REPETITION_PENALTY", "MOSS_TTS_REPETITION_PENALTY",
                "DUBAPP_MOSS_REVISION", "DUBAPP_MOSS_CODEC_REVISION",
            )
            saved_env = {k: os.environ.pop(k, None) for k in tts_env_keys}
            sys.argv = [
                "tts.py", "--work", str(work),
                "--vocals", str(work / "vocals.wav"),
                "--ref", str(work / "ref.wav"),
                *extra,
            ]
            try:
                assert tts.main() == 0
            finally:
                sys.argv = argv
                for k, v in saved_env.items():
                    if v is not None:
                        os.environ[k] = v

        real = (tts.DEV, tts.load_processor, tts.load_lm)
        tts.DEV, tts.load_processor, tts.load_lm = "cpu", lambda m, c: Proc(), lambda m: LM()
        try:
            write_script()
            run_cli()
            rows = json.loads((work / "s4_tts" / "result.json").read_text(encoding="utf-8"))["lines"]
            # speaker_first + SHA-256 중복 방지 → 동일 화자 2문장에 대해 참고 음성 인코딩은 단 1회!
            assert stats["enc"] == 1, stats
            assert stats["gen"] == 2 and stats["decode_public"] == 2, stats
            assert all(t == 1.4 for t in stats["temps"]), stats["temps"]
            assert all(r["ref_mode"] == "SPEAKER_REF" for r in rows), rows
            assert rows[0]["seed"] == rows[1]["seed"], rows  # 동일 화자 결정적 시드 일치
            assert rows[0]["duration_sec"] == 0.1 and rows[0]["guided_tokens"] == 28, rows[0]

            # 변경 없이 재실행 → 완전 캐시 히트
            run_cli()
            assert stats["gen"] == 2 and stats["enc"] == 1, stats

            # 2번 문장만 변경 → 2번 문장만 재생성
            segs[1]["translated_ko"] = "바뀐 한국어 대사입니다"
            write_script()
            run_cli()
            assert stats["gen"] == 3, stats
            rows2 = json.loads((work / "s4_tts" / "result.json").read_text(encoding="utf-8"))["lines"]
            assert rows2[1]["text"] == "바뀐 한국어 대사입니다"

            # 원본 vocals 변경 → 캐시 전체 무효화 및 재인코딩·재생성(크기·mtime 모두 변경해 파일시스템 해상도 독립)
            (work / "vocals.wav").write_bytes(_make_wav_bytes(duration_sec=8.2, amp=0.35, sample_rate=16000))
            run_cli()
            assert stats["enc"] == 2 and stats["gen"] == 5, stats

            # segment_first 전략 검증 (3.0초 이상 세그먼트는 FULL_SEG_REF, 짧은 세그먼트는 SPEAKER_REF 폴백)
            segs[1]["start_sec"], segs[1]["end_sec"] = 3.0, 6.5
            write_script()
            run_cli("--ref-strategy", "segment_first")
            rows3 = json.loads((work / "s4_tts" / "result.json").read_text(encoding="utf-8"))["lines"]
            assert rows3[0]["ref_mode"] == "SPEAKER_REF" and rows3[1]["ref_mode"] == "FULL_SEG_REF", rows3

            # D2-H1: DUBAPP_MOSS_REVISION 변경 시 moss_source_key 무효화 확인
            from pipeline.utils import moss_source_key

            k_base = moss_source_key(work / "vocals.wav", work / "ref.wav", "m", "c")
            os.environ["DUBAPP_MOSS_REVISION"] = "rev1"
            try:
                k_rev = moss_source_key(work / "vocals.wav", work / "ref.wav", "m", "c")
                assert k_rev != k_base, (k_base, k_rev)
            finally:
                os.environ.pop("DUBAPP_MOSS_REVISION", None)
        finally:
            tts.DEV, tts.load_processor, tts.load_lm = real
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if saved:
            sys.modules.pop("pipeline.tts", None)
        for mod_name in saved:
            sys.modules.pop(mod_name, None)


def test_tts_legacy_parse_audio_codes_compat() -> None:
    """tests/test_offline.py 의 모의 Proc(decode 없음, _parse_audio_codes 사용, tokens=None)과 완전 호환되는지 검증."""
    saved = _install_fake_tts_deps()
    import torch
    from pipeline import tts

    tmp = Path(tempfile.mkdtemp(prefix="dubapp_tts_compat_"))
    try:
        work = tmp / "work"
        work.mkdir(parents=True)
        (work / "vocals.wav").write_bytes(_make_wav_bytes(duration_sec=6.0, amp=0.1, sample_rate=16000))
        (work / "ref.wav").write_bytes(_make_wav_bytes(duration_sec=3.0, amp=0.1, sample_rate=16000))
        segs = [
            {"segment_id": i, "start_sec": 2.0 * (i - 1), "end_sec": 2.0 * i, "allowed_duration_sec": 1.8,
             "orig_duration_sec": 2.0, "translated_ko": f"대사 {i}", "actual_ko_syllables": 3}
            for i in (1, 2)
        ]

        def write_script() -> None:
            (work / "manifest_translate.json").write_text(json.dumps({"segments": segs}, ensure_ascii=False), encoding="utf-8")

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
                return [torch.from_numpy(np.array([len(wavs[0])], dtype=np.int64))]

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

        def run_cli(*extra: str) -> None:
            argv = sys.argv
            sys.argv = ["tts.py", "--work", str(work), "--vocals", str(work / "vocals.wav"), "--ref", str(work / "ref.wav"), *extra]
            try:
                assert tts.main() == 0
            finally:
                sys.argv = argv

        real = (tts.DEV, tts.load_processor, tts.load_lm)
        tts.DEV, tts.load_processor, tts.load_lm = "cpu", lambda m, c: Proc(), lambda m: LM()
        try:
            write_script()
            run_cli()
            rows = json.loads((work / "s4_tts" / "result.json").read_text(encoding="utf-8"))["lines"]
            assert calls["gen"] == 2 and [r["text"] for r in rows] == ["대사 1", "대사 2"], (calls, rows)
            assert all(r["gen"].startswith(f"gen_{r['segment_id']:04d}_") and r["duration_sec"] == 0.1 for r in rows), rows
            run_cli()
            assert calls["gen"] == 2
            segs[1]["translated_ko"] = "바뀐 대사"
            write_script()
            run_cli()
            assert calls["gen"] == 3
            assert json.loads((work / "s4_tts" / "result.json").read_text(encoding="utf-8"))["lines"][1]["text"] == "바뀐 대사"
            g = Path(json.loads((work / "s4_tts" / "result.json").read_text(encoding="utf-8"))["lines"][0]["gen"])
            (work / "s4_moss" / g.name).write_bytes(b"broken")
            (work / "s4_tts" / "seg_0001_raw.wav").unlink()
            run_cli()
            assert calls["gen"] == 4
            enc = calls["enc"]
            (work / "vocals.wav").write_bytes(_make_wav_bytes(duration_sec=6.2, amp=0.25, sample_rate=16000))
            run_cli()
            assert calls["gen"] == 6 and calls["enc"] > enc
            del segs[1]
            write_script()
            run_cli()
            assert [r["segment_id"] for r in json.loads((work / "s4_tts" / "result.json").read_text(encoding="utf-8"))["lines"]] == [1]
        finally:
            tts.DEV, tts.load_processor, tts.load_lm = real
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if saved:
            sys.modules.pop("pipeline.tts", None)
        for mod_name in saved:
            sys.modules.pop(mod_name, None)


def test_tts_empty_gen_retry_and_multichunk_decode() -> None:
    """C1·C2 회귀 테스트: 프롬프트 참고 토큰만 있고 생성 구간이 모두 pad 이면 3회 재시도하고,
    processor.decode() 가 여러 청크를 돌려주면 [0]만 쓰지 않고 전부 이어 붙인다."""
    saved = _install_fake_tts_deps()
    import torch
    from pipeline import tts

    tmp = Path(tempfile.mkdtemp(prefix="dubapp_tts_c1c2_"))
    try:
        work = tmp / "work"
        work.mkdir(parents=True)
        (work / "vocals.wav").write_bytes(_make_wav_bytes(duration_sec=4.0, amp=0.2, sample_rate=16000))
        (work / "ref.wav").write_bytes(_make_wav_bytes(duration_sec=2.0, amp=0.2, sample_rate=16000))
        segs = [{"segment_id": 1, "speaker_id": "SPEAKER_00", "start_sec": 0.5, "end_sec": 2.5,
                 "orig_duration_sec": 2.0, "allowed_duration_sec": 2.0, "translated_ko": "재시도 검증 대사"}]
        (work / "manifest_translate.json").write_text(json.dumps({"segments": segs}, ensure_ascii=False), encoding="utf-8")

        attempts = {"n": 0}

        class Tok:
            def to(self, _dev):
                return self
            def eval(self):
                return self

        class Cfg:
            audio_pad_token_id = 0
            sampling_rate = 24000

        class Proc:
            audio_tokenizer = Tok()
            model_config = Cfg()

            def encode_audios_from_wav(self, wavs, _sr):
                return [torch.from_numpy(np.array([len(wavs[0])], dtype=np.int64))]

            def build_user_message(self, text, reference, language, tokens=None):
                return {"text": text, "tokens": tokens}

            def __call__(self, msgs, mode):
                return {"input_ids": torch.zeros(1, 3), "attention_mask": torch.ones(1, 3)}

            def _parse_text_codes(self, start, ids):
                return "ok"

            def decode(self, outputs):
                # 0.1초 청크 두 개 반환 → 합쳐서 0.2초가 되어야 함 (C2)
                return [types.SimpleNamespace(audio_codes_list=[torch.zeros(2, 2400), torch.zeros(2, 2400)])]

        class LM:
            def generate(self, **kw):
                attempts["n"] += 1
                # start_length=3: 앞 3행(프롬프트 참고 음성)은 non-pad(1), 뒤 2행(신규 생성)은 1~2회차 전부 pad(0)
                arr = np.zeros((5, 3), dtype=np.int64)
                arr[:3, :] = 1
                if attempts["n"] >= 3:
                    arr[3:, :] = 7
                return [(3, torch.from_numpy(arr))]

        argv = sys.argv
        real = (tts.DEV, tts.load_processor, tts.load_lm)
        tts.DEV, tts.load_processor, tts.load_lm = "cpu", lambda m, c: Proc(), lambda m: LM()
        sys.argv = ["tts.py", "--work", str(work), "--vocals", str(work / "vocals.wav"), "--ref", str(work / "ref.wav")]
        try:
            assert tts.main() == 0
            assert attempts["n"] == 3, f"프롬프트 토큰 때문에 빈 생성 재시도가 무력화됨: attempts={attempts['n']}"
            rows = json.loads((work / "s4_tts" / "result.json").read_text(encoding="utf-8"))["lines"]
            assert rows[0]["failed"] is False and rows[0]["duration_sec"] == 0.2, rows[0]

            # P2-H2 회귀: 3회 모두 빈 결과로 failed=True 가 캐시돼도, 다음 실행 시 캐시 미스로 새 시드 라운드 재시도 + 재디코드
            segs[0]["translated_ko"] = "재시도 회복 대사"
            (work / "manifest_translate.json").write_text(json.dumps({"segments": segs}, ensure_ascii=False), encoding="utf-8")
            round_state = {"calls": 0}

            class FailThenRecoverLM:
                def generate(self, **kw):
                    round_state["calls"] += 1
                    arr = np.zeros((5, 3), dtype=np.int64)
                    arr[:3, :] = 1
                    if round_state["calls"] >= 4:
                        arr[3:, :] = 7
                    return [(3, torch.from_numpy(arr))]

            tts.load_lm = lambda m: FailThenRecoverLM()
            assert tts.main() == 0
            r_fail = json.loads((work / "s4_tts" / "result.json").read_text(encoding="utf-8"))["lines"]
            assert round_state["calls"] == 3 and r_fail[0]["failed"] is True, (round_state, r_fail)

            # 두 번째 실행: 실패 캐시에 묶이지 않고 새 라운드로 생성해 성공·재디코드해야 함
            assert tts.main() == 0
            r_ok = json.loads((work / "s4_tts" / "result.json").read_text(encoding="utf-8"))["lines"]
            assert round_state["calls"] == 4 and r_ok[0]["failed"] is False and r_ok[0]["duration_sec"] == 0.2, (round_state, r_ok)
        finally:
            sys.argv = argv
            tts.DEV, tts.load_processor, tts.load_lm = real
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if saved:
            sys.modules.pop("pipeline.tts", None)
        for mod_name in saved:
            sys.modules.pop(mod_name, None)


def test_worker_stage_tts_subprocess_cli_args() -> None:
    """server/worker.py::stage_tts 가 신규 MOSS 인자들과 함께 tests/fake_moss.py 를 정상 호출하는지 검증."""
    import config
    import worker

    tmp = Path(tempfile.mkdtemp(prefix="dubapp_worker_tts_"))
    try:
        work = tmp / "work"
        work.mkdir(parents=True)
        (work / "vocals.wav").write_bytes(_make_wav_bytes(duration_sec=3.0, sample_rate=16000))
        (work / "ref.wav").write_bytes(_make_wav_bytes(duration_sec=2.0, sample_rate=16000))
        segs = [
            {"segment_id": 1, "start_sec": 0.0, "end_sec": 2.0, "allowed_duration_sec": 2.0, "translated_ko": "안녕"},
            {"segment_id": 2, "start_sec": 2.0, "end_sec": 3.5, "allowed_duration_sec": 1.5, "translated_ko": "반가워"},
        ]
        (work / "manifest_translate.json").write_text(json.dumps({"segments": segs}, ensure_ascii=False), encoding="utf-8")
        st = {"vocals_wav": str(work / "vocals.wav"), "ref_wav": str(work / "ref.wav")}

        class P:
            def update(self, *a, **k):
                pass

        fake_moss = REPO / "tests" / "fake_moss.py"
        real = (config.MOSS_PY, config.TTS_SCRIPT, config.moss_missing)
        try:
            config.MOSS_PY, config.TTS_SCRIPT, config.moss_missing = Path(sys.executable), fake_moss, lambda: []
            worker.stage_tts(work, st, "cuda", P())
            out_segs = json.loads((work / "manifest_tts.json").read_text(encoding="utf-8"))["segments"]
            assert len(out_segs) == 2 and all(Path(s["raw_tts_path"]).is_file() for s in out_segs), out_segs
        finally:
            config.MOSS_PY, config.TTS_SCRIPT, config.moss_missing = real
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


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
