"""자막 큐마다 Chatterbox Multilingual 로 음성을 만들고, 큐 시각에 맞춰 구간 길이의 트랙 하나로 붙인다.

tts_env(Python 3.11) 에서 실행한다: python make_tts.py job.json
job.json 은 노트북 8번 셀이 만든다. 결과는 job["out_dir"] 에 <구간>_<언어>_tts.wav 와 tts_fit.json.
"""
import json
import logging
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lipsync_tools import fit_track, peak_normalize, trim_silence, write_wav  # noqa: E402

job = json.load(open(sys.argv[1], encoding="utf-8"))
os.makedirs(job["out_dir"], exist_ok=True)

t0 = time.time()
from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
model = ChatterboxMultilingualTTS.from_pretrained(device=device)
sr = model.sr
if job["voice_ref"]:
    # 강연자 원음으로 목소리를 맞춘다. 없으면 모델에 들어 있는 기본 목소리를 쓴다.
    model.prepare_conditionals(job["voice_ref"], exaggeration=job["exaggeration"])
print(f"TTS 모델 준비 {time.time() - t0:.0f}초 ({device}, {sr}Hz)")


class EosWatch(logging.Handler):
    """Chatterbox 다국어 모델은 같은 음성 토큰이 두 번 연달아 나오면 말을 강제로 끝낸다
    (alignment_stream_analyzer.py 의 token_repetition). 쉼표·쉼 자리에서 문장이 잘릴 수 있어 횟수를 센다."""

    def __init__(self):
        super().__init__()
        self.hits = 0

    def emit(self, record):
        msg = record.getMessage()
        if "forcing EOS" in msg and "token_repetition=True" in msg:
            self.hits += 1


watch = EosWatch()
logging.getLogger("chatterbox.models.t3.inference.alignment_stream_analyzer").addHandler(watch)


def min_sec(text, lang):
    """잘렸는지 가를 최소 길이. 빠른 말 기준(한국어 초당 11음절, 영어 초당 22글자)보다 짧으면 잘린 것으로 본다."""
    if lang == "ko":
        return 0.09 * sum(1 for ch in text if "가" <= ch <= "힣")
    return 0.045 * sum(1 for ch in text if ch.isalpha())


MAX_TRY = job.get("max_try", 4)
rows = []
for key, seg in job["segments"].items():
    total = seg["end"] - seg["start"]
    cues = seg["cues"]
    for lang in job["langs"]:
        clips, starts, ends, extra = [], [], [], []
        for i, cue in enumerate(cues):
            best = None
            watch.hits = 0
            for attempt in range(MAX_TRY):
                seed = job["seed"] + i + 1000 * attempt
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                wav = model.generate(cue[lang], language_id=lang,
                                     exaggeration=job["exaggeration"],
                                     cfg_weight=job["cfg_weight"][lang],
                                     temperature=job["temperature"])
                x = trim_silence(wav.squeeze(0).cpu().numpy().astype(np.float32), sr)
                short = len(x) / sr < min_sec(cue[lang], lang)
                if best is None or len(x) > len(best[0]):
                    best = (x, short)  # 다 짧으면 그중 가장 긴 것을 쓴다
                if not short:
                    break
            x, short = best
            tries, hits = attempt + 1, watch.hits  # 실제 시도 횟수, 시도 전체에서 강제 종료된 횟수
            if short:
                print(f"  잘림 의심 ({MAX_TRY}번 시도 모두 짧음): {key} {lang} '{cue[lang]}' {len(x) / sr:.2f}초")
            clips.append(x)
            extra.append({"시도": tries, "잘림 의심": short, "강제 종료": hits})
            starts.append(cue["start"] - seg["start"])
            nxt = cues[i + 1]["start"] if i + 1 < len(cues) else seg["end"] - 0.05
            ends.append(nxt - seg["start"])
        track, info = fit_track(clips, starts, ends, total, sr, job["tmp_dir"])
        path = os.path.join(job["out_dir"], f"{key}_{lang}_tts.wav")
        write_wav(path, peak_normalize(track), sr)
        for cue, r, e in zip(cues, info, extra):
            rows.append({"구간": key, "언어": lang, "문장": cue[lang], **r, **e})
        print(f"저장: {path} ({len(track) / sr:.2f}초)")

with open(os.path.join(job["out_dir"], "tts_fit.json"), "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)
print(f"끝 {time.time() - t0:.0f}초")
