"""WhisperX: 받아쓰기 → 낱말 단위 정렬 → srt·json 저장.

python pipeline/front/asr_whisperx.py <영상> [결과 폴더]
"""
import gc
import os
import sys

import torch
import whisperx
from whisperx.utils import get_writer

video_file = sys.argv[1]
out_dir = sys.argv[2] if len(sys.argv) > 2 else "."
language_code = "en"            # 원본 영상의 언어
device = "cuda" if torch.cuda.is_available() else "cpu"
compute_type = "float16" if device == "cuda" else "int8"

# 1. 받아쓰기
model = whisperx.load_model("large-v3", device, compute_type=compute_type, language=language_code)
audio = whisperx.load_audio(video_file)
result = model.transcribe(audio, batch_size=16)
del model; gc.collect(); torch.cuda.empty_cache()

# 2. 낱말 단위 정렬
model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)
del model_a; gc.collect(); torch.cuda.empty_cache()

# # 3. 화자 구분
# from whisperx.diarize import DiarizationPipeline
# HF_TOKEN = os.environ["HF_TOKEN"]
# diarize_model = DiarizationPipeline(token=HF_TOKEN, device=device)
# diarize_segments = diarize_model(audio)   # 인원을 알면 diarize_model(audio, min_speakers=2, max_speakers=4)
# result = whisperx.assign_word_speakers(diarize_segments, result)

# 4. 저장 (srt: 자막, json: 다음 단계에 넘길 낱말 시각·화자)
result["language"] = language_code
opts = {"highlight_words": False, "max_line_count": None, "max_line_width": None}
os.makedirs(out_dir, exist_ok=True)
for fmt in ("srt", "json"):
    get_writer(fmt, out_dir)(result, video_file, opts)
print("완료")
