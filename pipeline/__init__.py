"""더빙 파이프라인 단계(구조도 순서). 서버의 작업 그래프(server/job_graph.py)가 단계마다 부른다.

    media.py        ffmpeg 로 소리와 무음 영상 나누기
    separate.py     목소리·배경음 분리 (분리 모델은 비교 결과를 보고 확정)
    transcribe.py   영어 전사와 참고 목소리 고르기 (전사 모델은 비교 결과를 보고 확정)
    translate.py    영→한 번역 후보와 음절 수 맞춤 재순위
    tts.py          MOSS-TTS 4B 목소리 복제 합성
    mix.py          길이 맞추기와 배경음 섞기
    lipsync/        LatentSync 1.5 얼굴 전처리·립싱크 (LatentSync 환경에서 실행)
    front/          앞단 후보 구현 (Mel-Band RoFormer 분리, WhisperX 전사, InsightFace 얼굴)
"""

import os

# Windows 에서 HuggingFace 심볼릭 링크 경고 억제
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
