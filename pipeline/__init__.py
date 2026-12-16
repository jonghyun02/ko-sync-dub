"""더빙 파이프라인 단계입니다(구조도 순서). 서버의 작업 실행기(server/worker.py)가 단계마다 부릅니다.


<단계별 파일 정리>
    media.py        ffmpeg 로 소리와 무음 영상 나누기
    separate.py     Mel-Band RoFormer 목소리·배경음 분리 (앞단 환경에서 실행)
    transcribe.py   WhisperX large-v3-turbo 전사 + 낱말 단위 정렬, 참고 목소리 고르기 (앞단 환경에서 실행)
    translate/      번역단(대본 전체를 한 번에) + 검사단(CED → CETC → 수정), Claude Haiku 5.5 추론 끔
    audio_utils.py  참고 음성 최적 구간 탐색, 길이 토큰 가드, 활성 발화 라우드니스 정규화
    tts.py          MOSS-TTS 4B 화자 음색 통일·길이 제어 복제 합성
    mix.py          비대칭 헤드룸 1.0x 정렬, 48kHz 타임라인 배치·사이드체인 BGM 더킹·리먹싱
    lipsync/        VidDub 2스텝 립싱크 패치와 측면 합성 도구 (VidDub 환경에서 실행)
"""

import os

# 로그 깔끔함을 위한 경고 메시지 제거용
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")