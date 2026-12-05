"""
Windows 실행용 영->한 AI 더빙 파이프라인 실행 스크립트 (엔트리포인트)

내부 상수·유틸리티·부트스트랩·각 Stage 함수는 `libs/` 패키지에 분리되어 있으며,
이 파일은 외부 모듈을 불러와 전체 더빙 파이프라인을 순서대로 실행합니다.

[모듈 구성]
- libs/config.py           : 기본 경로 및 파이프라인 설정 상수
- libs/cli.py              : CLI 인자 파서
- libs/venv_bootstrap.py   : .venv 자동 생성 및 패키지 설치/재실행
- libs/utils.py            : Windows 환경 설정, FFmpeg, VRAM, 파일/키 유틸리티
- libs/stage0_media.py     : Stage 0 (원본 오디오 / 무음 비디오 분리)
- libs/stage1_vocals.py    : Stage 1 (Demucs 보컬 / 배경음 분리)
- libs/stage2_asr.py       : Stage 2 (Faster-Whisper 전사 및 최적 참조 음성 추출)
- libs/stage3_translate.py : Stage 3 (Claude 비동기 번역 & 모음 DTW 리랭킹)
- libs/stage4_tts.py       : Stage 4 (VoxCPM2 세그먼트별 동적 참조 TTS)
- libs/stage5_postprocess.py: Stage 5 (타임 스트레칭, LUFS 정규화, 더킹 믹싱 & MP4 Muxing)

[사전 준비 (Windows)]
1. FFmpeg 설치 (PATH 등록 필요):
   winget install Gyan.FFmpeg
   (Gyan.FFmpeg full 빌드에는 librubberband 필터가 기본 포함되어 있습니다.)

[실행 예시]
  python Pipeline.py "C:\\path\\to\\lecture.mp4"     # 최초 실행 시 .venv 생성 및 패키지 자동 설치 후 실행
  python Pipeline.py                                 # Windows 파일 선택 대화상자 실행
  python Pipeline.py --setup-only                    # 가상환경 생성 및 패키지 설치만 미리 수행
  python Pipeline.py "lecture.mp4" --zip-output      # 완료 후 작업 폴더 ZIP 아카이브도 생성
  python Pipeline.py "lecture.mp4" --no-venv         # 현재 활성화된 Python 환경에서 그대로 실행
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Windows에서 HuggingFace 심볼릭 링크 경고 억제
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from libs.cli import build_arg_parser
from libs.config import BASE_DIR
from libs.stage0_media import stage0_extract_media
from libs.stage1_vocals import stage1_separate_vocals
from libs.stage2_asr import stage2_transcribe_and_select_ref
from libs.stage3_translate import stage3_translate_and_rerank
from libs.stage4_tts import stage4_synthesize_tts
from libs.stage5_postprocess import stage5_postprocess_and_mux
from libs.utils import (
    archive_workspace,
    check_runtime_dependencies,
    configure_windows_console,
    load_dotenv_files,
    load_glossary,
    prepare_directories,
    resolve_anthropic_api_key,
    resolve_device,
    select_input_video,
)
from libs.venv_bootstrap import bootstrap_venv_and_reexec

if __name__ == "__main__":
    configure_windows_console()
    load_dotenv_files([BASE_DIR / ".env", Path.cwd() / ".env"])

    raw_argv = list(sys.argv[1:])
    parser = build_arg_parser()
    args = parser.parse_args(raw_argv)

    req_path = args.requirements.expanduser().resolve()

    # 0. 가상환경 자동 생성 + requirements.txt 설치 + 가상환경 내부로 자동 전환 실행
    if not args.no_venv:
        venv_dir = args.venv_dir.expanduser().resolve()
        bootstrap_rc = bootstrap_venv_and_reexec(
            venv_dir=venv_dir,
            req_path=req_path,
            device_pref=args.device,
            torch_index_url=args.torch_index_url,
            reinstall_deps=args.reinstall_deps,
            setup_only=args.setup_only,
            forward_argv=raw_argv,
            entry_script=Path(__file__).resolve(),
        )
        if bootstrap_rc is not None:
            raise SystemExit(bootstrap_rc)
    elif args.setup_only:
        print("[Setup] --no-venv와 --setup-only가 함께 지정되어 가상환경 설치를 건너뛰고 종료합니다.")
        raise SystemExit(0)

    # 1. 필수 환경 및 API 키 사전 검증 (오랜 GPU 연산 전에 즉시 확인)
    check_runtime_dependencies(req_path)
    anthropic_api_key = resolve_anthropic_api_key(args.anthropic_api_key)

    input_video_path = select_input_video(args.input_video)
    glossary = load_glossary(args.glossary)

    models_dir = args.models_dir.expanduser().resolve()
    work_dir = args.work_dir.expanduser().resolve()
    prepare_directories(models_dir, work_dir)

    device_str = resolve_device(args.device)
    print(f"[Init] 실행 장치: {device_str} | 작업 폴더: {work_dir} | 모델 폴더: {models_dir}")

    # Stage 0: 음성과 무음 영상 분리
    raw_44k_wav, silent_video = stage0_extract_media(input_video_path, work_dir)

    # Stage 1: Demucs 보컬/배경음 분리
    vocals_wav, bgm_wav = stage1_separate_vocals(raw_44k_wav, work_dir, device_str)

    # Stage 2: Faster-Whisper 전사 및 최적 참조 음성 추출
    segments_manifest, ref_wav_path = stage2_transcribe_and_select_ref(
        vocals_wav=vocals_wav,
        work_dir=work_dir,
        device_str=device_str,
        whisper_model_name=args.whisper_model,
        compute_type_override=args.whisper_compute_type,
    )

    # Stage 3: Claude API 비동기 번역 및 DTW 리랭킹
    stage3_translate_and_rerank(
        segments_manifest=segments_manifest,
        anthropic_api_key=anthropic_api_key,
        claude_model_id=args.claude_model,
        max_concurrency=args.max_concurrency,
        glossary=glossary,
        k_candidates=3,
    )

    # Stage 4: VoxCPM2 세그먼트별 동적 참조 음성 복제 TTS
    stage4_synthesize_tts(
        segments_manifest=segments_manifest,
        vocals_wav=vocals_wav,
        fallback_ref_path=ref_wav_path,
        models_dir=models_dir,
        work_dir=work_dir,
        device_str=device_str,
        voxcpm_model_override=args.voxcpm_model,
        voxcpm_lora_path=args.voxcpm_lora,
    )

    # Stage 5: 타임 스트레칭, -16 LUFS 정규화, BGM 더킹 믹싱 & 최종 MP4 패키징
    stage5_postprocess_and_mux(
        segments_manifest=segments_manifest,
        bgm_wav=bgm_wav,
        silent_video=silent_video,
        work_dir=work_dir,
        rubberband_path=args.rubberband_path,
    )

    # 선택 단계: 작업 폴더 ZIP 아카이브 생성
    if args.zip_output:
        archive_workspace(work_dir)
