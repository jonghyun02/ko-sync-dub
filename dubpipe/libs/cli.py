"""CLI 인자 파서 정의."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import (
    DEFAULT_CLAUDE_MODEL_ID,
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_MODELS_DIR,
    DEFAULT_REQUIREMENTS_FILE,
    DEFAULT_TORCH_CUDA_INDEX_URL,
    DEFAULT_VENV_DIR,
    DEFAULT_WHISPER_MODEL,
    DEFAULT_WORK_DIR,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Windows 로컬 실행용 영->한 AI 더빙 파이프라인 (Demucs + Faster-Whisper + Claude + VoxCPM2)"
    )
    parser.add_argument(
        "input_video",
        nargs="?",
        default=None,
        help="입력 영어 영상 파일 경로 (생략 시 Windows 파일 선택 대화상자 실행)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_WORK_DIR,
        help=f"중간 산출물 및 결과물 저장 폴더 (기본값: {DEFAULT_WORK_DIR})",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help=f"로컬 모델 체크포인트 탐색 폴더 (기본값: {DEFAULT_MODELS_DIR})",
    )
    parser.add_argument(
        "--anthropic-api-key",
        default=None,
        help="Anthropic API 키 (미지정 시 환경변수 ANTHROPIC_API_KEY 또는 .env 사용)",
    )
    parser.add_argument(
        "--claude-model",
        default=DEFAULT_CLAUDE_MODEL_ID,
        help=f"번역에 사용할 Claude 모델 ID (기본값: {DEFAULT_CLAUDE_MODEL_ID})",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=DEFAULT_MAX_CONCURRENCY,
        help=f"Claude API 동시 비동기 요청 수 제한 (기본값: {DEFAULT_MAX_CONCURRENCY})",
    )
    parser.add_argument(
        "--glossary",
        default=None,
        help="영-한 전문용어집 JSON 파일 경로 (선택)",
    )
    parser.add_argument(
        "--whisper-model",
        default=DEFAULT_WHISPER_MODEL,
        help=f"Faster-Whisper 모델 이름 또는 경로 (기본값: {DEFAULT_WHISPER_MODEL})",
    )
    parser.add_argument(
        "--whisper-compute-type",
        default=None,
        help="Faster-Whisper compute_type 재정의 (기본값: CUDA=int8_float16, CPU=int8)",
    )
    parser.add_argument(
        "--voxcpm-model",
        default=None,
        help="VoxCPM 모델 ID 또는 로컬 경로 (미지정 시 models 폴더 탐색 후 'openbmb/VoxCPM2')",
    )
    parser.add_argument(
        "--voxcpm-lora",
        default=None,
        help="VoxCPM LoRA 가중치 경로 (선택)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="연산 장치 선택 (기본값: auto)",
    )
    parser.add_argument(
        "--rubberband-path",
        default=None,
        help="rubberband.exe 실행 파일 경로 (PATH 외 위치에 설치된 경우 지정)",
    )
    parser.add_argument(
        "--venv-dir",
        type=Path,
        default=DEFAULT_VENV_DIR,
        help=f"자동 생성/사용할 가상환경 폴더 경로 (기본값: {DEFAULT_VENV_DIR})",
    )
    parser.add_argument(
        "--requirements",
        type=Path,
        default=DEFAULT_REQUIREMENTS_FILE,
        help=f"설치할 패키지 목록 파일 경로 (기본값: {DEFAULT_REQUIREMENTS_FILE})",
    )
    parser.add_argument(
        "--no-venv",
        action="store_true",
        help="자동 가상환경 생성 및 재실행을 건너뛰고 현재 Python 환경에서 실행",
    )
    parser.add_argument(
        "--setup-only",
        action="store_true",
        help="가상환경 생성 및 필수 패키지 설치만 수행하고 종료",
    )
    parser.add_argument(
        "--reinstall-deps",
        action="store_true",
        help="가상환경 내 필수 패키지를 강제로 재설치",
    )
    parser.add_argument(
        "--torch-index-url",
        default=DEFAULT_TORCH_CUDA_INDEX_URL,
        help=f"NVIDIA GPU용 PyTorch 휠 인덱스 URL (기본값: {DEFAULT_TORCH_CUDA_INDEX_URL})",
    )
    parser.add_argument(
        "--zip-output",
        action="store_true",
        help="완료 후 작업 폴더 전체를 .zip 아카이브로 추가 압축",
    )
    return parser
