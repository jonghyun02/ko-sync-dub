"""Windows 로컬 실행용 영->한 AI 더빙 파이프라인 모듈 패키지."""

from __future__ import annotations

import os

# Windows에서 HuggingFace 심볼릭 링크 경고 억제
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from .cli import build_arg_parser
from .config import (
    BASE_DIR,
    DEFAULT_CLAUDE_MODEL_ID,
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_MODELS_DIR,
    DEFAULT_REQUIREMENTS_FILE,
    DEFAULT_TORCH_CUDA_INDEX_URL,
    DEFAULT_VENV_DIR,
    DEFAULT_WHISPER_MODEL,
    DEFAULT_WORK_DIR,
)
from .stage0_media import stage0_extract_media
from .stage1_vocals import stage1_separate_vocals
from .stage2_asr import stage2_transcribe_and_select_ref
from .stage3_translate import (
    compute_dtw_ps_score,
    count_ko_syllables,
    extract_en_vowels_2d,
    extract_ko_vowels_2d,
    parse_llm_ko_output,
    stage3_translate_and_rerank,
    translate_all_segments_with_claude,
)
from .stage4_tts import (
    find_local_voxcpm_dir,
    load_voxcpm_direct_to_vram,
    select_segment_reference,
    stage4_synthesize_tts,
)
from .stage5_postprocess import (
    stage5_postprocess_and_mux,
    time_stretch_audio,
)
from .utils import (
    archive_workspace,
    check_runtime_dependencies,
    configure_windows_console,
    estimate_snr_db,
    load_dotenv_files,
    load_glossary,
    log_vram,
    prepare_directories,
    register_windows_cuda_dll_dirs,
    resolve_anthropic_api_key,
    resolve_device,
    run_ffmpeg,
    select_input_video,
)
from .venv_bootstrap import (
    bootstrap_venv_and_reexec,
    ensure_venv_exists,
    get_venv_python,
    has_nvidia_gpu,
    install_venv_packages,
    is_running_in_venv,
    parse_requirements_file,
    probe_venv_packages,
)

__all__ = [
    "BASE_DIR",
    "DEFAULT_CLAUDE_MODEL_ID",
    "DEFAULT_MAX_CONCURRENCY",
    "DEFAULT_MODELS_DIR",
    "DEFAULT_REQUIREMENTS_FILE",
    "DEFAULT_TORCH_CUDA_INDEX_URL",
    "DEFAULT_VENV_DIR",
    "DEFAULT_WHISPER_MODEL",
    "DEFAULT_WORK_DIR",
    "archive_workspace",
    "bootstrap_venv_and_reexec",
    "build_arg_parser",
    "check_runtime_dependencies",
    "compute_dtw_ps_score",
    "configure_windows_console",
    "count_ko_syllables",
    "ensure_venv_exists",
    "estimate_snr_db",
    "extract_en_vowels_2d",
    "extract_ko_vowels_2d",
    "find_local_voxcpm_dir",
    "get_venv_python",
    "has_nvidia_gpu",
    "install_venv_packages",
    "is_running_in_venv",
    "load_dotenv_files",
    "load_glossary",
    "load_voxcpm_direct_to_vram",
    "log_vram",
    "parse_llm_ko_output",
    "parse_requirements_file",
    "prepare_directories",
    "probe_venv_packages",
    "register_windows_cuda_dll_dirs",
    "resolve_anthropic_api_key",
    "resolve_device",
    "run_ffmpeg",
    "select_input_video",
    "select_segment_reference",
    "stage0_extract_media",
    "stage1_separate_vocals",
    "stage2_transcribe_and_select_ref",
    "stage3_translate_and_rerank",
    "stage4_synthesize_tts",
    "stage5_postprocess_and_mux",
    "time_stretch_audio",
    "translate_all_segments_with_claude",
]
