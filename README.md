# 발화 타이밍과 입모양까지 맞추는 한국어 더빙 시스템

영어 영상을 원본의 발화 길이와 쉼에 맞춘 한국어 대본으로 옮기고, 원래 화자의 목소리로 합성한 뒤 입모양까지 맞춘다. 사용자는 유튜브(일반·쇼츠)나 인스타그램 릴스를 보다가 크롬 사이드 패널에서 대화로 요구사항을 말하고, 대본의 뜻과 말투만 다듬는다. 줄 길이는 시스템이 맞춘다.

![구조도](docs/pipeline.png)

## 흐름

1. **시작 전 대화**(`server/agents/intake_agent.py`): 영상 정보와 자막을 찾아 보고 구간·입모양 여부·번역 요구를 정한다.
2. **받기·분리·전사**(`pipeline/media.py`, `separate.py`, `transcribe.py`): yt-dlp 로 받고, 목소리와 배경음을 나누고, 영어 문장과 시각을 얻는다.
3. **번역**(`pipeline/translate.py`, `server/agents/style_agent.py`): 원본 구간 길이로 줄마다 알맞은 음절 수를 정하고, 후보 중 음절 수·입모양 모음이 맞는 것을 고른다.
4. **대본 확인**(LangGraph `interrupt`): 사용자는 뜻과 말투(고유명사, 존댓말·반말, 감정)만 말한다. 고친 줄이 알맞은 음절 수의 ±15% 를 벗어나면 길이 맞춤 단계(`server/agents/length_fit.py`)가 고친 뜻을 지키며 다시 쓰고, 그 줄만 MOSS-TTS 로 미리 합성해 들려준다(`server/preview.py`).
5. **목소리**(`pipeline/tts.py`): MOSS-TTS 4B 로 원래 화자 목소리를 복제해 확정 대본을 합성한다. 줄마다 허용 길이를 합성 길이로 준다.
6. **섞기**(`pipeline/mix.py`): 줄 자리에 맞춰 놓고 배경음과 섞는다.
7. **립싱크**(`pipeline/lipsync/`): LatentSync 1.5. 얼굴 전처리는 번역·대본 확인 동안 그래픽카드가 쉬는 틈에 미리 해 둔다.

전 과정은 작업 하나당 LangGraph 상태 그래프(`server/job_graph.py`)로 돌고, 대본 확인에서 멈췄다가 체크포인트에서 이어 간다.

## 폴더

| 폴더 | 내용 |
|---|---|
| `extension/` | 크롬 확장: 영상 위 더빙 버튼, 사이드 패널 대화창(대본 보기, 줄 미리듣기), 결과 새 탭 |
| `server/` | 더빙 서버(`server.py`)와 작업 실행기(`worker.py`, `job_graph.py`), 미리듣기, MCP 서버, LLM 연결 |
| `server/agents/` | 에이전트: 시작 전 대화, 대본 대화, 번역 스타일, 길이 맞춤, 번역 예시, 자막 검색 |
| `server/devkit/` | GPU 없이 대화 에이전트만 개발하는 모드(견본 대본) |
| `pipeline/` | 더빙 단계: 받기, 분리, 전사, 번역, 목소리(MOSS-TTS), 섞기 |
| `pipeline/lipsync/` | LatentSync 1.5 얼굴 전처리와 립싱크 실행 도구 |
| `pipeline/front/` | 앞단 교체 구현: Mel-Band RoFormer 분리, WhisperX 전사, InsightFace 얼굴 |
| `tests/` | LLM·GPU 없이 도는 시험(가짜 모델·가짜 합성기) |
| `docker/`, `Dockerfile`, `compose.yaml` | 실행 환경(conda 환경 셋: dub, moss, latentsync) |
| `docs/` | 구조도(`pipeline.puml`, `pipeline.png`) |

`windows-local/`(개발 PC 에서 도커 없이 돌리는 실행 파일)과 `musetalk-colab/`(립싱크 모델 비교 실험)은 제출 구조 밖의 보조 폴더다.

## 실행

1. 서버: 저장소 폴더에서 `docker compose up -d`. 처음 한 번 할 일(로그인 토큰, 모델 받기)은 [docker/README.md](docker/README.md).
2. 크롬 확장: `chrome://extensions` 에서 개발자 모드를 켜고 `extension` 폴더를 압축해제된 확장 프로그램으로 올린다.
3. 유튜브 영상 오른쪽 아래 **한국어 더빙** 버튼 → 사이드 패널에서 요구사항을 말한다.

쓰는 법과 에이전트 구조는 [server/README.md](server/README.md), 확장은 [extension/README.md](extension/README.md).

시험(저장소 루트에서): `python -X utf8 tests/test_offline.py`, `python -X utf8 tests/test_platform.py`

## 구현 상태

- 분리는 지금 Demucs(htdemucs)로 돈다. 구조도의 Mel-Band RoFormer 는 `pipeline/front/separate_roformer.py` 에 있고, 분리 단계를 유지할지(빼면 배경음 섞기도 빠짐)는 비교 결과를 보고 정한다.
- 전사는 WhisperX large-v3 + 낱말 단위 정렬로 정했다(공식 자막 기준 20개 영상 낱말 오류율 5.19%, 자동 자막 7.88%). 지금 서버는 faster-whisper large-v3-turbo 로 돌고, WhisperX 는 `pipeline/front/asr_whisperx.py` 에 있다.
