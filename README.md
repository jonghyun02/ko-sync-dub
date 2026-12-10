# 발화 타이밍과 입모양까지 맞추는 한국어 더빙 시스템

> **시연용 브랜치(`demo/tailscale`)입니다. 제출판은 `main` 입니다.**
> 데스크탑에서 더빙 서버를 도커 없이 윈도에서 직접 띄우고, 노트북의 크롬 확장이 같은 계정의 Tailscale 로 데스크탑을 부릅니다(확장 ⚙ 에 데스크탑의 Tailscale 이름). 도커 컨테이너 안에서는 Tailscale 원격이 꺼져 있습니다.
> `main` 은 같은 PC(127.0.0.1) 전용으로 Tailscale 코드를 뺐습니다. `main` 의 수정은 `git merge main` 으로 받아 옵니다.

영어 영상을 원본의 발화 길이와 쉼에 맞춘 한국어 대본으로 옮기고, 원래 화자의 목소리로 합성한 뒤 입모양까지 맞춘다. 사용자는 유튜브(일반·쇼츠)를 보다가 크롬 사이드 패널에서 대화로 요구사항을 말하고, 대본의 뜻과 말투만 다듬는다. 줄 길이는 시스템이 맞춘다.

![구조도](docs/pipeline.png)

## 흐름

1. **시작 전 대화**(`server/agents/intake_agent.py`): 영상 정보와 자막을 찾아 보고 구간·입모양 여부·번역 요구를 정한다.
2. **받기·분리·전사**(`pipeline/media.py`, `separate.py`, `transcribe.py`): yt-dlp 로 받고, Mel-Band RoFormer 로 목소리와 배경음을 나누고, WhisperX large-v3-turbo 받아쓰기와 낱말 단위 정렬로 영어 문장과 그 시각을 얻는다. 목소리는 MOSS-TTS 의 참고 음성에, 배경음은 섞기에 쓴다.
3. **번역**(`pipeline/translate.py`, `server/agents/style_agent.py`): 원본 구간 길이로 줄마다 알맞은 음절 수를 정하고, 후보 중 음절 수·입모양 모음이 맞는 것을 고른다.
4. **대본 확인**(LangGraph `interrupt`, `server/agents/chat_agent.py`): 사용자는 대본 대화 에이전트에게 뜻과 말투(고유명사, 존댓말·반말, 감정)만 말한다. 고친 줄이 알맞은 음절 수의 ±15% 를 벗어나면 길이 맞춤 단계(`server/agents/length_fit.py`)가 고친 뜻을 지키며 다시 쓰고, 그 줄만 MOSS-TTS 로 미리 합성해 들려준다(`server/preview.py`).
5. **목소리**(`pipeline/tts.py`): MOSS-TTS 4B 로 원래 화자 목소리를 복제해 확정 대본을 합성한다. 줄마다 허용 길이를 합성 길이로 준다.
6. **섞기**(`pipeline/mix.py`): 줄 자리에 맞춰 놓고 배경음과 섞는다.
7. **립싱크**(`pipeline/lipsync/`): LatentSync 1.5. 얼굴 전처리는 번역·대본 확인 동안 그래픽카드가 쉬는 틈에 미리 해 둔다.

전 과정은 작업 하나당 LangGraph 상태 그래프(`server/job_graph.py`)로 돌고, 대본 확인에서 멈췄다가 체크포인트에서 이어 간다.

대화 에이전트 2개(시작 전 대화, 대본 대화)와 LLM 단계 3개(번역, 번역 스타일, 길이 맞춤)가 쓰는 LLM 은 `.env` 의 키로 고른다. Claude 키(`ANTHROPIC_API_KEY`)가 있으면 Claude(에이전트 `claude-sonnet-5-5`, LLM 단계 `claude-haiku-5-5`), 없고 OpenAI 키(`OPENAI_API_KEY`)만 있으면 OpenAI(에이전트 `gpt-6.2-sol`, LLM 단계 `gpt-6-luna`)를 쓰고, 둘 다 없으면 'API 키가 없습니다'를 띄운다. 자세한 구조는 [server/README.md](server/README.md) 의 "에이전트 구조".

## 폴더

| 폴더 | 내용 |
|---|---|
| `extension/` | 크롬 확장: 영상 위 더빙 버튼, 사이드 패널 대화창(대본 보기, 줄 미리듣기), 결과 새 탭 |
| `server/` | 더빙 서버(`server.py`)와 작업 실행기(`worker.py`, `job_graph.py`), 미리듣기, LLM 연결 |
| `server/agents/` | 대화 에이전트 2개(시작 전 대화, 대본 대화)와 LLM 단계 3개(번역, 번역 스타일, 길이 맞춤), 도우미(번역 예시, 자막 검색) |
| `pipeline/` | 더빙 단계: 받기, 분리(RoFormer), 전사(WhisperX), 번역, 목소리(MOSS-TTS), 섞기 |
| `pipeline/lipsync/` | LatentSync 1.5 얼굴 전처리와 립싱크 실행 도구 |
| `tests/` | LLM·GPU 없이 도는 시험(가짜 모델·가짜 합성기·가짜 실행기, 견본 대본) |
| `docker/`, `Dockerfile`, `compose.yaml` | 실행 환경(conda 환경 넷: dub, front, moss, latentsync) |
| `docs/` | 구조도(`pipeline.puml`, `pipeline.png`) |

## 실행

1. 서버: 저장소 폴더에서 `docker compose up -d`. 처음 한 번 할 일(Claude 또는 OpenAI API 키, 모델 받기)은 [docker/README.md](docker/README.md).
2. 크롬 확장: `chrome://extensions` 에서 개발자 모드를 켜고 `extension` 폴더를 압축해제된 확장 프로그램으로 올린다.
3. 유튜브 영상 오른쪽 아래 **한국어 더빙** 버튼 → 사이드 패널에서 요구사항을 말한다.

쓰는 법과 에이전트 구조는 [server/README.md](server/README.md), 확장은 [extension/README.md](extension/README.md).

시험(저장소 루트에서): `python -X utf8 tests/test_offline.py`, `python -X utf8 tests/test_platform.py`

## 구현 상태

- 환경은 torch 판이 달라 넷으로 나뉜다: 서버·번역·섞기(dub), 분리·전사(front, torch 2.8, `docker/conda/front-requirements.txt`), 목소리(moss, `docker/conda/moss-requirements.txt`), 립싱크(latentsync). 실행기는 단계마다 그 환경의 파이썬을 따로 띄운다.
- 전사는 WhisperX large-v3-turbo + 낱말 단위 정렬이다. 대본이 나오기까지 사용자가 기다리므로 속도를 위해 large-v3 에서 turbo 로 바꿨다(turbo 는 디코더만 32층→4층, 인코더·정렬은 같음). 바꾸기 전 측정은 공식 자막 기준 영상 20개 낱말 오류율 WhisperX large-v3 5.19%, 유튜브 자동 자막 7.88%, 옛 faster-whisper turbo 7.80% 이고, WhisperX + turbo 는 아직 재지 않았다. 이 측정은 분리 전 원본 소리로 했기 때문에 전사 입력은 원본 소리이고, 참고 목소리는 분리한 목소리에서 자른다. 낱말 정렬을 빼면 문장 시각이 없어 목표 음절이 문장 절반 이상에서 25% 넘게 틀어진다.
- 분리는 Mel-Band RoFormer(Kim 보컬 모델, audio-separator)다. 분리를 두는 까닭은 배경음 섞기와 MOSS 참고 음성이다(전사 정확도에는 분리가 필요 없었음).
