# 채팅 개발 모드 (GPU 없이 대화 에이전트만)

노트북처럼 GPU·모델이 없는 PC 에서 대화 에이전트를 고치고 시험하는 모드입니다. 시작 전 요구사항 대화(`intake_agent.py`), 대본 대화(`chat_agent.py`), 번역 스타일 에이전트(`style_agent.py`)가 진짜로 돕니다. 영상 받기·분리·받아쓰기·목소리·입모양만 견본과 건너뛰기로 바뀝니다.

## 필요한 것

- Docker(GPU 없어도 됨)
- 저장소 루트 `.env` 의 Claude Code 로그인 토큰(`CLAUDE_CODE_OAUTH_TOKEN`, [docker/README.md](../../docker/README.md) 의 "처음 한 번" 2번). 에이전트와 번역이 컨테이너 안에서 `claude -p` 를 부릅니다.
- 크롬

torch, CUDA, 모델은 필요 없습니다. Dockerfile 의 `dev` 대상(numpy 와 에이전트 패키지만 든 가벼운 이미지)으로 켜고, compose 의 `dev` 서비스가 `DUBAPP_WORKER` 로 이 폴더의 `dev_worker.py` 를 가리킵니다.

## 켜기

1. 저장소 폴더에서 켭니다. 로그에 `더빙 서버 준비: http://127.0.0.1:8765` 가 나오면 됩니다. `[경고] PATH 에서 찾지 못한 도구: …` 는 개발 모드에선 정상입니다(쓰지 않음).

   ```bash
   docker compose stop dub                       # 진짜 서버가 켜져 있으면 같은 8765 라 먼저 끕니다
   docker compose --profile dev up --build dev
   ```

2. 크롬 `chrome://extensions` → 개발자 모드 → 압축해제된 확장 프로그램 로드 → `dubapp\extension` 폴더.
   - 대화창 오른쪽 위 ⚙ 의 서버 주소가 `http://127.0.0.1:8765` 인지 확인합니다.
3. 유튜브 https://www.youtube.com/watch?v=fcfQkxwz4Oo 에서 더빙 버튼 → 대화창에 예를 들어 `14초부터 44초까지, 차분한 다큐 말투로`.
4. 받기·분리·받아쓰기는 몇 초 만에 지나가고, 번역(진짜)이 끝나면 대본에서 멈춥니다. 대화로 고치고 `이대로 만들어` 하면 시험 화면 영상이 결과로 열립니다.

## 진짜와 다른 점

| 단계 | 개발 모드 |
|---|---|
| 영상 받기, 분리, 받아쓰기 | 견본 받아쓰기 `sample/manifest_asr.json`(위 BBC 영상 14~44초, 8줄). **어떤 영상·구간을 골라도 이 대본**이라 위 영상·구간으로 시험해야 줄과 화면이 맞습니다. |
| 번역 | 진짜(claude + dubpipe 재순위 + 스타일 에이전트). `DUBAPP_DEV_TRANSLATE=sample` 이면 견본 번역 `sample/manifest_translate.json` 을 복사(LLM 안 씀, 말투 요청 반영 안 됨) |
| 목소리, 섞기, 입모양 | 건너뜀(대본만 넘김) |
| 결과 영상 | 소리 없는 시험 화면. ffmpeg 가 있으면 구간 길이, 없으면 `placeholder.mp4`(5초) |

대화에서 고친 줄, 되돌리기, 전체 다시 쓰기, `더빙에 반영` 흐름은 진짜와 같습니다.

## 고치고 다시 보기

- 파이썬(`*_agent.py`, `server.py`, `claude_translate.py`)을 고치면 `docker compose --profile dev up --build dev` 로 다시 만들어 켭니다(코드는 이미지의 마지막 층이라 그 층만 다시 만듦).
- 확장(`extension\sidepanel.*` 등)을 고치면 `chrome://extensions` 에서 새로고침하고, 열려 있는 유튜브 탭도 새로고침합니다.
- 작업 기록은 볼륨 `jobs-dev`(컨테이너 안 `/data/jobs`)에 쌓여 진짜 작업(`jobs`)과 섞이지 않습니다. 처음부터 다시 하려면 `docker compose --profile dev down` 뒤 `docker volume rm ko-sync-dub_jobs-dev`.
- 서버 로그는 `docker compose logs -f dev`, 작업별 실행 로그는 `docker compose exec dev cat /data/jobs/<작업>/log.txt`.

## 환경변수

저장소 루트 `.env` 에 적습니다.

| 이름 | 기본 | 뜻 |
|---|---|---|
| `DUBAPP_DEV_TRANSLATE` | `real` | `sample` 이면 견본 번역 복사 |
| `DUBAPP_DEV_STAGE_S` | `0.6` | 가짜 단계마다 쉬는 초 |
| `DUB_PORT` | `8765` | 호스트 쪽 포트. `dub` 서비스와 같은 값을 써서 둘 중 하나만 켭니다. 바꾸면 확장 ⚙ 주소도 같이 |

## 파일

- `dev_worker.py`: 진짜 `worker.py` 를 그대로 돌리고 GPU 단계 함수만 바꿔 끼운 실행기
- `sample/`: 견본 받아쓰기·번역·영상 정보
- `placeholder.mp4`: ffmpeg 가 없을 때 쓰는 결과 자리 영상
