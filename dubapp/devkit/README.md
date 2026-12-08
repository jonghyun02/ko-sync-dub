# 채팅 개발 모드 (GPU 없이 대화 에이전트만)

노트북처럼 GPU·모델이 없는 PC 에서 대화 에이전트를 고치고 시험하는 모드입니다. 시작 전 요구사항 대화(`intake_agent.py`), 대본 대화(`chat_agent.py`), 번역 스타일 에이전트(`style_agent.py`)가 진짜로 돕니다. 영상 받기·분리·받아쓰기·목소리·입모양만 견본과 건너뛰기로 바뀝니다.

## 필요한 것

- Windows, Python 3.11 권장(`py -3.11`, 없으면 `py -3`·`python` 으로 시도)
- Claude Code 설치·로그인 (`claude` 명령). 에이전트와 번역이 `claude -p` 를 부릅니다.
- 크롬

torch, CUDA, 모델, `dubpipe` 가상환경은 필요 없습니다. 처음 켤 때 `devkit\.venv` 를 만들고 numpy 만 설치합니다(대본 재순위가 씀). 이 PC 에 `dubpipe\.venv` 가 이미 있으면 그것을 씁니다. 켤 때마다 numpy 가 있는지 보고 없으면 다시 설치합니다.

## 켜기

1. `dubapp\devkit\start_dev_server.cmd` 를 실행합니다. 창에 `더빙 서버 준비: http://127.0.0.1:8765` 가 나오면 됩니다. `[경고] PATH 에서 찾지 못한 도구: ffmpeg, ffprobe, yt-dlp` 는 개발 모드에선 정상입니다(쓰지 않음).
2. 크롬 `chrome://extensions` → 개발자 모드 → 압축해제된 확장 프로그램 로드 → `dubapp\extension` 폴더.
   - 데스크톱 서버용 확장(`/extension.zip` 으로 받은 것)이 이미 있으면 개발하는 동안 꺼 둡니다(버튼이 두 개 생김).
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

- 파이썬(`*_agent.py`, `server.py`, `claude_translate.py`)을 고치면 서버 창을 닫고 다시 켭니다.
- 확장(`extension\sidepanel.*` 등)을 고치면 `chrome://extensions` 에서 새로고침하고, 열려 있는 유튜브 탭도 새로고침합니다.
- 작업 기록은 `devkit\jobs\` 에 쌓입니다(git 에 안 올라감). 처음부터 다시 하려면 그 폴더를 지웁니다.
- 서버 로그는 서버 창, 작업별 실행 로그는 `devkit\jobs\<작업>\log.txt`.

## 환경변수

| 이름 | 기본 | 뜻 |
|---|---|---|
| `DUBAPP_DEV_TRANSLATE` | `real` | `sample` 이면 견본 번역 복사 |
| `DUBAPP_DEV_STAGE_S` | `0.6` | 가짜 단계마다 쉬는 초 |
| `DUBAPP_DEV_JOBS_DIR` | `devkit\jobs` | 개발 모드 작업 폴더. `DUBAPP_JOBS_DIR` 는 무시합니다(진짜 작업과 섞이지 않게) |
| `DUBAPP_PORT` | `8765` | 포트. 같은 PC 에서 진짜 서버가 켜져 있으면 바꿈(확장 ⚙ 주소도 같이) |
| `DUBAPP_REMOTE` | `0` | 개발 모드는 이 PC 에서만 받음 |

## 파일

- `start_dev_server.cmd`: 개발 모드 서버 켜기
- `dev_worker.py`: 진짜 `worker.py` 를 그대로 돌리고 GPU 단계 함수만 바꿔 끼운 실행기
- `sample/`: 견본 받아쓰기·번역·영상 정보
- `placeholder.mp4`: ffmpeg 가 없을 때 쓰는 결과 자리 영상
