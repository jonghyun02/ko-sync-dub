# 더빙 서버와 에이전트 (server/): 유튜브·쇼츠 화면의 한국어 더빙

유튜브 영상, 유튜브 쇼츠 오른쪽 아래 **한국어 더빙** 버튼을 누르면 크롬 오른쪽에 더빙 에이전트 대화창(사이드 패널)이 열린다. 요구사항(구간·말투·용어·입모양)을 채팅으로 말하면 대본까지 만들고 멈추며, 대본을 확인하고 **이대로 만들기**를 누르면 목소리·입모양을 만들고, 다 되면 서버의 결과 화면을 새 탭으로 연다.

서버는 도커 컨테이너로 띄운다([docker/README.md](../docker/README.md)). 크롬 확장은 같은 PC 의 `http://127.0.0.1:8765` 를 부른다.

```
크롬 확장(버튼·대화창·결과 새 탭)
   └─ http://127.0.0.1:8765  (docker compose 의 dub 서비스)
        서버(server.py, 작업은 한 번에 하나씩, 결과 화면 /play/…)
        └─ worker.py  작업 하나(LangGraph 상태 그래프, job_graph.py)
             받기(yt-dlp) → 분리(RoFormer) → 받아쓰기(WhisperX) ─┬─ 번역(LLM API) ─┬─ [대본 확인: 멈춤]
                                                              └─ 얼굴 전처리 띄우기 ┘
             [대본 확인: 사용자는 보기만]
             [만들기] ─┬─ 목소리(MOSS-TTS 4B) → 길이·소리 섞기 ─┬─ 입모양(LatentSync 1.5) → 마무리
                       └─ 얼굴 전처리(없거나 실패했으면 다시 띄움) ┘   (전처리 끝나기를 기다린 뒤)
```

분리·받아쓰기·섞기는 `pipeline` 의 단계 함수를 그대로 부른다. 번역은 LLM API(Claude 또는 OpenAI)로 문장 묶음마다 후보를 만들고, 후보를 고르는 기준(음절 길이·모음 DTW)은 `pipeline/translate.py` 를 쓴다. 목소리 합성(`pipeline/tts.py`)은 torch·transformers 판이 달라 MOSS 전용 환경의 파이썬으로 따로 띄운다.

## 에이전트 구조

도구를 스스로 고르며 여러 번 도는 **에이전트는 시작 전 대화 하나**다. 번역은 시작 전 대화에서 받은 번역 요구를 그대로 넣어 LLM 을 한 번 묻고 JSON 을 받는 **LLM 단계**다. 번역 결과를 다시 점검·고치거나 대본을 대화로 고치는 단계는 두지 않는다(번역 단계가 이미 줄마다 길이·입모양 모음까지 맞춘 후보를 고르므로, 대본 단계에서 사용자는 확인만 한다).

모델은 `.env` 의 키로 정해진다. Claude 키가 있으면 Claude, 없고 OpenAI 키만 있으면 OpenAI 를 쓰고, 둘 다 없으면 'API 키가 없습니다'를 띄운다.

| | Claude 키(`ANTHROPIC_API_KEY`)가 있을 때 | OpenAI 키(`OPENAI_API_KEY`)만 있을 때 |
|---|---|---|
| 에이전트(시작 전 대화) | `claude-sonnet-5-5`, 추론 medium | `gpt-6.2-sol`, 추론 medium(Responses API) |
| LLM 단계(번역) | `claude-haiku-5-5`, 추론 low | `gpt-6-luna`, 추론 low(Chat Completions) |

**에이전트**(ReAct 도구 고리, LangChain `create_agent`)

| 에이전트 | 하는 일 | 파일 |
|---|---|---|
| 시작 전 대화 | 영상 정보·챕터, 자막 하이브리드 검색(BM25 + multilingual-e5, RRF), 장기 기억(지난 번역 요구)을 보고 구간·입모양·번역 요구를 정해 시작 | `agents/intake_agent.py`, `agents/media_tools.py`, `memory.py` |

**LLM 단계**(한 번 묻고 JSON 받기, 구조화 출력)

| 단계 | 하는 일 | 파일 |
|---|---|---|
| 번역 | 문장 묶음마다 앞뒤 문맥과 번역 요구(style)를 넣어 줄마다 후보 3개(목표 음절 -4, -2, 0). 후보는 `pipeline/translate.py` 가 음절 수·입모양 모음으로 고름 | `agents/claude_translate.py` |

**그 밖**

| 부분 | 기법 | 파일 |
|---|---|---|
| 작업 실행 | LangGraph 상태 그래프, SQLite 체크포인터, 대본 확인 관문 `interrupt()`/`Command(resume=…)`, 얼굴 전처리 병렬 가지와 합류 | `job_graph.py`, `worker.py`, `face_prep.py` |
| 대본 보기 | 대화 기록 파일(`chat.json`), 대본·반영 여부 보기(LLM 없음) | `chat_log.py` |
| 공통 | 미들웨어(모델 호출·도구 호출 상한, 오래된 도구 결과 지우기, 매번 다시 만드는 시스템 프롬프트, 대화 한 차례 마감), JSONL 추적, Claude·OpenAI 고르기 | `agents/agent_kit.py`, `tracing.py`, `llm.py` |

- **LLM**: Claude API(Anthropic SDK) 또는 OpenAI API(OpenAI SDK). 고르는 규칙과 모델은 위 "에이전트 구조"의 표(`llm.provider`)이고, 모델은 `DUBAPP_CLAUDE_*`·`DUBAPP_OPENAI_*` 로 바꾼다(아래 "환경변수"). 도구 고리는 API 의 도구 호출을 그대로 쓰고(Claude 는 `llm.ClaudeChat`, OpenAI 는 `langchain_openai.ChatOpenAI` 를 Responses API 로), LLM 단계는 구조화 출력(JSON 스키마)으로 받는다. Claude 에이전트는 부를 때마다 시스템 프롬프트를 다시 만들고 오래된 도구 결과를 지우므로, 지난 thinking 블록은 다시 보내지 않는다.
- **대본 확인 관문**: 대본까지만 하는 실행은 그래프를 `script_gate` 에서 멈추고 실행기가 끝난다. "이대로 만들어"로 실행기가 다시 뜨면 `graph.sqlite` 의 체크포인트에서 관문 뒤부터 이어 간다. 번역부터 다시 하는 실행은 처음부터 돌되 끝난 단계는 `state.json` 의 `done` 으로 건너뛴다.
- **얼굴 전처리**: 받아쓰기가 끝나면 LatentSync 가상환경으로 `pipeline\lipsync\prep_faces.py` 를 실행기와 따로 띄워, 번역·대본 확인 동안 얼굴 검출·정렬 캐시(`work\s6_lipsync\face_cache\`)를 만든다(VRAM 약 0.45GB). 만들기 때 전처리가 없거나 실패했으면 목소리 합성과 나란히 다시 띄우고, 립싱크 단계가 시작할 때 끝나기를 기다린 뒤 `run_long.py --face-cache` 로 그 부분을 건너뛴다. 캐시가 원본과 맞지 않으면 그 자리에서 계산하고, 결과는 캐시가 없을 때와 바이트 단위로 같다. 취소하면 전처리도 끈다.
- **분리·받아쓰기(앞단 환경)**: `pipeline/separate.py`(Mel-Band RoFormer, audio-separator)와 `pipeline/transcribe.py`(WhisperX large-v3-turbo float16, 이어서 wav2vec2 낱말 정렬)를 앞단 환경 파이썬(`DUBAPP_FRONT_PY`, torch 2.8)으로 띄운다. 받아쓰기는 분리 전 원본 소리로 한다(공식 자막 기준 측정을 원본 소리로 했음). 정렬된 문장 시각으로 줄마다 허용 시간(원래 길이 + 다음 줄까지 쉼의 절반, 최대 0.6초)과 목표 음절 수(x 4.9)를 정하고, 분리한 목소리에서 SNR 이 가장 높은 문장을 참고 목소리로 자른다.
- **목소리(MOSS-TTS 4B)**: `pipeline/tts.py` 를 MOSS 환경 파이썬으로 띄운다. 12GB 카드에 언어 모델(bf16 약 7.8GiB)과 소리 코덱을 같이 올리지 않도록 세 번에 나눈다(코덱으로 문장마다 참고 음성 코드 만들기 → 언어 모델로 대사 생성 → 코덱으로 소리 복원). 참고 음성은 그 문장 원래 목소리가 1.5초 이상이고 SNR 12dB 이상이면 그 구간, 아니면 전체 참고 음성. 줄 길이는 번역이 음절 수를 맞춘 자리(`allowed_duration_sec`)를 MOSS 의 길이 지정(토큰 = 초 x 12.5)으로 준다(초당 8음절보다 빠르게는 만들지 않음). 생성 결과는 대사·길이·씨앗·참고 음성 지문으로 `work/s4_moss/` 에 남겨 대사가 바뀐 줄만 다시 만들고, 원본 목소리·참고 음성·모델이 바뀌면(분리를 다시 돌림 등) 캐시를 통째로 비운다. 작업이 언제든 강제로 꺼질 수 있어서 캐시·소리·기록은 임시 파일에 쓴 뒤 바꿔 넣고, 줄마다 결과 기록(`result.json`, 그 소리를 만든 생성 파일과 그때의 대사)을 바로 고친다. 세 번 다 빈 소리가 나온 줄은 짧은 무음으로 채우고 완료 알림에 줄 번호를 알린다.
- **시험**: `docker compose exec dub python -X utf8 tests/test_offline.py`(LLM·GPU 없이 19개, 가짜 모델로 도구 고리·상한·관문 멈춤과 이어 가기를, 가짜 API 로 Claude·OpenAI 호출과 키에 따른 선택과 번역 요청 모양을, 가짜 합성기 `tests/fake_moss.py` 로 목소리 단계를 봄).

## 처음 한 번

1. **서버**: 도커로 띄운다. Claude 또는 OpenAI API 키를 `.env` 에 넣고 `docker compose up -d`(자세한 순서는 [docker/README.md](../docker/README.md) 의 "처음 한 번"). 번역과 대화 에이전트가 이 키로 LLM 을 부른다.
2. **크롬 확장 올리기**(0.6.0): 크롬 주소창에 `chrome://extensions` 입력 → 오른쪽 위 **개발자 모드** 켜기 → **압축해제된 확장 프로그램을 로드합니다** → `extension` 폴더 선택.
   확장 파일이 바뀌면 같은 화면에서 이 확장의 **새로고침(↻)** 을 누르고 유튜브 탭도 새로고침한다(누르지 않으면 옛 서비스 워커가 그대로 돌아 사이드 패널이 비어 보일 수 있다).

## 쓰는 법

1. 저장소 폴더에서 `docker compose up -d` 로 서버를 켠다(`docker compose ps` 가 healthy 면 준비됨, 끌 때는 `docker compose down`).
2. 유튜브 영상·쇼츠를 열고 오른쪽 아래 **한국어 더빙** 버튼을 누르면 대화창이 열린다(크롬 툴바의 확장 아이콘으로도 열림).
   - 유튜브 일반 영상은 플레이어 안, 쇼츠는 쇼츠 플레이어 안(넘기면 다음 쇼츠로 따라감)에 버튼이 붙는다.
3. **요구사항 말하기**: "지금부터 30초, 친근한 반말로, action 은 작용으로", "처음부터 1분, 입모양은 빼고"처럼 말한다. 구간을 말하지 않으면 지금 위치부터 30초로 정하고 알려 준다(쇼츠나 90초 이하 영상은 처음부터 끝까지). 10분이 넘는 구간은 먼저 확인을 받는다.
4. **대본 확인**: 에이전트가 영상 받기, 목소리 분리, 받아쓰기, 번역까지 하고 멈춘다(영상 위 버튼은 '대본 확인'). 대본 줄을 누르면 그 위치로 가서 원문을 들어 볼 수 있고, 대본은 확인만 하고 고치는 대화는 없다.
5. **만들기**: **이대로 만들기** 버튼을 누르면 목소리 합성, 소리 섞기, 입모양(체크 상자 '입모양까지')을 만든다.
6. 끝나면 서버의 결과 화면(`/play/…`)이 새 탭으로 저절로 열린다(설정 화면에서 끌 수 있음, 한 결과에 한 번만). 대화창의 **▶ 결과 보기**도 새 탭으로 열고, **영상 위에서**는 원래 플레이어 위에 덮어 재생한다(**원본으로 돌아가기** 또는 Esc 로 닫음).
   - 결과 화면에는 영상 파일 받기, 원본 영상, 더빙 목록(`/`, 다 만든 더빙 전체) 링크가 있다.

- 대화창 위 **＋ 새 구간**은 같은 영상의 다른 구간을 새로 시작한다. 이 영상에서 만든 더빙 목록이 나오고, 누르면 그 작업으로 간다.
- 실패하면 대화창에 이유가 나오고, **다시 시도**(대본 전) 또는 **이어서 만들기**(대본 뒤)가 끝난 단계는 건너뛰고 이어서 한다. 만드는 중에는 **취소**할 수 있다.
- 분리와 받아쓰기도 그래픽카드를 짧게 쓴다(16초 구간에 수십 초). 오래 쓰는 목소리·입모양은 대본을 확인하고 만들 때만 쓴다.
- 끝나면 새 탭 열기는 영상 탭이나 대화창이 그 작업을 보고 있으면 바로, 그사이 다른 영상으로 넘어갔거나 대화창을 닫았으면 확장의 서비스 워커가 30초마다 확인해서 연다(최대 12시간 지켜봄). 크롬 정책상 처음 보는 사이트의 소리 있는 자동 재생은 막힐 수 있어서, 탭이 열린 뒤 재생 버튼을 한 번 눌러야 할 수 있다.
- 결과 주소의 `?t=` 값은 서버를 켤 때마다 바뀐다. 서버를 다시 켰으면 열려 있던 결과 탭은 막히므로 더빙 목록(`/`)이나 대화창에서 다시 연다.

## 작업 폴더

도커 볼륨 `jobs` 의 `/data/jobs/<영상id>_<시작초>-<끝초|end>/`(꺼낼 때는 `docker compose cp`)

영상 id 는 유튜브(일반·쇼츠) 11자 id. id 에 `_` 가 들어갈 수 있어서 작업 id 에서 영상 id 를 얻을 때는 앞에서 자르지 않고 뒤의 `_<시작>-<끝>` 을 뗀다.

| 파일 | 내용 |
|---|---|
| `job.json` | 주소·구간·번역 스타일 |
| `state.json` | 단계별 결과 경로와 끝난 단계 목록 |
| `progress.json`, `progress_ls.json` | 진행 상황(립싱크 끔/켬 따로) |
| `log.txt` | 전체 로그 |
| `chat.json` | 대화 기록(시작 전 요구사항 대화 포함) |
| `.lock`, `owner.json` | 지금 이 폴더를 쓰는 실행기(프로세스 번호·생성 시각·립싱크 여부). 서버를 다시 켜도 돌던 작업을 알아보고, 취소할 때 엉뚱한 프로세스를 끄지 않게 한다 |
| `work\manifest_<단계>.json` | 문장별 원문·번역 후보·채택 대사·합성 길이 |
| `work\s3_claude\` | LLM(Claude 또는 OpenAI)에 보낸 요청과 받은 후보 |
| `graph.sqlite` | 작업 그래프 체크포인트(대본 확인에서 멈춘 자리, 실행 기록) |
| `work\trace.jsonl` | 단계·에이전트·LLM·도구 호출 기록(한 줄에 하나, 시간·토큰·고른 도구) |
| `work\face_prep.json`, `work\s6_lipsync\face_cache\` | 따로 띄운 얼굴 전처리(pid·생성 시각)와 그 캐시 |
| `work\s1_preprocess\roformer\` | 분리한 목소리(`vocals.wav`)와 배경음(`no_vocals.wav`) |
| `work\s2_asr\` | 받아쓰기 결과(`asr.json`: 줄 목록·참고 목소리, `whisperx.json`: 낱말 시각까지 든 정렬 결과) |
| `work\s4_moss\` | MOSS-TTS 참고 음성 코드(`ref_<줄>_<구간 지문>.pt`), 생성 캐시(`gen_<줄>_<지문>.pt`), 원본 지문(`source.json`) |
| `work\s4_tts\` | 합성한 줄 소리(`seg_*_raw.wav`), `result.json`(줄마다 생성 파일·대사·길이·참고 방식) |
| `result.mp4`, `result_ls.mp4` | 결과(립싱크 끔/켬) |

받은 원본 영상은 `jobs\_src\<영상id>\` 에 한 번만 받아 두고 구간은 이 PC에서 자른다. 화질은 짧은 변 1080 까지 h264 를 고른다(가로 영상 1920x1080, 쇼츠 1080x1920). yt-dlp 의 구간 받기(`--download-sections`)는 영상 쪽이 HTTP 400 으로 끊겨 소리만 남는 일이 있어서 쓰지 않는다.

## 요구사항 받기 에이전트(`intake_agent.py`)

더빙을 시작하기 전 대화. 영상 종류(youtube·shorts)·제목·길이·지금 위치·이 영상에서 이미 만든 구간을 같이 보내고, 에이전트가 답만 하거나(answer) 구간·입모양 여부·번역 요구(style)를 정해 시작한다(start). 시작하면 작업을 `until=translate` 로 차례에 넣어(실행기 `--until translate`) 번역 뒤 진행 상태를 `script` 로 두고 멈춘다. 시작 전 대화는 `jobs\_intake\<영상id>\chat.json` 에 있다가 작업이 시작되면 그 작업의 `chat.json` 으로 옮겨진다. 실측 약 5초.

- 대본이 이미 있는 구간을 다시 요청하면 다시 돌리지 않고 그 작업으로 옮긴다. 번역 요구가 지금과 다르면 그 요구로 번역부터 다시 한다(`from=translate`, `until=translate`).
- 10분이 넘는 구간은 서버가 한 번 더 막는다. 바로 앞 답이 같은 구간의 경고였고 사용자가 괜찮다고 해야 시작한다.

## 대본 확인(크롬 사이드 패널)

대본이 나온 뒤에는 사용자가 확인만 한다(`chat_log.py`, `extension/sidepanel.*`). 대본을 고치는 대화·되돌리기는 없고, 입력칸도 시작 전 대화에서만 보인다. 진행 상황과 "대본이 나왔어요", "다 만들었어요" 같은 알림은 대화 기록에 남는다.

- 위에는 대본(줄 번호, 시각, 원문, 한국어 대사, 음절 수/알맞은 음절 수)이 나온다. 줄을 누르면 원본 영상(또는 열려 있는 더빙 영상)이 그 위치로 간다.
- **이대로 만들기**를 누르면 지금 설정(입모양까지 여부)으로 목소리부터 만든다. 대본이 소리와 같으면 남은 단계만 이어서 한다.
- 번역 단계가 도중에 멈춘 작업은 **다시 시도**로 대본까지 먼저 끝낸다.
- 다른 영상으로 옮기면 대화창이 그 영상의 시작 전 대화로 바뀐다. 대본을 확인 중이거나 만드는 중인 작업이 있는 영상이면 그 작업이 열린다.

## 특정 단계부터 다시 돌리기

화면 대신 직접 부를 때.

`body.json` 을 **UTF-8** 로 저장한다(명령줄에 한글을 바로 넣으면 창 인코딩에 따라 깨져 400 이 난다).

```json
{"url": "https://www.youtube.com/watch?v=<id>", "start": 14, "end": 44, "lipsync": true,
 "from": "translate", "style": "반말로, 친구한테 설명하듯"}
```

```
curl -X POST http://127.0.0.1:8765/api/jobs -H "X-Dubapp: 1" -H "Content-Type: application/json" --data-binary @body.json
```

- `style` 은 번역 요청에 그대로 들어가는 번역 요구다(300자까지). 비우면 기본 번역.
- `"until": "translate"` 를 주면 번역까지 하고 대본 확인 대기(`script`)로 멈춘다(대화창이 쓰는 방식). 이어서 만들려면 `POST /api/jobs/<id>/render` `{"lipsync": true}`.
- `from` 이 번역이거나 그 앞이면 번역 세대(`state.json` 의 `translate_gen`)가 올라가 LLM 에 전부 새로 묻는다(같은 스타일이어도). 중간에 끊겨 이어서 다시 시도할 때만 같은 세대의 저장해 둔 답을 쓴다.
- 결과 영상 주소(`/media/...`, `/play/...`)에는 서버를 켤 때마다 바뀌는 `?t=` 값이 붙는다. 다른 사이트가 더빙 기록을 떠보지 못하게 하려는 것으로, 서버를 다시 켰으면 더빙 버튼에서 결과를 다시 연다.

## 환경변수

바꿀 값은 저장소 루트의 `.env` 에 적는다. '이미지가 정함'은 Dockerfile 이 넣어 둔 값이다.

| 이름 | 기본값 |
|---|---|
| `DUB_PORT`(`.env`) | 8765. 호스트 쪽 포트(컨테이너 안 `DUBAPP_PORT` 는 8765 고정). 바꾸면 확장 설정 화면의 서버 주소에 포트를 적고 `manifest.json` 의 127.0.0.1 권한도 바꿀 것 |
| `ANTHROPIC_API_KEY`(`.env`) | 없음. Claude API 키(있으면 Claude 를 씀) |
| `OPENAI_API_KEY`(`.env`) | 없음. OpenAI API 키(Claude 키가 없을 때 씀). 둘 중 하나는 넣을 것 |
| `DUBAPP_CLAUDE_MODEL` | `claude-haiku-5-5`(번역) |
| `DUBAPP_CLAUDE_EFFORT` | `low`(Claude API 의 `output_config.effort`: low·medium·high·xhigh·max) |
| `DUBAPP_CLAUDE_AGENT_MODEL` | `claude-sonnet-5-5`(시작 전 대화 에이전트) |
| `DUBAPP_CLAUDE_AGENT_EFFORT` | `medium` |
| `DUBAPP_OPENAI_MODEL` | `gpt-6-luna`(번역, Chat Completions) |
| `DUBAPP_OPENAI_EFFORT` | `low`(`reasoning_effort`: none·low·medium·high·xhigh·max) |
| `DUBAPP_OPENAI_AGENT_MODEL` | `gpt-6.2-sol`(시작 전 대화 에이전트, Responses API) |
| `DUBAPP_OPENAI_AGENT_EFFORT` | `medium`(GPT-6.2 Sol 은 none 을 받지 않음) |
| `DUBAPP_JOBS_DIR` | `/data/jobs`(이미지가 정함, 볼륨 `jobs`) |
| `DUBAPP_GPU_BUSY_MIB` | 5000 (다른 작업이 GPU 를 이보다 많이 쓰면 시작하지 않음) |
| `DUBAPP_LATENTSYNC_DIR` | `/opt/LatentSync`(이미지가 정함, 가중치는 볼륨 `latentsync`) |
| `DUBAPP_YTDLP` | PATH 의 `yt-dlp`(conda 환경 dub) |
| `DUBAPP_LATENTSYNC_PY` | `/usr/local/bin/latentsync-python`(conda 환경 latentsync 로 실행, 이미지가 정함) |
| `DUBAPP_LATENTSYNC_RUNNER`, `DUBAPP_LATENTSYNC_PREP` | `pipeline/lipsync/` 의 실행 도구 |
| `DUBAPP_FRONT_PY` | `/usr/local/bin/front-python`(conda 환경 front 로 실행, 이미지가 정함): 분리·받아쓰기 |
| `DUBAPP_SEPARATOR_MODELS` | `/root/.cache/audio-separator`(이미지가 정함, RoFormer 모델 파일 약 0.9GB) |
| `DUBAPP_MOSS_PY` | `/usr/local/bin/moss-python`(conda 환경 moss 로 실행, 이미지가 정함) |
| `DUBAPP_MOSS_MODEL`, `DUBAPP_MOSS_CODEC` | `OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5`, `OpenMOSS-Team/MOSS-Audio-Tokenizer-v2`(HF 이름이면 처음 쓸 때 받음, 폴더 경로도 됨) |

## 한계

- GPU 가 하나라 작업은 차례로 돈다. 다른 GPU 작업(학습 등)이 돌고 있으면 시작하지 않고 알려 준다.
- 화자 구분이 없다(전사 단계가 모든 문장을 SPEAKER_00 으로 둠). 문장마다 그 문장의 원래 목소리를 참고 음성으로 쓴다.
- 립싱크 결과는 25fps 로 다시 인코딩된다. 얼굴이 안 잡힌 프레임은 원본 그대로 둔다.
- 영상에 박힌 영어 자막(번인 자막)은 그대로 남는다.
