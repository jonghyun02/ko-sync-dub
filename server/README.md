# 더빙 서버와 에이전트 (server/): 유튜브·쇼츠 화면의 한국어 더빙

유튜브 영상, 유튜브 쇼츠 오른쪽 아래 **한국어 더빙** 버튼을 누르면 크롬 오른쪽에 사이드 패널(더빙 창)이 열린다. 패널에서 구간(영상 전체/일부분)·입모양을 고르고 마이크를 누르면 끝까지 더빙하며(진행 중 취소 가능), 번역이 나오면 대본을 바로 볼 수 있고 다 되면 결과 화면(`/play/…`)이 새 탭으로 열린다. 백엔드 API 로 시작 전 대화(`intake_agent`)와 대본 확인 멈춤(`until=translate`) 흐름도 함께 지원한다.

서버는 도커 컨테이너로 띄운다([docker/README.md](../docker/README.md)). 크롬 확장은 같은 PC 의 `http://127.0.0.1:8765` 를 부른다.

```
크롬 확장(버튼·사이드 패널·결과 새 탭)
   └─ http://127.0.0.1:8765  (docker compose 의 dub 서비스, 비-root dubapp)
        서버(server.py, 작업은 한 번에 하나씩, 결과 화면 /play/…, WebVTT 자막 /media/.../subs.vtt)
        └─ worker.py  작업 하나(LangGraph 상태 그래프, job_graph.py)
             받기(yt-dlp) → 분리(RoFormer) → 받아쓰기(WhisperX) ─┬─ 번역(LLM API) ─┬─ [script_gate]
                                                              └─ 얼굴 전처리* ──┘
             → 목소리(MOSS-TTS 4B) ─┬─ 길이·소리 섞기(CPU) ─┬─ 입모양(LatentSync 1.5) → 마무리
                                    └─ 얼굴 전처리(GPU) ────┘   (전처리 끝나기를 기다린 뒤)
             * 원클릭 실행은 GPU 경합을 피하려 얼굴 전처리를 목소리 뒤(섞기와 병렬)로 미루고,
               until=translate 대본 확인 모드일 때만 대기 시간 동안 미리 띄운다.
```

섞기(`pipeline/mix.py`)와 번역(`pipeline/translate/`)은 `dub` 환경에서 직접 부른다. 분리(`pipeline/separate.py`)·받아쓰기(`pipeline/transcribe.py`)는 `front` 환경(`DUBAPP_FRONT_PY`), 목소리 합성(`pipeline/tts.py`)은 `moss` 환경(`DUBAPP_MOSS_PY`), 립싱크(`pipeline/lipsync/`)는 `latentsync` 환경(`DUBAPP_LATENTSYNC_PY`) 파이썬으로 각각 서브프로세스 실행한다.

## 에이전트 구조

도구를 스스로 고르며 여러 번 도는 **에이전트는 시작 전 대화 하나**다. 번역은 정해진 순서로 LLM 을 2~4번 부르는 **LLM 단계**다: 번역단이 대본 전체를 한 번에 옮기고, 독립 검사자 둘(CED → CETC)이 모두 치명적 오류라고 본 줄만 번역자가 고친다. 대본을 대화로 고치는 단계는 두지 않는다(대본 단계에서 사용자는 확인만 한다).

LLM 은 Claude API 하나다(`.env` 의 `ANTHROPIC_API_KEY`, 없으면 'API 키가 없습니다'를 띄운다).

| | 모델 |
|---|---|
| 에이전트(시작 전 대화) | `claude-sonnet-5-5`, 추론 medium |
| LLM 단계(번역) | `claude-haiku-5-5`, 추론(thinking) 끔(수업 조건상 추론형 모델 금지) |

**에이전트**(ReAct 도구 고리, LangChain `create_agent`)

| 에이전트 | 하는 일 | 파일 |
|---|---|---|
| 시작 전 대화 | 영상 정보·챕터, 자막 하이브리드 검색(BM25 + multilingual-e5, RRF), 장기 기억(지난 입모양 설정)을 보고 구간·입모양을 정해 시작 | `agents/intake_agent.py`, `agents/media_tools.py`, `memory.py` |

**LLM 단계**(정해진 순서로 묻기, 프롬프트는 `pipeline/translate/prompts/` 의 txt)

| 단계 | 하는 일 | 파일 |
|---|---|---|
| 번역 | ① 번역단: 대본 전체를 한 번에(맥락 분석 → 줄마다 앞뒤 단서 → 관용구·속어 탐지 → 자기 점검 → 번역, 줄마다 목표 음절 수에 가깝게) ② CED: 치명적 오류가 있는 줄 찾기(없으면 여기서 끝) ③ CETC: 그 줄의 오류 유형 확인(NOT 이면 안 고침) ④ 수정: ②와 ③이 모두 오류라고 본 줄만. 앞단(전사)이 넘긴 언어(`ASR_LANGUAGE`, 서버 기본 영어)를 따르고, 값이 없을 때만 원문 글자로 영어·중국어를 판단 | `pipeline/translate/translator.py` |

**그 밖**

| 부분 | 기법 | 파일 |
|---|---|---|
| 작업 실행 | LangGraph 상태 그래프, SQLite 체크포인터, 대본 확인 관문 `interrupt()`/`Command(resume=…)`, 얼굴 전처리 병렬 가지와 합류 | `job_graph.py`, `worker.py`, `face_prep.py` |
| 대본 보기 | 대화 기록 파일(`chat.json`), 대본·반영 여부 보기(LLM 없음) | `chat_log.py` |
| 공통 | 미들웨어(모델 호출·도구 호출 상한, 오래된 도구 결과 지우기, 매번 다시 만드는 시스템 프롬프트, 대화 한 차례 마감), JSONL 추적, Claude API 호출 | `agents/agent_kit.py`, `tracing.py`, `llm.py` |

- **LLM**: Claude API(Anthropic SDK). 모델은 위 "에이전트 구조"의 표이고 `DUBAPP_CLAUDE_*` 로 바꾼다(아래 "환경변수"). 도구 고리는 API 의 도구 호출을 그대로 쓰고(`llm.ClaudeChat`), 번역은 답 글에서 마지막 JSON 배열을 읽는다. 에이전트는 부를 때마다 시스템 프롬프트를 다시 만들고 오래된 도구 결과를 지우므로, 지난 thinking 블록은 다시 보내지 않는다.
- **대본 확인 관문**: 대본까지만 하는 실행(`--until translate`)은 그래프를 `script_gate` 에서 멈추고 실행기가 끝난다. 사이드 패널의 **이어서** 버튼(또는 `POST /api/jobs/<id>/render`)으로 실행기가 다시 뜨면 `graph.sqlite` 의 체크포인트에서 관문 뒤부터 이어 간다. 번역부터 다시 하는 실행은 처음부터 돌되 끝난 단계는 `state.json` 의 `done` 으로 건너뛴다.
- **얼굴 전처리**: 대본 확인 대기(`--until translate`)에서는 받아쓰기 직후 LatentSync 가상환경으로 `pipeline/lipsync/prep_faces.py` 를 미리 띄워 캐시(`work/s6_lipsync/face_cache/`)를 만들고, 원클릭 실행에서는 MOSS-TTS 4B 와 GPU VRAM 이 겹치지 않도록 `tts` 뒤 CPU 섞기(`mix`) 단계와 병렬로 띄운다. 대본 대기 중 띄운 전처리가 아직 끝나지 않았다면 `stage_tts` 시작 전 기다린 뒤 합성한다. 취소하면 전처리도 끈다.
- **분리·받아쓰기(앞단 환경)**: `pipeline/separate.py`(Mel-Band RoFormer, audio-separator)와 `pipeline/transcribe.py`(WhisperX large-v3-turbo float16, 이어서 wav2vec2 낱말 정렬)를 앞단 환경 파이썬(`DUBAPP_FRONT_PY`, torch 2.8)으로 띄운다. 받아쓰기는 분리 전 원본 소리로 한다(공식 자막 기준 측정을 원본 소리로 했음). 정렬된 문장 시각으로 줄마다 허용 시간(원래 길이 + 다음 줄까지 쉼의 절반, 최대 0.6초)과 목표 음절 수(x 4.9)를 정하고, 분리한 목소리에서 SNR 이 가장 높은 문장을 참고 목소리로 자른다.
- **목소리(MOSS-TTS 4B)**: `pipeline/tts.py` 를 MOSS 환경 파이썬으로 띄운다. 12GB 카드에 언어 모델(bf16 약 7.8GiB)과 소리 코덱을 같이 올리지 않도록 세 번에 나눈다(코덱으로 화자 대표 참고 음성 코드 만들기 → 언어 모델로 대사 생성 → 코덱으로 소리 복원). 기본 참고 전략은 `speaker_first`(화자별 최적 발화 구간 ≤10초로 음색 통일, SHA-256 중복 인코딩 방지)이며 `segment_first` 도 지원한다. 줄 길이는 허용 시간(`allowed_duration_sec`)을 자연 발화 가드와 함께 토큰(초 x 12.5)으로 준다. 생성 캐시(`work/s4_moss/`)는 원본·모델 지문이 바뀌면 통째로 비우고, 세 번 다 빈 소리가 나온 줄은 짧은 무음으로 채운다.
- **시험**: `docker compose exec dub python -X utf8 tests/test_offline.py`, `tests/test_platform.py`, `tests/test_tts_mix.py`, `tests/test_review_fixes.py`.

## 처음 한 번

1. **서버**: 도커로 띄운다. Claude API 키를 `.env` 에 넣고 `docker compose up -d`(자세한 순서는 [docker/README.md](../docker/README.md) 의 "처음 한 번"). 번역과 대화 에이전트가 이 키로 LLM 을 부른다.
2. **크롬 확장 올리기**(0.7.0): 크롬 주소창에 `chrome://extensions` 입력 → 오른쪽 위 **개발자 모드** 켜기 → **압축해제된 확장 프로그램을 로드합니다** → `extension` 폴더 선택.
   확장 파일이 바뀌면 같은 화면에서 이 확장의 **새로고침(↻)** 을 누르고 유튜브 탭도 새로고침한다(누르지 않으면 옛 서비스 워커가 그대로 돌아 사이드 패널이 비어 보일 수 있다).

## 쓰는 법

1. 저장소 폴더에서 `docker compose up -d` 로 서버를 켠다(`docker compose ps` 가 healthy 면 준비됨, 끌 때는 `docker compose down`).
2. 유튜브 영상·쇼츠를 열고 오른쪽 아래 **한국어 더빙** 버튼을 누르면 사이드 패널이 열린다(크롬 툴바의 확장 아이콘으로도 열림).
   - 유튜브 일반 영상은 플레이어 안, 쇼츠는 쇼츠 플레이어 안(넘기면 다음 쇼츠로 따라감)에 버튼이 붙는다.
3. **구간·입모양 고르기 & 시작**: **영상 전체** 또는 **영상 일부분**(시작·끝, '현재 위치를 시작으로')과 **입모양 맞추기**를 고르고 가운데 마이크를 누른다. 진행 중에는 **취소** 버튼으로 멈출 수 있다.
4. **대본 보기**: 번역이 끝나면 패널에 대본이 나온다(줄을 누르면 그 위치로 이동). 멈춘 작업은 다시 눌러 끝난 단계를 건너뛰고 이어서 만든다.
5. 끝나면 서버의 결과 화면(`/play/…`)이 새 탭으로 저절로 열린다(설정 화면에서 끌 수 있음, 한 결과에 한 번만). 아래 **영상 위**·**새 탭**·**자막 ON/OFF** 버튼으로 플레이어 위 덮어 재생이나 한국어 WebVTT 자막(믹싱된 실제 배치 시각 기준)을 켤 수 있다.
   - 결과 화면에는 영상 파일 받기, 원본 영상, 더빙 목록(`/`, 다 만든 더빙 전체) 링크가 있다.

- 실패하거나 취소하면 사이드 패널에 상태가 나오고, 대본 전에는 마이크, 대본 뒤에는 **이어서** 버튼으로 끝난 단계를 건너뛰고 이어서 만든다. 진행 중에는 **취소**할 수 있다.
- 분리·받아쓰기도 그래픽카드를 짧게 쓰며, 목소리(MOSS-TTS)·입모양(LatentSync) 단계가 GPU 를 주로 사용한다.
- 끝나면 새 탭 열기는 영상 탭이나 대화창이 그 작업을 보고 있으면 바로, 그사이 다른 영상으로 넘어갔거나 대화창을 닫았으면 확장의 서비스 워커가 30초마다 확인해서 연다(최대 12시간 지켜봄). 크롬 정책상 처음 보는 사이트의 소리 있는 자동 재생은 막힐 수 있어서, 탭이 열린 뒤 재생 버튼을 한 번 눌러야 할 수 있다.
- 결과 주소의 `?t=` 값은 서버를 켤 때마다 바뀐다. 서버를 다시 켰으면 열려 있던 결과 탭은 막히므로 더빙 목록(`/`)이나 대화창에서 다시 연다.

## 작업 폴더

도커 볼륨 `jobs` 의 `/data/jobs/<영상id>_<시작초>-<끝초|end>/`(꺼낼 때는 `docker compose cp`)

영상 id 는 유튜브(일반·쇼츠) 11자 id. id 에 `_` 가 들어갈 수 있어서 작업 id 에서 영상 id 를 얻을 때는 앞에서 자르지 않고 뒤의 `_<시작>-<끝>` 을 뗀다.

| 파일 | 내용 |
|---|---|
| `job.json` | 주소·영상 id·구간(`start`, `end`)·생성 시각 |
| `state.json` | 단계별 결과 경로와 끝난 단계 목록 |
| `progress.json`, `progress_ls.json` | 진행 상황(립싱크 끔/켬 따로) |
| `log.txt` | 전체 로그 |
| `chat.json` | 대화 기록(시작 전 요구사항 대화 포함) |
| `.lock`, `owner.json` | 지금 이 폴더를 쓰는 실행기(프로세스 번호·생성 시각·립싱크 여부). 서버를 다시 켜도 돌던 작업을 알아보고, 취소할 때 엉뚱한 프로세스를 끄지 않게 한다 |
| `work/manifest_<단계>.json` | 문장별 원문·대사(`translated_ko`)·검사단 기록(`cetc`, `translation_before_revision`, `asr_suspect`)·합성 길이 |
| `work/s3_translate/log.json` | 번역단·검사단에 보낸 프롬프트와 받은 답 전문, 검사 판정(CED·CETC), 토큰·비용 |
| `graph.sqlite` | 작업 그래프 체크포인트(대본 확인에서 멈춘 자리, 실행 기록) |
| `work/trace.jsonl` | 단계·에이전트·LLM·도구 호출 기록(한 줄에 하나, 시간·토큰·고른 도구) |
| `work/face_prep.json`, `work/s6_lipsync/face_cache/` | 따로 띄운 얼굴 전처리(pid·생성 시각)와 그 캐시 |
| `work/s1_preprocess/roformer/` | 분리한 목소리(`vocals.wav`)와 배경음(`no_vocals.wav`) |
| `work/s2_asr/` | 받아쓰기 결과(`asr.json`: 줄 목록·참고 목소리, `whisperx.json`: 낱말 시각까지 든 정렬 결과) |
| `work/s4_moss/` | MOSS-TTS 참고 음성(`vocals_48k.wav`, `ref_global_48k.wav`, `ref_sha_*.pt`, `ref_meta.json`, `ref_*.pt`), 생성 캐시(`gen_*.pt`), 원본 지문(`source.json`) |
| `work/s4_tts/` | 합성한 줄 소리(`seg_*_raw.wav`), `result.json`(줄마다 생성 파일·대사·길이·참고 방식) |
| `result.mp4`, `result_ls.mp4` | 결과(립싱크 끔/켬) |

받은 원본 영상은 `/data/jobs/_src/<영상id>/` 에 한 번만 받아 두고 구간은 이 PC에서 자른다. 화질은 짧은 변 1080 까지 h264 를 고른다(가로 영상 1920x1080, 쇼츠 1080x1920). yt-dlp 의 구간 받기(`--download-sections`)는 영상 쪽이 HTTP 400 으로 끊겨 소리만 남는 일이 있어서 쓰지 않는다.

## 요구사항 받기 에이전트(`intake_agent.py`)

더빙을 시작하기 전 대화. 영상 종류(youtube·shorts)·제목·길이·지금 위치·이 영상에서 이미 만든 구간을 같이 보내고, 에이전트가 답만 하거나(answer) 구간·입모양 여부를 정해 시작한다(start). 말투·용어 같은 번역 요구는 받지 않는다. 시작하면 작업을 `until=translate` 로 차례에 넣어(실행기 `--until translate`) 번역 뒤 진행 상태를 `script` 로 두고 멈춘다. 시작 전 대화는 `/data/jobs/_intake/<영상id>/chat.json` 에 있다가 작업이 시작되면 그 작업의 `chat.json` 으로 옮겨진다. 실측 약 5초.

- 대본이 이미 있는 구간을 다시 요청하면 다시 돌리지 않고 그 작업으로 옮긴다.
- 10분이 넘는 구간은 서버가 한 번 더 막는다. 바로 앞 답이 같은 구간의 경고였고 사용자가 괜찮다고 해야 시작한다.

## 대본 보기(크롬 사이드 패널)

대본이 나온 뒤에는 사이드 패널(`chat_log.py`, `extension/sidepanel.*`)에서 대본을 확인한다. 대본을 고치는 대화·입력칸은 없고, API 를 통해 대본 확인 단계(`until=translate`)에서 멈춘 작업은 **이어서** 버튼으로 마저 만들 수 있다.

- 위에는 대본(줄 번호, 시각, 원문, 한국어 대사, 음절 수/알맞은 음절 수)이 나온다. 줄을 누르면 원본 영상(또는 열려 있는 더빙 영상)이 그 위치로 간다.
- 대본 확인 대기(`script`)나 취소·오류로 멈춘 작업은 **이어서** 버튼(대본 전에는 가운데 마이크)을 누르면 끝난 단계는 건너뛰고 남은 단계만 이어서 만든다.
- 다른 영상으로 옮기면 사이드 패널이 그 영상의 시작 화면(또는 진행 중·대본 대기 중인 작업)으로 전환된다.

## 특정 단계부터 다시 돌리기

화면 대신 직접 부를 때.

`body.json` 을 **UTF-8** 로 저장한다(명령줄에 한글을 바로 넣으면 창 인코딩에 따라 깨져 400 이 난다).

```json
{"url": "https://www.youtube.com/watch?v=<id>", "start": 14, "end": 44, "lipsync": true,
 "from": "translate"}
```

```
curl -X POST http://127.0.0.1:8765/api/jobs -H "X-Dubapp: 1" -H "Content-Type: application/json" --data-binary @body.json
```

- `"until": "translate"` 를 주면 번역까지 하고 대본 확인 대기(`script`)로 멈춘다(대화창이 쓰는 방식). 이어서 만들려면 `POST /api/jobs/<id>/render` `{"lipsync": true}`.
- 번역 단계를 다시 하면 LLM 에 늘 새로 묻는다(저장해 둔 답을 쓰지 않음).
- 결과 영상 주소(`/media/...`, `/play/...`)에는 서버를 켤 때마다 바뀌는 `?t=` 값이 붙는다. 다른 사이트가 더빙 기록을 떠보지 못하게 하려는 것으로, 서버를 다시 켰으면 더빙 버튼에서 결과를 다시 연다.

## 환경변수

바꿀 값은 저장소 루트의 `.env` 에 적는다. '이미지가 정함'은 Dockerfile 이 넣어 둔 값이다.

| 이름 | 기본값 |
|---|---|
| `DUB_PORT`(`.env`) | 8765. 호스트 쪽 포트(컨테이너 안 `DUBAPP_PORT` 는 8765 고정). 바꾸면 크롬 확장 설정 화면(`options.html`)에서 저장·허용하면 선택 호스트 권한(`optional_host_permissions`)을 동적으로 요청한다 |
| `ANTHROPIC_API_KEY`(`.env`) | 없음. Claude API 키(번역·대화 에이전트가 씀, 꼭 넣을 것) |
| `DUBAPP_CLAUDE_MODEL` | `claude-haiku-5-5`(번역, 추론 끔) |
| `DUBAPP_CLAUDE_AGENT_MODEL` | `claude-sonnet-5-5`(시작 전 대화 에이전트) |
| `DUBAPP_CLAUDE_AGENT_EFFORT` | `medium`(Claude API 의 `output_config.effort`: low·medium·high·xhigh·max) |
| `DUBAPP_JOBS_DIR` | `/data/jobs`(이미지가 정함, 볼륨 `jobs`) |
| `DUBAPP_MODELS_DIR` | `/data/cache/models`(이미지가 정함, 볼륨 `cache`) |
| `DUB_FETCH_MODELS`(`.env`) | `lipsync`(기본 약 5.5GB) / `all`(약 19GB 추가 프리페치) / `none` |
| `DUBAPP_GPU_BUSY_MIB` | 5000 (다른 작업이 GPU 를 이보다 많이 쓰면 시작하지 않음) |
| `DUBAPP_LATENTSYNC_DIR` | `/opt/LatentSync`(이미지가 정함, 가중치는 볼륨 `latentsync`) |
| `DUBAPP_YTDLP` | PATH 의 `yt-dlp`(conda 환경 dub) |
| `DUBAPP_LATENTSYNC_PY` | `/usr/local/bin/latentsync-python`(conda 환경 latentsync 로 실행, 이미지가 정함) |
| `DUBAPP_LATENTSYNC_RUNNER`, `DUBAPP_LATENTSYNC_PREP` | `pipeline/lipsync/` 의 실행 도구 |
| `DUBAPP_FRONT_PY` | `/usr/local/bin/front-python`(conda 환경 front 로 실행, 이미지가 정함): 분리·받아쓰기 |
| `DUBAPP_SEPARATOR_MODELS` | `/data/cache/audio-separator`(이미지가 정함, RoFormer 모델 파일 약 0.9GB) |
| `DUBAPP_MOSS_PY` | `/usr/local/bin/moss-python`(conda 환경 moss 로 실행, 이미지가 정함) |
| `DUBAPP_MOSS_MODEL`, `DUBAPP_MOSS_CODEC` | `OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5`, `OpenMOSS-Team/MOSS-Audio-Tokenizer-v2`(HF 이름이면 처음 쓸 때 받음, 폴더 경로도 됨) |
| `DUBAPP_TTS_REF_STRATEGY`, `DUBAPP_TTS_TEMPERATURE`, `TOP_P`, `TOP_K`, `REPETITION_PENALTY` | `speaker_first`, `1.4`, `0.8`, `25`, `1.0`(MOSS-TTS 참고 전략·샘플링) |
| `DUBAPP_MIX_*` | `BGM_VOLUME=0.85`, `VOCAL_VOLUME=1.15`, `DUCK_BGM=true` 등 (`pipeline/mix.py` `RemixOptions.from_env`) |
| `DUBAPP_MOSS_REVISION`, `DUBAPP_MOSS_CODEC_REVISION`, `DUBAPP_VAE_REVISION`, `DUBAPP_EMBED_REVISION`, `DUBAPP_LATENTSYNC_REVISION` | 없음(선택형 HF 커밋 SHA 고정, 프리페치·런타임 모두 반영) |

## 한계

- GPU 가 하나라 작업은 차례로 돈다. 다른 GPU 작업(학습 등)이 돌고 있으면 시작하지 않고 알려 준다.
- 화자 구분이 없다(전사 단계가 모든 문장을 SPEAKER_00 으로 둠). 목소리 합성은 기본 `speaker_first` 전략으로 화자별 최적 발화 구간(≤10초)을 대표 참고 음성으로 써 음색을 통일한다(`DUBAPP_TTS_REF_STRATEGY=segment_first` 로 문장별 참고 전환 가능).
- 립싱크 결과는 25fps 로 다시 인코딩된다. 얼굴이 안 잡힌 프레임은 원본 그대로 둔다.
- 영상에 박힌 영어 자막(번인 자막)은 그대로 남는다.
