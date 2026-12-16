# 더빙 서버 (server/): 유튜브·쇼츠 화면의 한국어 더빙

유튜브 영상, 유튜브 쇼츠 오른쪽 아래 **한국어 더빙** 버튼을 누르면 크롬 오른쪽에 사이드 패널(더빙 창)이 열린다. 패널에서 구간(영상 전체/일부분)·입모양을 고르고 마이크를 누르면 끝까지 더빙하며(진행 중 취소 가능), 번역이 나오면 대본을 바로 볼 수 있고 다 되면 결과 화면(`/play/…`)이 새 탭으로 열린다.

서버는 도커 컨테이너로 띄운다([docker/README.md](../docker/README.md)). 크롬 확장은 같은 PC 의 `http://127.0.0.1:8765` 를 부른다.
시연판에서는 `compose.tailscale.yaml` 로 켜면 같은 Tailscale 계정의 노트북도 이 서버의 Tailscale 이름(`http://<이름>.<tailnet>.ts.net:8765`)으로 부를 수 있다.
보낸 기기·Host 검사는 `access.py`(이 PC, 도커 망)와 `remote.py`(Tailscale 계정, LocalAPI)가 한다. `/extension.zip` 은 그 주소가 들어간 확장을 내려 준다.

```
크롬 확장(버튼·사이드 패널·결과 새 탭)
   └─ http://127.0.0.1:8765  (docker compose 의 dub 서비스, 비-root dubapp)
        서버(server.py, 작업은 한 번에 하나씩, 결과 화면 /play/…, WebVTT 자막 /media/.../subs.vtt)
        └─ worker.py  작업 하나(단계를 순서대로 실행)
             받기(yt-dlp) → 분리(RoFormer + dubsel 용 htdemucs) → 받아쓰기(WhisperX, 칸 정보) → 번역(Claude)
             → 덩어리 나누기(dubsel: Gemini·CometKiwi, 실패하면 건너뜀) → 목소리(MOSS-TTS 4B)
             → 길이·소리 섞기(CPU) → 입모양(VidDub 2스텝) → 마무리
```

섞기(`pipeline/mix.py`)와 번역(`pipeline/translate/`)은 `dub` 환경에서 직접 부른다. 분리(`pipeline/separate.py`)·받아쓰기(`pipeline/transcribe.py`)는 `front` 환경(`DUBAPP_FRONT_PY`), 덩어리 나누기(`pipeline/dubsel/dubsel_service/integration/run_dubsel.py`)는 `dubsel` 환경(`DUBAPP_DUBSEL_PY`), 목소리 합성(`pipeline/tts.py`)은 `moss` 환경(`DUBAPP_MOSS_PY`), 립싱크(VidDub 의 `scripts/infer_shots.py`)는 `viddub` 환경(`DUBAPP_VIDDUB_PY`) 파이썬으로 각각 서브프로세스 실행한다.

## 구조

LLM 은 번역(Claude)과 dubsel 의 길이 맞춰 바꿔 쓰기(Gemini)에 쓴다. 번역은 정해진 순서로 2\~4번 부르는 **LLM 단계**이고, 도구를 스스로 고르는 에이전트는 없다. 번역단이 대본 전체를 한 번에 옮기고, 독립 검사자 둘(CED → CETC)이 모두 치명적 오류라고 본 줄만 번역자가 고친다. 사용자는 대본을 보기만 한다.

번역은 Claude API(`.env` 의 `ANTHROPIC_API_KEY`, 없으면 'API 키가 없습니다'를 띄운다), dubsel 은 Gemini API(`GEMINI_API_KEY`)와 CometKiwi(`HF_TOKEN`)를 쓴다. dubsel 쪽 키가 없으면 그 단계만 건너뛴다.

| | 모델 |
|---|---|
| LLM 단계(번역) | `claude-haiku-5-5`, 추론(thinking) 끔(수업 조건상 추론형 모델 금지) |
| dubsel 바꿔 쓰기(C2) | `gemini-3.1-flash-lite`(dubsel 설정 `pipeline/dubsel/dubsel_service/integration/config/service.yaml`) |

**LLM 단계**(정해진 순서로 묻기, 프롬프트는 `pipeline/translate/prompts/` 의 txt)

| 단계 | 하는 일 | 파일 |
|---|---|---|
| 번역 | ① 번역단: 대본 전체를 한 번에(긴 대본은 50문장·6000자 단위 구간으로 나눔, 맥락 분석 → 줄마다 앞뒤 단서 → 관용구·속어 탐지 → 자기 점검 → 번역, 줄마다 목표 음절 수에 가깝게) ② CED: 치명적 오류가 있는 줄 찾기(없으면 여기서 끝) ③ CETC: 그 줄의 오류 유형 확인(NOT 이면 안 고침) ④ 수정: ②와 ③이 모두 오류라고 본 줄만. 앞단(전사)이 넘긴 언어(`ASR_LANGUAGE`, 서버 기본 영어)를 따르고, 값이 없을 때만 원문 글자로 영어·중국어를 판단 | `pipeline/translate/translator.py` |

**그 밖**

| 부분 | 기법 | 파일 |
|---|---|---|
| 작업 실행 | 단계를 순서대로 실행, 끝난 단계는 `state.json` 으로 건너뜀 | `worker.py` |
| 대본 보기 | 번역된 대본 보기(LLM 없음) | `chat_log.py` |
| 웹 화면 | 결과 재생 화면과 더빙 목록(HTML·CSS) | `pages.py` |

- **LLM**: Claude API(Anthropic SDK). 번역 모델은 `DUBAPP_CLAUDE_MODEL` 로 바꾼다. 번역은 답 글에서 마지막 JSON 배열을 읽는다.
- **이어 하기**: 작업은 멈추지 않고 끝까지 돈다. 실패하거나 취소한 작업을 다시 시작하면 처음부터 돌되 끝난 단계는 `state.json` 의 `done` 으로 건너뛴다.
- **입모양(VidDub 2스텝)**: 원본을 25fps 로 바꾸고, 배경음을 뺀 더빙 목소리로 VidDub 환경의 `scripts/infer_shots.py` 를 띄운다. 화면이 바뀌는 곳에서 장면을 나눠 장면마다 얼굴을 추적한다. 다시 그릴 범위(마스크)는 VidDub 학습 때처럼 81프레임마다 새로 잡아 옷과 배경으로 번지지 않게 하고, 원본 턱과 생성한 턱을 모두 감싼 바깥에서 두 화면의 차이가 가장 작은 길을 따라 잘라 붙인다. 얼굴이 잡히지 않은 프레임은 원본 그대로 둔다. 공개 모델의 스텝 수는 2로 고정이다.
- **분리·받아쓰기(앞단 환경)**: `pipeline/separate.py`(Mel-Band RoFormer, audio-separator)와 `pipeline/transcribe.py`(WhisperX large-v3-turbo float16, 이어서 wav2vec2 낱말 정렬)를 앞단 환경 파이썬(`DUBAPP_FRONT_PY`, torch 2.8)으로 띄운다. 받아쓰기는 분리 전 원본 소리로 한다(공식 자막 기준 측정을 원본 소리로 했음). 정렬된 문장 시각으로 줄마다 허용 시간(원래 길이 + 다음 줄까지 쉼의 절반, 최대 0.6초)과 목표 음절 수(x 4.9)를 정하고, 분리한 목소리에서 품질 점수(말소리 비율·음량·길이·SNR)가 가장 높은 문장(10초 이하)을 참고 목소리로 자른다.
- **목소리(MOSS-TTS 4B)**: `pipeline/tts.py` 를 MOSS 환경 파이썬으로 띄운다. 12GB 카드에 언어 모델(bf16 약 7.8GiB)과 소리 코덱을 같이 올리지 않도록 세 번에 나눈다(코덱으로 화자 대표 참고 음성 코드 만들기 → 언어 모델로 대사 생성 → 코덱으로 소리 복원). 기본 참고 전략은 `speaker_first`(화자별 최적 발화 구간 ≤10초로 음색 통일, SHA-256 중복 인코딩 방지)이며 `segment_first` 도 지원한다. 줄 길이는 허용 시간(`allowed_duration_sec`)을 자연 발화 가드와 함께 토큰(초 x 12.5)으로 준다. 생성 캐시(`work/s4_moss/`)는 원본·모델 지문이 바뀌면 통째로 비우고, 세 번 다 빈 소리가 나온 줄은 짧은 무음으로 채운다.

## 처음 한 번

1. **서버**: 도커로 띄운다. `.env` 에 키(Claude 는 꼭, Gemini·Hugging Face 는 dubsel 용)를 넣고 `docker compose up -d`(자세한 순서는 [루트 README](../README.md) 의 "실행").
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
- 분리·받아쓰기도 그래픽카드를 짧게 쓰며, 목소리(MOSS-TTS)·입모양(VidDub) 단계가 GPU 를 주로 사용한다.
- 끝나면 새 탭 열기는 영상 탭이나 더빙 창이 그 작업을 보고 있으면 바로, 그사이 다른 영상으로 넘어갔거나 더빙 창을 닫았으면 확장의 서비스 워커가 30초마다 확인해서 연다(최대 12시간 지켜봄). 크롬 정책상 처음 보는 사이트의 소리 있는 자동 재생은 막힐 수 있어서, 탭이 열린 뒤 재생 버튼을 한 번 눌러야 할 수 있다.
- 결과 주소의 `?t=` 값은 서버를 켤 때마다 바뀐다. 서버를 다시 켰으면 열려 있던 결과 탭은 막히므로 더빙 목록(`/`)이나 더빙 창에서 다시 연다.

## 작업 폴더

도커 볼륨 `jobs` 의 `/data/jobs/<영상id>_<시작초>-<끝초|end>/`(꺼낼 때는 `docker compose cp`)

영상 id 는 유튜브(일반·쇼츠) 11자 id. id 에 `_` 가 들어갈 수 있어서 작업 id 에서 영상 id 를 얻을 때는 앞에서 자르지 않고 뒤의 `_<시작>-<끝>` 을 뗀다.

| 파일 | 내용 |
|---|---|
| `job.json` | 주소·영상 id·구간(`start`, `end`)·생성 시각 |
| `state.json` | 단계별 결과 경로와 끝난 단계 목록 |
| `progress.json`, `progress_ls.json` | 진행 상황(립싱크 끔/켬 따로) |
| `log.txt` | 전체 로그 |
| `.lock`, `owner.json` | 지금 이 폴더를 쓰는 실행기(프로세스 번호·생성 시각·립싱크 여부). 서버를 다시 켜도 돌던 작업을 알아보고, 취소할 때 엉뚱한 프로세스를 끄지 않게 한다 |
| `work/manifest_<단계>.json` | 문장별 원문·대사(`translated_ko`)·검사단 기록(`cetc`, `translation_before_revision`, `asr_suspect`)·합성 길이 |
| `work/s3_translate/log.json` | 번역단·검사단에 보낸 프롬프트와 받은 답 전문, 검사 판정(CED·CETC), 토큰·비용 |
| `work/s3b_dubsel/` | dubsel 에 넘긴 파일(01·refs·04)과 dubsel 결과(`dubsel/05_script_final.json`), 실행 기록(`runs/`) |
| `work/manifest_translate_seg.json` | dubsel 을 넣기 전 원래(줄 단위) 번역 대본. dubsel 이 실패하면 이 대본으로 목소리를 만든다 |
| `work/s5_post_mix/` | 섞기 결과와 배경음을 뺀 더빙 목소리(`dub_vocals.wav`) |
| `work/s6_lipsync/` | 입모양용 더빙 목소리(`dub_vocals.wav`), 합성한 영상(`lipsync_raw.mp4`), 장면별 기록(`lipsync_raw.shots.json`) |
| `work/s1_preprocess/roformer/` | 분리한 목소리(`vocals.wav`)와 배경음(`no_vocals.wav`) |
| `work/s1_preprocess/htdemucs/` | dubsel 이 읽는 목소리(`vocals.wav`) |
| `work/s2_asr/` | 받아쓰기 결과(`asr.json`: 줄 목록·참고 목소리, `whisperx.json`: 낱말 시각까지 든 정렬 결과, `01_asr_slot.json`: dubsel 칸 정보) |
| `work/s4_moss/` | MOSS-TTS 참고 음성(`vocals_48k.wav`, `ref_global_48k.wav`, `ref_sha_*.pt`, `ref_meta.json`, `ref_*.pt`), 생성 캐시(`gen_*.pt`), 원본 지문(`source.json`) |
| `work/s4_tts/` | 합성한 줄 소리(`seg_*_raw.wav`), `result.json`(줄마다 생성 파일·대사·길이·참고 방식) |
| `result.mp4`, `result_ls.mp4` | 결과(립싱크 끔/켬) |

받은 원본 영상은 `/data/jobs/_src/<영상id>/` 에 한 번만 받아 두고 구간은 이 PC에서 자른다. 화질은 짧은 변 1080 까지 h264 를 고른다(가로 영상 1920x1080, 쇼츠 1080x1920). yt-dlp 의 구간 받기(`--download-sections`)는 영상 쪽이 HTTP 400 으로 끊겨 소리만 남는 일이 있어서 쓰지 않는다.

## 대본 보기(크롬 사이드 패널)

대본이 나온 뒤에는 사이드 패널(`chat_log.py`, `extension/sidepanel.*`)에서 대본을 볼 수 있다(더빙은 멈추지 않고 이어짐). 대본을 고치는 대화·입력칸은 없다.

- 위에는 대본(줄 번호, 시각, 원문, 한국어 대사, 음절 수/알맞은 음절 수)이 나온다. 줄을 누르면 원본 영상(또는 열려 있는 더빙 영상)이 그 위치로 간다.
- 취소·오류로 멈춘 작업은 **이어서** 버튼(대본 전에는 가운데 마이크)을 누르면 끝난 단계는 건너뛰고 남은 단계만 이어서 만든다.
- 다른 영상으로 옮기면 사이드 패널이 그 영상의 시작 화면(또는 진행 중인 작업)으로 전환된다.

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

- 번역 단계를 다시 하면 LLM 에 늘 새로 묻는다(저장해 둔 답을 쓰지 않음).
- 결과 영상 주소(`/media/...`, `/play/...`)에는 서버를 켤 때마다 바뀌는 `?t=` 값이 붙는다. 다른 사이트가 더빙 기록을 떠보지 못하게 하려는 것으로, 서버를 다시 켰으면 더빙 버튼에서 결과를 다시 연다.

## 환경변수

바꿀 값은 저장소 루트의 `.env` 에 적는다. '이미지가 정함'은 Dockerfile 이 넣어 둔 값이다.

| 이름 | 기본값 |
|---|---|
| `DUB_PORT`(`.env`) | 8765. 호스트 쪽 포트(컨테이너 안 `DUBAPP_PORT` 는 8765 고정). 바꾸면 크롬 확장 설정 화면(`options.html`)에서 저장·허용하면 선택 호스트 권한(`optional_host_permissions`)을 동적으로 요청한다 |
| `ANTHROPIC_API_KEY`(`.env`) | 없음. Claude API 키(번역이 씀, 꼭 넣을 것) |
| `GEMINI_API_KEY`, `HF_TOKEN`(`.env`) | 없음. dubsel 의 Gemini 키, CometKiwi 를 받을 Hugging Face 토큰(없으면 dubsel 을 건너뜀) |
| `DUBAPP_DUBSEL_TIMEOUT` | 1800(초). 넘기면 dubsel 을 끄고 원래 번역으로 진행 |
| `DUBAPP_DUBSEL_REQUIRED` | 0. 1 이면 dubsel 이 실패할 때 작업을 멈춤 |
| `DUBAPP_DUBSEL_PY` | `/usr/local/bin/dubsel-python`(conda 환경 dubsel 로 실행, 이미지가 정함) |
| `DUBAPP_HEALTH_MIN_FREE_MB` | 2048. 작업 폴더 남은 공간이 이보다 적으면 `/api/health` 가 503(unhealthy). 실행 루프가 멈췄거나 작업 폴더를 쓸 수 없을 때도 503 |
| `DUBAPP_CLAUDE_MODEL` | `claude-haiku-5-5`(번역, 추론 끔) |
| `DUBAPP_JOBS_DIR` | `/data/jobs`(이미지가 정함, 볼륨 `jobs`) |
| `DUBAPP_MODELS_DIR` | `/data/cache/models`(이미지가 정함, 볼륨 `cache`) |
| `DUBAPP_GPU_BUSY_MIB` | 5000 (다른 작업이 GPU 를 이보다 많이 쓰면 시작하지 않음) |
| `DUBAPP_VIDDUB_DIR` | `/opt/VidDub`(이미지가 정함) |
| `DUBAPP_VIDDUB_WEIGHTS` | `/data/cache/viddub`(이미지가 정함, 볼륨 `cache`, 약 25.5GB) |
| `DUBAPP_YTDLP` | PATH 의 `yt-dlp`(conda 환경 dub) |
| `DUBAPP_VIDDUB_PY` | `/usr/local/bin/viddub-python`(conda 환경 viddub 로 실행, 이미지가 정함) |
| `DUBAPP_FRONT_PY` | `/usr/local/bin/front-python`(conda 환경 front 로 실행, 이미지가 정함): 분리·받아쓰기 |
| `DUBAPP_SEPARATOR_MODELS` | `/data/cache/audio-separator`(이미지가 정함, RoFormer 모델 파일 약 0.9GB) |
| `DUBAPP_MOSS_PY` | `/usr/local/bin/moss-python`(conda 환경 moss 로 실행, 이미지가 정함) |
| `DUBAPP_MOSS_MODEL`, `DUBAPP_MOSS_CODEC` | `OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5`, `OpenMOSS-Team/MOSS-Audio-Tokenizer-v2`(HF 이름이면 처음 쓸 때 받음, 폴더 경로도 됨) |
| `DUBAPP_TTS_REF_STRATEGY`, `DUBAPP_TTS_TEMPERATURE`, `TOP_P`, `TOP_K`, `REPETITION_PENALTY` | `speaker_first`, `1.4`, `0.8`, `25`, `1.0`(MOSS-TTS 참고 전략·샘플링) |
| `DUBAPP_MIX_*` | `BGM_VOLUME=0.85`, `VOCAL_VOLUME=1.15`, `DUCK_BGM=true` 등 (`pipeline/mix.py` `RemixOptions.from_env`) |
| `DUBAPP_MOSS_REVISION`, `DUBAPP_MOSS_CODEC_REVISION` | 없음(선택형 HF 커밋 SHA 고정, 프리페치·런타임 모두 반영) |

## 한계

- GPU 가 하나라 작업은 차례로 돈다. 다른 GPU 작업(학습 등)이 돌고 있으면 시작하지 않고 알려 준다.
- 화자 구분이 없다(전사 단계가 모든 문장을 SPEAKER_00 으로 둠). 목소리 합성은 기본 `speaker_first` 전략으로 화자별 최적 발화 구간(≤10초)을 대표 참고 음성으로 써 음색을 통일한다(`DUBAPP_TTS_REF_STRATEGY=segment_first` 로 문장별 참고 전환 가능).
- 립싱크 결과는 25fps 로 다시 인코딩된다. 얼굴이 안 잡힌 프레임은 원본 그대로 둔다.
- 영상에 박힌 영어 자막(번인 자막)은 그대로 남는다.
