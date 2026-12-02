# dub-pipe: 영어 영상을 한국어 더빙 영상으로 (1단계 직선형)

영어 영상 하나를 넣으면 한국어 더빙 영상(`<이름>_ko.mp4`)이 나온다. 1단계는 단계를 순서대로 한 번씩만 돌린다.
검사와 재시도는 아직 없다. 화면에 한 사람만 나오는 영상을 기준으로 하고, 화자 분리는 하지 않는다.

## 1. 단계

| # | 단계 | 하는 일 | 백엔드 (`config.toml`) | 남기는 것 |
|---|---|---|---|---|
| 1 | extract | 영상 정보 읽기, 원본 소리 꺼내기 | ffmpeg | `audio/original.wav` |
| 2 | separate | 보컬과 배경음 나누기 | `roformer`(Mel-Band RoFormer) · `none` | `audio/sep/vocals.wav`, `bgm.wav` |
| 3 | asr | 받아쓰기(원본) → 단어 정렬(보컬) → 구간 나누기 | whisperX | `asr/whisperx.json` |
| 4 | face | 프레임마다 입술을 쓸 수 있는지 판정 → 구간별 mode | `insightface` · `none` | `face/frames.json` |
| 5 | context | Context Agent: 요약, 말투, 용어집, 구간별 지침 | `claude` · `none` | `context/context.json` |
| 6 | mt | 더빙 번역(길이, 입모양, 말투, 용어 반영) | `pstts` · `claude` | `mt/` |
| 7 | tts | 구간마다 한국어 음성 합성 | `edge`(임시) · `command` | `tts/S0001.wav` … |
| 8 | mix | 원래 시각에 배치, 칸보다 길면 빠르게(최대 1.35배) 후 자름, 배경음 더킹, 음량 맞춤 | numpy, ffmpeg | `mix/final_audio.wav` |
| 9 | visual | mode가 off가 아닌 구간만 립싱크 후 원본과 이어 붙임 | `none` · `command` | `visual/visual.mp4` |
| 10 | mux | 영상과 소리 합치기 | ffmpeg | `<이름>_ko.mp4` |

모든 단계는 `work/<이름>/manifest.json` 하나를 읽고 쓴다. 단계가 끝날 때마다 저장하므로 멈춘 뒤 다시 돌리면 이어서 한다.
구간별 결과는 `work/<이름>/segments.csv` 에서 엑셀로 볼 수 있다(원문, 번역, mode, 합성 길이, 배속, 잘림 여부).

### 구간별 mode (4단계)

프레임을 초당 5장 뽑아 가장 큰 얼굴을 본다. 검출 점수 0.5 이상, 좌우 각도 30° 이하, 위아래 각도 20° 이하,
얼굴 높이 128px 이상이면 통과다. 0.2초 이하의 실패는 통과로 메우고, 0.5초보다 짧은 통과는 버린다.
구간 안에서 통과한 시간의 비율이 0.8 이상이면 `full`, 0.2 이상이면 `partial`, 그보다 작으면 `off` 이다.

- MT: off 면 입모양 조건을 끈다(ps-tts 의 `lip` 칸).
- Visual: full 은 구간 전체, partial 은 통과한 시간만 립싱크한다.

## 2. 설치 (Docker)

1. Docker 와 NVIDIA Container Toolkit(Docker Desktop 은 WSL2 GPU 지원)을 준비한다.
2. `docker compose build`. 이미지에 Python 3.11, ffmpeg, torch 2.8(CUDA 12.8), whisperX, InsightFace,
   onnxruntime-gpu, Claude Code CLI 가 들어간다.
   GPU 가 없으면 `docker build --build-arg DEVICE=cpu -t dubpipe .` 로 만들고 `compose.yaml` 의 `gpus: all` 을 지운다.
3. Context Agent 와 `claude` 번역 백엔드는 컨테이너 안의 `claude` 명령을 쓴다. 호스트에서 `claude setup-token` 으로
   토큰을 받아 이 폴더의 `.env` 에 `CLAUDE_CODE_OAUTH_TOKEN=...` 로 적는다(API 키면 `ANTHROPIC_API_KEY=...`).
4. `[mt] backend = "pstts"` 면 ps-tts 를 컨테이너 안에서 실행할 수 있어야 한다(`pstts_dir` 마운트,
   그 안의 리눅스 가상환경 `.venv/bin/python` 또는 `[mt] pstts_python`). 아직 못 쓰면 `backend = "claude"` 로 바꾼다.

처음 실행할 때 모델을 받는다: 분리 모델(`models/separator`, 이 폴더), whisperX 와 정렬 모델(볼륨 `cache`),
InsightFace `buffalo_l`(볼륨 `insightface`). 볼륨에 남으므로 다음 실행부터는 받지 않는다.

## 3. 실행

`compose.yaml` 이 이 폴더를 컨테이너의 `/app` 에 붙인다. 영상은 `videos/` 에 두고, 결과는 `work/<이름>/` 에 생긴다.
코드와 `config.toml` 을 고치면 다시 빌드하지 않아도 바로 반영된다.

```
docker compose run --rm dub videos/talk.mp4
docker compose run --rm dub videos/talk.mp4 --to mt          번역까지만 하고 segments.csv 확인
docker compose run --rm dub videos/talk.mp4 --from tts       설정을 바꾼 뒤 합성부터 다시(뒤 단계도 모두 다시)
docker compose run --rm dub videos/talk.mp4 --device cpu     GPU 없이
docker compose run --rm dub videos/talk.mp4 --config my.toml --work work/talk2 --output work/talk2/talk_ko.mp4
```

컨테이너 밖에서 직접 돌릴 때는 `python main.py videos/talk.mp4` 이다(의존성은 `Dockerfile` 참고).

## 4. Context Agent

번역 전에 영상 전체 전사를 읽고 번역 메모리를 만든다. 결과는 `context/context.json` 에 남는다.

1. **읽기**(LLM, 도구 없음): 요약(영·한), 상황 한 문장, 영상 전체에 쓸 말투 하나, 용어 후보, 구간별 지침(관용구, 말장난, 숫자 등).
   한국어 표기가 확실하지 않은 용어에는 `check` 표시를 단다.
2. **표기 확인**(LLM + WebSearch): `check` 표시가 붙은 용어만(최대 30개) 웹 검색으로 한국에서 쓰는 표기를 확인한다.
   실패하면 1의 표기를 그대로 쓴다. `[context] verify_terms = false` 로 끌 수 있다.
3. **규칙 검사**(코드): 전사에 없는 용어와 없는 구간 id 를 버린다. 같은 영어에 표기가 둘이면 확인된 쪽을 남긴다.
   다시 묻지 않는다.

MT 는 구간마다 말투, 상황, 앞 구간 원문, 그 구간에 나오는 용어만 추린 용어집, 지침을 받는다.

## 5. 다른 모듈 붙이기

외부 프로그램은 `command` 백엔드로 붙인다. 명령은 칸마다 나눠 적고(TOML 배열), 칸 안의 `{자리표시}` 를 바꿔 넣는다.
명령이 0 이 아닌 값으로 끝나면 TTS 는 멈추고, 립싱크는 그 창만 원본 영상을 쓴다.

**TTS (`[tts] backend = "command"`)**: 구간마다 한 번 부른다.

| 자리표시 | 값 |
|---|---|
| `{id}` | 구간 id (S0001) |
| `{text}`, `{text_file}` | 한국어 대사, 그 대사를 담은 UTF-8 파일 |
| `{seconds}` | 이 대사가 써도 되는 길이(초, 뒤 무음 일부 포함) |
| `{ref_wav}`, `{ref_text}`, `{ref_text_file}` | 원화자 참조 음성(분리한 보컬에서 3~10초)과 그 영어 원문 |
| `{out_wav}` | 명령이 써야 할 wav 경로(표본율·채널 자유) |

**립싱크 (`[visual] backend = "command"`)**: 립싱크할 창마다 한 번 부른다.
`{video}`(그 창의 영상, 소리 없음), `{audio}`(그 창의 한국어 대사만, 16 kHz 모노), `{out}`(결과 mp4), `{start}`, `{end}`.
결과는 원본과 같은 fps·크기로 다시 인코딩해 원본 조각과 프레임 단위로 잇는다.
`config.toml` 의 LatentSync 예시 인자는 확인하지 않았다. 쓰는 판의 README 에 맞게 고친다.

## 6. 1단계에서 하지 않는 것

- 검사와 재시도: 합성 길이가 칸보다 길면 1.35배까지 빠르게 하고, 그래도 길면 끝을 자른다(`segments.csv` 의 `fit`).
  발음, 목소리, SyncNet 검사도 없다.
- 화자 분리: 한 사람만 나온다고 본다. 얼굴도 가장 큰 얼굴 하나만 본다.
- 목소리 복제: 기본 TTS(edge-tts)는 정해진 목소리 하나다. 범규 님 TTS 를 `command` 로 붙이면 바뀐다.
- 립싱크: 기본은 꺼져 있다(원본 영상).

## 7. 시험

```
docker compose run --rm --entrypoint python dub -m pytest -q
```

시간 계산(단어 시각 메우기, 구간 나누기, 입술 구간, 더킹), 설정 검사, ps-tts CSV 주고받기, Context Agent 규칙 검사를 본다.
