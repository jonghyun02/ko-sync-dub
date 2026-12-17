# 발화 타이밍과 입모양까지 맞추는 한국어 더빙 시스템

> **철회된 브랜치(2026-12-17): `feat/two-speaker` 는 쓰지 않는다.** 이 브랜치(시연판 + pyannote 2인 화자 + Nemotron 화자 분리 합침)는 철회했고, 도커 서버는 `main` 기준(시연판 `demo/tailscale`)으로 돌린다. 아래 내용은 기록으로만 남긴다.

영어 영상을 원본의 발화 길이와 쉼에 맞춘 한국어 대본으로 옮기고, 원래 화자의 목소리로 합성한 뒤 입모양까지 맞춘다. 사용자는 유튜브(일반·쇼츠)를 보다가 크롬 사이드 패널에서 구간(영상 전체/일부분)·입모양 여부를 고르고 마이크를 눌러 더빙을 시작한다. 번역이 끝나면 대본을 바로 볼 수 있고, 다 만들어지면 영상 위 덮어 재생·새 탭·한국어 자막으로 본다. 줄 길이는 번역 단계가 목표 음절 수로 먼저 맞추고, `dubsel` 단계가 원본 쉼 자리에 맞춰 덩어리로 나눠 한 번 더 맞춘다.

> **시연판(`demo/tailscale`)**: 제출판(`main`)에 Tailscale 로 노트북에서 접속하는 기능만 더한 브랜치다. 켜는 법은 [docker/README.md](docker/README.md) 의 "노트북에서 쓰기".

![구조도](docs/pipeline.png)

> **`main-nemon` 가지: 화자 분리 판.** 받아쓰기 전에 NVIDIA Nemotron 3 Diarization 으로 화자를 나눠(영어 영상, 최대 2명),
> 줄마다 화자를 붙이고 화자마다 그 사람 목소리로 합성한다. 아래 "화자 분리" 절 참고. `DUBAPP_DIARIZE=0` 이면 main 과 같은 한 사람 동작.

## 흐름

1. **시작 설정(사이드 패널)**: 사이드 패널(`extension/sidepanel.js`)에서 구간(전체·일부분 시작/끝)과 입모양 여부를 고르고 마이크를 눌러 바로 시작한다(진행 중 취소 가능).
2. **받기·분리·전사**(`pipeline/media.py`, `separate.py`, `transcribe.py`): yt-dlp 로 받고, Mel-Band RoFormer 로 목소리와 배경음을 나누고(dubsel 이 읽을 목소리는 dubsel 설정값에 맞춰 htdemucs 로 따로 뽑는다), WhisperX large-v3-turbo 받아쓰기와 낱말 단위 정렬로 영어 문장과 그 시각을 얻는다. 목소리는 MOSS-TTS 의 참고 음성에, 배경음은 섞기에 쓴다.
3. **번역**(`pipeline/translate/`): 번역단 + 검사단. 번역단이 대본 전체를 한 번에 옮기고(맥락 분석 → 줄마다 앞뒤 단서 → 관용구·속어 탐지 → 자기 점검 → 번역, 원본 구간 길이로 정한 줄마다 목표 음절 수에 가깝게), 독립 검사자 둘(CED: 치명적 오류가 있는 줄 찾기 → CETC: 오류 유형 확인)이 모두 오류라고 본 줄만 고친다. Claude Haiku 5.5 를 추론 없이 부르고, 영상 하나에 2\~4번 묻는다(50문장·6000자를 넘는 긴 대본은 구간을 나눠 구간마다 2\~4번). 자세한 내용과 측정은 [pipeline/translate/README.md](pipeline/translate/README.md).
   - **발화 덩어리 나누기(dubsel, `pipeline/dubsel_bridge.py`, `pipeline/dubsel/`)**: 번역과 TTS 사이에서 번역 대본을 원본 쉼 자리에 맞춰 덩어리로 나누고 덩어리마다 시작 시점·목표 길이를 정한다(실행기 단계 `dubsel`, conda 환경 `dubsel`, Gemini·CometKiwi). 받아쓰기 직후에는 칸 정보 `s2_asr/01_asr_slot.json`(문장마다 말한 시간·쉼 자리·한국어 음절 수 범위)도 만든다. dubsel 이 실패하거나(키 없음, Gemini·CometKiwi 오류) 30분 안에 끝나지 않으면 작업을 멈추지 않고 원래 줄 단위 번역으로 목소리를 만들며, 사이드 패널에 경고를 띄운다. 자세한 내용은 [pipeline/dubsel/README.md](pipeline/dubsel/README.md).
4. **대본 보기**(`server/chat_log.py`): 번역이 끝나면 만드는 동안에도 사이드 패널에 대본이 표시된다(줄을 누르면 해당 위치로 이동). 보기만 하며, 더빙은 멈추지 않고 이어진다.
5. **목소리**(`pipeline/tts.py`): MOSS-TTS 4B 로 원래 화자 목소리를 복제해 dubsel 이 나눈 덩어리 대본을 합성한다. 줄마다 허용 길이를 합성 길이로 준다.
6. **섞기**(`pipeline/mix.py`): 48kHz 타임라인 배치·비대칭 헤드룸 정렬·라우드니스 정규화·배경음 사이드체인 더킹으로 섞는다.
7. **립싱크**(`pipeline/lipsync/`): VidDub 2스텝. 장면마다 나눠 그 장면 안의 얼굴 움직임만으로 마스크를 잡고, 배경음을 뺀 더빙 목소리로 입모양을 만든 뒤 턱선 바깥을 따라 잘라 붙인다. 얼굴이 잡히지 않은 프레임은 원본 그대로 둔다.

전 과정은 작업 실행기(`server/worker.py`)가 단계를 순서대로 돌린다. 멈추지 않고 끝까지 진행하고, 실패하거나 취소한 작업을 다시 시작하면 끝난 단계는 건너뛴다.

번역 단계는 Claude API 를 쓴다(`.env` 의 `ANTHROPIC_API_KEY`, 모델 `claude-haiku-5-5`). 키가 없으면 'API 키가 없습니다'를 띄운다. dubsel 단계는 `.env` 의 `GEMINI_API_KEY` 와 `HF_TOKEN`(CometKiwi 모델 약관 동의 후 받기, 컨테이너를 켤 때 미리 받음)을 쓴다. `GEMINI_API_KEY` 가 없거나, `HF_TOKEN` 이 없어 CometKiwi 를 받지 못했거나, dubsel 이 실패·시간 초과(기본 30분)되면 원래 번역으로 목소리를 만들고 사이드 패널에 경고를 띄운다. 자세한 구조는 [server/README.md](server/README.md) 의 "구조".

## 폴더

| 폴더 | 내용 |
|---|---|
| `extension/` | 크롬 확장(0.7.0): 영상 위 더빙 버튼, 사이드 패널(구간·입모양 선택, 마이크 시작·취소, 대본 보기, 영상 위·새 탭·자막) |
| `server/` | 더빙 서버(`server.py`)와 작업 실행기(`worker.py`) |
| `pipeline/` | 더빙 단계: 받기, 분리(RoFormer), 전사(WhisperX), 번역, `dubsel` 브리지, 목소리(MOSS-TTS), 섞기 |
| `pipeline/translate/` | 번역단 + 검사단(`translator.py`), 프롬프트(영어·중국어) |
| `pipeline/dubsel/` | 번역 → TTS 사이 발화 덩어리 분할 모듈과 계약 검사기 |
| `pipeline/lipsync/` | VidDub 에 더하는 장면별 합성 패치(`viddub/`) |
| `docker/`, `Dockerfile`, `compose.yaml` | 실행 환경(conda 환경 여섯: dub, front, dubsel, moss, viddub, diar) |
| `docs/` | 구조도(`pipeline.puml`, `pipeline.png`) |

## 실행

준비물: NVIDIA 그래픽카드(입모양까지 하려면 VidDub 안내 기준 16\~20GB 이상, 입모양을 끄면 12GB 이상 권장), Docker Desktop(윈도는 WSL 2 기반), 디스크 약 75GB, 그리고 키 세 개:

| `.env` 이름 | 쓰는 곳 | 없으면 |
|---|---|---|
| `ANTHROPIC_API_KEY` | 번역(Claude Haiku 5.5) | 작업이 멈춤(꼭 필요) |
| `GEMINI_API_KEY` | dubsel 의 길이 맞춰 바꿔 쓰기 | dubsel 을 건너뛰고 원래 번역으로 더빙 |
| `HF_TOKEN` | dubsel 의 의미 검사 모델 [CometKiwi](https://huggingface.co/Unbabel/wmt22-cometkiwi-da)를 받을 때(그 페이지에서 약관 동의한 계정의 토큰) | 모델을 아직 받지 않았으면 dubsel 이 실패해 원래 번역으로 더빙(한 번 받아 두면 없어도 됨) |

### 처음 한 번 (이 순서대로 입력)

```powershell
# 1. 저장소 받기
git clone https://github.com/jonghyun02/ko-sync-dub.git
cd ko-sync-dub

# 2. 그래픽카드가 도커에서 보이는지 확인(표에 그래픽카드 이름이 나오면 됨)
docker run --rm --gpus all ubuntu nvidia-smi

# 3. 설정 파일 만들기 → 메모장에서 ANTHROPIC_API_KEY=, GEMINI_API_KEY=, HF_TOKEN= 뒤에 키를 적고 저장
copy .env.example .env
notepad .env

# 4. 이미지 받기(또는 직접 빌드: docker compose build, 약 30~60분)
docker compose pull

# 5. 서버 켜기(첫 실행은 모든 모델 약 45GB 이상을 받은 뒤 뜸)
docker compose up -d

# 6. 준비 확인: 로그에 '더빙 서버 준비'가 나오면 Ctrl+C 로 빠져나옴(docker compose ps 가 healthy 여도 됨)
docker compose logs -f dub
```

첫 실행은 모델을 다 받을 때까지 길게는 1시간 가까이 걸린다. 그동안 `docker compose ps` 는 `starting` 으로 보인다.

7. 크롬에서 `chrome://extensions` 를 열고 오른쪽 위 **개발자 모드**를 켠 뒤, **압축해제된 확장 프로그램을 로드합니다** 로 저장소의 `extension` 폴더를 고른다.
8. 유튜브 영상 오른쪽 아래 **한국어 더빙** 버튼을 눌러 사이드 패널을 열고, 구간·입모양을 고른 뒤 가운데 마이크를 누른다.


### 다음부터

```powershell
cd ko-sync-dub
docker compose up -d      # 켜기
docker compose down       # 끄기(결과 영상과 받은 모델은 남음)
```

유튜브 받기가 403 등으로 실패하면 yt-dlp 가 낡은 것이다. `docker compose exec dub python -m pip install -U yt-dlp` 로 올린 뒤 다시 시도한다(컨테이너를 지우면 이미지의 판으로 돌아감).

`docker compose ps` 가 `unhealthy` 면 `docker compose logs dub` 와 `curl http://127.0.0.1:8765/api/health`(`DUB_PORT` 를 바꿨으면 그 포트)의 `error` 를 본다. 작업 실행 루프가 멈췄거나, 작업 폴더 남은 공간이 2GB 보다 적거나, 작업 폴더를 확인하거나 쓸 수 없을 때 이렇게 된다.

막힐 때와 그 밖의 명령은 [docker/README.md](docker/README.md).

쓰는 법과 서버 구조는 [server/README.md](server/README.md), 확장은 [extension/README.md](extension/README.md).

### 립싱크(VidDub)

입모양을 켠 작업은 서버가 [VidDub](https://github.com/LAW1223/VidDub) 2스텝 모델로 만든다. 도커 이미지를 빌드할 때 지정 커밋을
받아 `pipeline/lipsync/viddub/ko-sync-dub.patch` 를 적용한다. 한 사람이 말하는 영상을 기준으로 하며 여러 화자의 대사를 구분하지 않는다.
[VidDub 라이선스](pipeline/lipsync/viddub/LICENSE)에 따라 개인·연구 용도로 사용한다.
제3자에게 원격으로 추론 기능을 제공하려면 별도의 서면 허가가 필요하다.

### 2인 화자(실험, 기본 꺼짐)

- 켜는 법: `.env` 에 `DUB_TWO_SPEAKER=1`(받아쓰기 뒤 [pyannote community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)로 줄마다 SPEAKER_00/01, `HF_TOKEN` 필요). 수동 표는 `DUB_SPEAKER_MAP=<json>`(`pipeline/two_speaker.py --make-template` 으로 생성).
- 끝난 작업: `pipeline/two_speaker.py --manifest <작업>/work/manifest_translate.json --vocals <분리 목소리>` 뒤 `worker.py --job-dir <작업> --from tts`(번역 다시 안 함).
- 한계: 한 줄 안 화자 전환은 나누지 않음, 화자 나누기가 틀리면 그 줄 목소리가 바뀜, 입모양은 1인 전용이라 끄고 씀.
- 아래 Nemotron 화자 분리(`DUBAPP_DIARIZE=1`, 기본 켬)가 켜져 있으면 이 기능은 건너뛴다(두 결과가 서로 덮어쓰지 않게). 이 기능을 쓰려면 `DUBAPP_DIARIZE=0`.

## 화자 분리(main-nemon)

받아쓰기 단계(`asr`) 안에서 받아쓰기 전에 돈다. 단계 이름·순서는 main 과 같다.

1. **화자 나누기**(`pipeline/diarize.py`, conda 환경 `diar`): [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)
   (Sortformer, 최대 8명, 판 `52a43267` 고정)을 모델 카드의 오프라인 설정(입력 버퍼 30.4초)으로 파일 전체에 한 번 돌린다.
   입력은 RoFormer 로 분리한 목소리(`DUBAPP_DIAR_AUDIO=raw` 면 원본). 결과 `s2_asr/diar.json`(8채널 그대로)과 채널별 확률 `diar_probs.npy`.
   PyPI 의 NeMo 3.0.0 은 이 모델을 불러오지 못해 NeMo Speech 저장소 커밋 `1c6881fb`(3.1.0 계열)을 고정해 설치한다.
2. **화자 붙이기**(`pipeline/speakers.py`, `transcribe.py --diar`): 낱말 시각과 맞춰 남길 화자를 고른다. 채널마다 '낱말이 있는 시간 중
   혼자 말한 시간'이 0.3초 이상인 채널을 많은 순서로 최대 2명(`DUBAPP_DIAR_MAX_SPEAKERS`). 낱말 없는 채널(웃음·잡음)은 빠지고,
   실제로 한 사람이면 한 명만 남는다. 낱말마다 가장 많이 겹치는 화자를 붙이고, 문장 안에서 화자가 바뀌면 그 낱말에서 줄을 나눈다
   (문장 끝의 "Yes." 같은 짧은 대답은 따로 줄이 됨). 화자가 나뉘면 줄 목표 음절 하한을 6 에서 2 로 낮춘다.
   `whisperx.json` 과 `asr.json` 은 같은 줄 목록에서 만들어 `segment_id`·글·화자가 하나씩 짝이다(dubsel 브리지가 번호와 글로 확인).
3. **화자별 참고 목소리**: 화자마다 그 사람 혼자 말한 낱말 구간만 이어(다른 화자와 겹친 구간 제외, 최대 10초) `s2_refs/ref_SPEAKER_XX.wav`
   와 구간 목록 `s2_refs/speaker_refs.json` 을 만들고, MOSS-TTS 는 `--speaker-refs` 로 받은 같은 구간을 참고 음성으로 쓴다.
   짧게 한 번만 말한 사람도 첫 화자 목소리로 바꾸지 않는다.
4. **립싱크**: 화자가 둘 이상이면 `--single-speaker` 를 빼서 얼굴이 하나 잡힌 프레임만 합성한다. 얼굴이 여럿인 프레임은
   원본으로 두되, VidDub 이 짧은 결측(1\~2프레임)을 보간하므로 그런 프레임은 합성될 수 있다.
5. **다시 만들기**: 작업마다 화자 설정(켬/끔·모델 판·NeMo 커밋·입력 소리·최대 화자 수·규칙 판)을 `state.json` 에 적고,
   다른 설정으로 만든 작업(상태 파일이 없거나 깨진 작업 포함)은 결과 영상이 있어도 받아쓰기부터 다시 돈다.
6. **시험**: `python -m pytest tests -q`(numpy·soundfile 필요). 화자 배정 규칙, 받아쓰기 경로(WhisperX 는 가짜로 바꿈).

이미지 태그(`compose.yaml` 의 `ghcr.io/ku-soft-team5/ko-sync-dub:1.0`)는 main 판이므로 이 가지를 돌리려면 `docker compose build` 로
이 PC 에서 이미지를 새로 만든다(diar 환경이 더해짐). 도커 밖(윈도)에서 diar 환경을 따로 만들 때는 torch 를 먼저 설치하고 NeMo 를
얹어야 하고(uv 가 `+cu128` 판을 함께 풀지 못함), triton 이 없으면 NeMo 의 flex attention 컴파일이 실패하므로 `triton-windows<3.6` 을 더한다.

한계:
- 두 사람이 동시에 말하는 구간은 받아쓰기가 한 줄로만 받아 적으므로 겹친 쪽 대사는 살리지 못하고, 타임라인은 main 처럼 줄이
  겹치지 않게 놓는다(번갈아 말하는 대화 기준).
- 실제 화자가 3명 이상이면 남긴 2명 밖의 사람 대사는 가까운 화자에게 붙는다(그 낱말은 '근거 없음'으로 세고 참고 목소리에는 넣지 않음).
- 0.3초짜리 대답('Yes.')은 따로 줄이 되지만 합성 길이 하한(약 0.6초) 때문에 다음 줄이 바로 이어지면 끝이 잘릴 수 있다(아직 측정 안 함).
- 화면에 듣는 사람 얼굴만 나올 때 그 입이 말하는 사람 대사에 맞춰 움직일 수 있다(말하는 얼굴 고르기 없음).
- TTS 참고 음성 전략을 `segment_first` 로 바꾼 경우 화자 참고 구간이 바뀌어도 옛 캐시를 다시 쓸 수 있다(기본 `speaker_first` 는 다시 만듦).

시험한 것(2026-12-17, RTX 4070 SUPER): 고정한 NeMo(3.1.0+1c6881fb3)·모델 판으로 97.6초 영어 예제(모델 카드의 다인 예제)를 실제로
나눔(29구간, 모델 불러오기 뒤 약 1초). 같은 결과를 이미지의 front 환경 WhisperX 받아쓰기와 이어 45줄을 만들고 whisperx.json·asr.json 짝,
화자별 참고 목소리를 확인. 번역·dubsel·TTS·섞기·립싱크까지 이어서 돈 실제 작업과 도커 이미지 빌드는 아직 하지 않음.

## 구현 상태

- 환경은 torch 판이 달라 여섯으로 나뉜다: 서버·번역·섞기(dub), 분리·전사(front, torch 2.8, `docker/conda/front-requirements.txt`), 덩어리 나누기(dubsel, Python 3.10, `docker/conda/dubsel-requirements.txt`), 목소리(moss, `docker/conda/moss-requirements.txt`), 립싱크(viddub, torch 2.7), 화자 분리(diar, Python 3.12, `docker/conda/diar-requirements.txt`, main-nemon 만). 실행기는 단계마다 그 환경의 파이썬을 따로 띄운다.
- 전사는 WhisperX large-v3-turbo + 낱말 단위 정렬이다. 대본이 나오기까지 사용자가 기다리므로 속도를 위해 large-v3 에서 turbo 로 바꿨다(turbo 는 디코더만 32층→4층, 인코더·정렬은 같음). 바꾸기 전 측정은 공식 자막 기준 영상 20개 낱말 오류율 WhisperX large-v3 5.19%, 유튜브 자동 자막 7.88%, 옛 faster-whisper turbo 7.80% 이고, WhisperX + turbo 는 아직 재지 않았다. 이 측정은 분리 전 원본 소리로 했기 때문에 전사 입력은 원본 소리이고, 참고 목소리는 분리한 목소리에서 자른다. 낱말 정렬을 빼면 문장 시각이 없어 목표 음절이 문장 절반 이상에서 25% 넘게 틀어진다.
- 분리는 Mel-Band RoFormer(Kim 보컬 모델, audio-separator)다. 분리를 두는 까닭은 배경음 섞기와 MOSS 참고 음성이다(전사 정확도에는 분리가 필요 없었음). dubsel 은 설정값이 htdemucs 목소리 기준이라 dubsel 이 읽을 목소리만 htdemucs 로 한 번 더 뽑는다.
- dubsel(`pipeline/dubsel/`)은 팀원이 만든 모듈을 고치지 않고 넣었고, 이 저장소와는 파일로만 주고받는다(`pipeline/dubsel_bridge.py`). 서버가 쓰지 않는 입력단·통합 실행기는 뺐다.
- dubsel 은 길이를 다듬는 단계라, 실패·시간 초과(`DUBAPP_DUBSEL_TIMEOUT`, 기본 1800초)면 원래 번역으로 넘어가고 경고를 남긴다. 예전처럼 작업을 멈추게 하려면 `.env` 에 `DUBAPP_DUBSEL_REQUIRED=1`.

## 한계

- main 은 한 사람이 말하는 영상을 기준으로 한다(화자 구분 없음). 이 가지(main-nemon)는 영어 영상 최대 2명까지 화자를 나눈다(위 "화자 분리").
- 합성한 줄이 허용 길이를 넘으면 다음 줄 앞 빈틈을 빌리고 1.10배까지 빠르게 한다. 그래도 끝이 잘릴 줄만 1.35배까지 올리고, 그 뒤에도 넘치는 부분은 잘린다.
- 번역문에 남은 숫자는 한자어로 읽는다(예: 3시 → 삼시).
- 영상에 박힌 영어 자막(번인 자막)은 그대로 남는다.
