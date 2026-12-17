# 원본 화자의 음색과 발화 리듬을 보존하고 입모양을 동기화하는 한국어 자동 더빙 시스템

영어 영상에서 화자가 말하는 시간과 쉬는 시점에 맞춰 한국어 대본을 만듭니다. 원래 화자의 음색으로 한국어 음성을 합성한 뒤 입모양까지 맞춥니다.

유튜브 일반 영상이나 쇼츠 오른쪽 아래의 **한국어 더빙** 버튼을 누르면 사이드 패널이 열립니다. 구간과 입모양 동기화 여부를 선택하고 마이크 버튼을 눌러 주세요. 번역이 끝나면 바로 사이드 패널에서 대본을 확인할 수 있습니다. 더빙이 완료되면 원본 영상 위에서 재생하거나 새 탭에서 결과 영상을 볼 수 있습니다. 한국어 자막도 지원합니다.

![구조도](docs/pipeline.png)

## 흐름

1. **시작 설정**(`extension/sidepanel.js`) — 사이드 패널에서 영상 전체를 선택하거나 시작과 끝을 지정해 일부 구간만 선택하세요. 입모양 동기화 여부를 정하고 마이크 버튼을 누르면 더빙이 시작됩니다. 진행 중에도 취소할 수 있습니다.
2. **다운로드·분리·전사**(`pipeline/media.py`, `separate.py`, `transcribe.py`) — yt-dlp로 영상을 받고 Mel-Band RoFormer로 목소리와 배경음을 분리합니다. 목소리는 MOSS-TTS의 참고 음성으로, 배경음은 최종 믹싱에 사용합니다. dubsel에서 사용할 목소리는 설정값에 맞춰 htdemucs로 따로 추출합니다. WhisperX large-v3-turbo로 원본 음성을 전사하고 낱말 단위로 정렬해 영어 문장과 각 문장의 시작·종료 시각을 구합니다.
3. **번역**(`pipeline/translate/`) — 번역단은 전체 맥락과 각 줄의 앞뒤 단서를 분석하고 관용구와 속어를 찾습니다. 자체 점검을 거쳐 대본 전체를 한 번에 번역하며, 각 줄의 음절 수를 원본 발화 길이에 따라 정한 목표에 맞춥니다. 이후 독립된 두 검사자가 치명적인 오류가 있는 줄을 찾고(CED) 오류 유형을 확인합니다(CETC). 두 검사자가 모두 오류로 판단한 줄만 수정합니다.

   Claude Haiku 5.5의 추론 기능을 끄고 영상당 2\~4회 호출합니다. 50문장 또는 6,000자를 넘는 대본은 구간을 나누어 구간당 2\~4회 호출합니다. 자세한 설명과 측정 결과는 [번역 문서](pipeline/translate/README.md)에서 확인하실 수 있습니다.

   - **발화 덩어리 나누기**(`pipeline/dubsel_bridge.py`, `pipeline/dubsel/`) — 전사 직후 각 문장의 발화 시간, 쉬는 위치, 한국어 음절 수 범위를 `s2_asr/01_asr_slot.json`에 기록합니다. 번역이 끝나면 작업 실행기가 `dubsel` conda 환경에서 `dubsel` 단계를 실행합니다. Gemini와 CometKiwi를 사용해 원본에서 화자가 쉬는 위치에 맞춰 번역문을 나누고 각 덩어리의 시작 시점과 목표 길이를 정합니다. 키 누락이나 모델 오류로 이 단계가 실패하거나 30분 안에 끝나지 않으면 사이드 패널에 경고를 표시하고 원래 번역문을 줄 단위로 합성합니다. 자세한 내용은 [dubsel 문서](pipeline/dubsel/README.md)를 참고해 주세요.

4. **대본 보기**(`server/chat_log.py`) — 번역이 끝나면 사이드 패널에 읽기 전용 대본이 표시됩니다. 대본의 한 줄을 누르면 영상의 해당 위치로 이동합니다. 대본을 보는 동안에도 더빙은 계속 진행됩니다.
5. **음성 합성**(`pipeline/tts.py`) — MOSS-TTS 4B로 원래 화자의 목소리를 복제해 dubsel이 나눈 덩어리별로 음성을 합성합니다. 각 줄의 허용 길이를 합성할 음성의 목표 길이로 지정합니다.
6. **믹싱**(`pipeline/mix.py`) — 합성 음성을 48kHz 타임라인에 배치하고 비대칭 헤드룸 정렬과 라우드니스 정규화를 적용합니다. 사이드체인 더킹으로 말소리가 나오는 동안 배경음의 볼륨을 낮춥니다.
7. **립싱크**(`pipeline/lipsync/`) — VidDub 2스텝 모델을 사용합니다. 영상을 장면별로 나누고 각 장면 안에서 감지한 얼굴 움직임만으로 마스크를 만듭니다. 배경음을 제외한 더빙 음성에 맞춰 입모양을 만든 뒤 턱선 바깥을 따라 잘라 원본 영상에 합성합니다. 얼굴이 감지되지 않은 프레임은 원본 그대로 유지합니다.

작업 실행기(`server/worker.py`)가 모든 단계를 순서대로 실행합니다. 실패하거나 취소한 작업을 다시 시작하면 이미 완료한 단계는 건너뜁니다.

번역에는 Claude API(`claude-haiku-5-5`)를 사용합니다. `.env`에 `ANTHROPIC_API_KEY`가 없으면 “API 키가 없습니다”라는 메시지가 표시되고 작업이 중단됩니다.

dubsel은 `.env`의 `GEMINI_API_KEY`와 `HF_TOKEN`을 사용합니다. 컨테이너를 시작할 때 `HF_TOKEN`으로 CometKiwi 모델을 미리 받습니다. Gemini 키가 없거나 CometKiwi 모델을 받지 못한 경우에도 사이드 패널에 경고를 표시하고 원래 번역문으로 더빙을 계속합니다. 자세한 구조는 [서버 문서](server/README.md)의 ‘구조’ 항목을 참고해 주세요.

## 폴더

| 폴더 | 내용 |
|---|---|
| `extension/` | 크롬 확장(0.7.0): 영상 위 더빙 버튼, 사이드 패널(구간·입모양 선택, 마이크 시작·취소, 대본 보기, 영상 위·새 탭·자막) |
| `server/` | 더빙 서버(`server.py`)와 작업 실행기(`worker.py`) |
| `pipeline/` | 더빙 단계: 받기, 분리(RoFormer), 전사(WhisperX), 번역, `dubsel` 브리지, 목소리(MOSS-TTS), 섞기 |
| `pipeline/translate/` | 번역단 + 검사단(`translator.py`), 프롬프트(영어·중국어) |
| `pipeline/dubsel/` | 번역 → TTS 사이 발화 덩어리 분할 모듈과 계약 검사기 |
| `pipeline/lipsync/` | VidDub 에 더하는 장면별 합성 패치(`viddub/`) |
| `docker/`, `Dockerfile`, `compose.yaml` | 실행 환경(conda 환경 다섯: dub, front, dubsel, moss, viddub) |
| `docs/` | 구조도(`pipeline.puml`, `pipeline.png`) |

## 실행

NVIDIA 그래픽카드와 Docker Desktop(Windows에서는 WSL 2 기반), 약 75GB의 디스크 공간이 필요합니다. 입모양 동기화를 사용하려면 VidDub 안내 기준으로 16\~20GB 이상의 GPU 메모리가 필요합니다. 입모양 동기화를 끄는 경우에는 12GB 이상을 권장합니다.

아래 표를 참고해 `.env`에 키를 입력해 주세요. **`ANTHROPIC_API_KEY`는 필수입니다.**

| `.env` 변수 | 용도 | 키가 없을 때 |
|---|---|---|
| `ANTHROPIC_API_KEY` | 번역(Claude Haiku 5.5) | 작업이 중단됩니다. |
| `GEMINI_API_KEY` | dubsel에서 발화 길이에 맞춰 번역문 수정 | dubsel을 건너뛰고 원래 번역문으로 더빙합니다. |
| `HF_TOKEN` | dubsel의 의미 검사 모델 다운로드. [CometKiwi](https://huggingface.co/Unbabel/wmt22-cometkiwi-da) 페이지에서 약관에 동의한 계정의 토큰을 사용해 주세요. | 모델을 이미 받았다면 토큰 없이 사용할 수 있습니다. 모델이 없으면 원래 번역문으로 더빙합니다. |

### 처음 실행할 때

아래 명령어를 PowerShell에서 순서대로 입력해 주세요.

```powershell
# 1. 저장소를 내려받습니다.
git clone https://github.com/jonghyun02/ko-sync-dub.git
cd ko-sync-dub

# 2. Docker에서 그래픽카드를 인식하는지 확인합니다. 표에 그래픽카드 이름이 표시되면 됩니다.
docker run --rm --gpus all ubuntu nvidia-smi

# 3. 설정 파일을 만듭니다. 메모장에서 ANTHROPIC_API_KEY=, GEMINI_API_KEY=, HF_TOKEN= 뒤에 각각 키를 입력하고 저장해 주세요.
copy .env.example .env
notepad .env

# 4. Docker Hub에서 로그인 없이 이미지를 받습니다(kusoftteam4/ko-sync-dub:1.0, 약 66GB).
# 직접 빌드하려면 docker compose build를 실행하세요. 약 30~60분이 걸립니다.
docker compose pull

# 5. 서버를 시작합니다. 처음에는 모델을 모두 받은 뒤 서버가 시작됩니다(약 45GB 이상).
docker compose up -d

# 6. 로그에 “더빙 서버 준비”가 표시되면 Ctrl+C로 로그 보기를 종료하세요.
# docker compose ps에서 healthy 상태로도 준비 여부를 확인할 수 있습니다.
docker compose logs -f dub
```

처음 실행할 때는 모델을 모두 받기까지 1시간 가까이 걸릴 수 있습니다. 그동안 `docker compose ps`에는 `starting`으로 표시됩니다.

7. 크롬에서 `chrome://extensions`를 열고 오른쪽 위의 **개발자 모드**를 켜세요. **압축해제된 확장 프로그램을 로드합니다**를 누르고 저장소의 `extension` 폴더를 선택해 주세요.
8. 유튜브 영상 오른쪽 아래의 **한국어 더빙** 버튼을 눌러 사이드 패널을 여세요. 구간과 입모양 동기화 여부를 선택한 뒤 가운데 마이크 버튼을 눌러 주세요.

### 다음에 실행할 때

```powershell
cd ko-sync-dub
docker compose up -d      # 서버를 시작합니다.
docker compose down       # 서버를 종료합니다. 결과 영상과 내려받은 모델은 유지됩니다.
```

유튜브 영상 다운로드가 403 오류 등으로 실패하면 yt-dlp 버전이 오래되었을 수 있습니다. `docker compose exec dub python -m pip install -U yt-dlp`로 업데이트한 뒤 다시 시도해 주세요. 컨테이너를 삭제하고 다시 만들면 이미지에 포함된 버전으로 돌아갑니다.

`docker compose ps`에 `unhealthy`가 표시되면 `docker compose logs dub`로 로그를 확인하고 `curl http://127.0.0.1:8765/api/health` 응답의 `error` 항목을 확인해 주세요. `DUB_PORT`를 변경했다면 해당 포트를 사용해 주세요. 작업 실행 루프가 멈추거나 작업 폴더의 남은 공간이 2GB 미만일 때, 또는 작업 폴더를 확인하거나 파일을 쓸 수 없을 때 이 상태가 표시됩니다.

그 밖의 문제 해결 방법과 명령어는 [Docker 문서](docker/README.md)를 참고해 주세요.

사용법과 서버 구조는 [서버 문서](server/README.md)에서, 크롬 확장 프로그램에 관한 내용은 [확장 프로그램 문서](extension/README.md)에서 확인하실 수 있습니다.

### 립싱크(VidDub)

입모양 동기화를 켜면 서버가 [VidDub](https://github.com/LAW1223/VidDub) 2스텝 모델로 입모양을 합성합니다. Docker 이미지를 빌드할 때 지정된 커밋을 받아
`pipeline/lipsync/viddub/ko-sync-dub.patch`를 적용합니다. 한 사람이 말하는 영상을 기준으로 하며 여러 화자의 대사를 구분하지 않습니다.
[VidDub 라이선스](pipeline/lipsync/viddub/LICENSE)에 따라 개인·연구 용도로 사용해 주세요.
제3자에게 원격으로 추론 기능을 제공하려면 별도의 서면 허가가 필요합니다.

## 구현 상태

- 단계마다 필요한 torch 버전이 달라 conda 환경을 다섯 개로 나눴습니다. 서버·번역·믹싱(dub), 분리·전사(front, torch 2.8, `docker/conda/front-requirements.txt`), 덩어리 나누기(dubsel, Python 3.10, `docker/conda/dubsel-requirements.txt`), 음성 합성(moss, `docker/conda/moss-requirements.txt`), 립싱크(viddub, torch 2.7)로 구성됩니다. 작업 실행기는 각 단계에 맞는 환경에서 Python을 별도로 실행합니다.
- 전사에는 WhisperX large-v3-turbo와 낱말 단위 정렬을 사용합니다. 대본이 표시되기까지의 대기 시간을 줄이기 위해 large-v3에서 turbo로 변경했습니다. turbo는 디코더만 32층에서 4층으로 줄였으며 인코더와 정렬 방식은 동일합니다. 변경 전 영상 20개의 공식 자막을 기준으로 측정한 낱말 오류율은 WhisperX large-v3가 5.19%, 유튜브 자동 자막이 7.88%, 기존 faster-whisper turbo가 7.80%였습니다. WhisperX와 turbo를 조합한 결과는 아직 측정하지 않았습니다. 측정 당시와 동일하게 전사에는 분리 전 원본 음성을 사용하며, 참고 음성은 분리한 목소리에서 추출합니다. 낱말 단위 정렬을 생략하면 문장별 시각 정보가 없어 전체 문장의 절반 이상에서 목표 음절 수가 25% 넘게 달라집니다.
- 음성 분리에는 Mel-Band RoFormer(Kim 보컬 모델, audio-separator)를 사용합니다. 전사 정확도를 높이는 데는 음성 분리가 필요하지 않았지만, 배경음 믹싱과 MOSS의 참고 음성 추출에 필요합니다. dubsel의 설정값은 htdemucs로 분리한 목소리를 기준으로 하므로 dubsel에 입력할 목소리만 htdemucs로 한 번 더 추출합니다.
- dubsel(`pipeline/dubsel/`)은 팀원이 만든 모듈을 그대로 사용합니다. `pipeline/dubsel_bridge.py`를 통해 파일로만 데이터를 주고받습니다. 서버에서 사용하지 않는 입력단과 통합 실행기는 제외했습니다.
- dubsel은 발화 길이를 조정하는 단계입니다. 이 단계가 실패하거나 제한 시간(`DUBAPP_DUBSEL_TIMEOUT`, 기본 1,800초)을 넘기면 경고를 남기고 원래 번역문으로 더빙을 계속합니다. 이때 작업을 중단하려면 `.env`에 `DUBAPP_DUBSEL_REQUIRED=1`을 설정해 주세요.

## 한계

- 한 사람이 말하는 영상을 기준으로 합니다. 여러 사람이 말해도 화자를 구분하지 않고 하나의 목소리로 합성합니다.
- 합성한 음성이 허용 길이를 넘으면 다음 줄이 시작되기 전까지의 여유 시간을 활용하고 재생 속도를 최대 1.10배로 높입니다. 그래도 끝부분이 잘리는 줄에 한해 최대 1.35배까지 높입니다. 이후에도 허용 길이를 넘는 부분은 잘립니다.
- 번역문에 남은 숫자는 한자어로 읽습니다. 예를 들어 ‘3시’는 ‘삼시’로 읽습니다.
- 영상에 삽입된 영어 자막(번인 자막)은 그대로 남습니다.
