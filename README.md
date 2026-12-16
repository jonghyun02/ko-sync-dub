# 발화 타이밍과 입모양까지 맞추는 한국어 더빙 시스템

> **시연용 브랜치(`demo/tailscale`)입니다. 제출판은 `main` 입니다.**
> 데스크탑에서 더빙 서버를 도커 없이 윈도에서 직접 띄우고, 노트북의 크롬 확장이 같은 계정의 Tailscale 로 데스크탑을 부릅니다(확장 ⚙ 에 데스크탑의 Tailscale 이름). 도커 컨테이너 안에서는 Tailscale 원격이 꺼져 있습니다.
> `main` 은 같은 PC(127.0.0.1) 전용으로 Tailscale 코드를 뺐습니다. `main` 의 수정은 `git merge main` 으로 받아 옵니다.

영어 영상을 원본의 발화 길이와 쉼에 맞춘 한국어 대본으로 옮기고, 원래 화자의 목소리로 합성한 뒤 입모양까지 맞춘다. 사용자는 유튜브(일반·쇼츠)를 보다가 크롬 사이드 패널에서 구간(영상 전체/일부분)·입모양 여부를 고르고 마이크를 눌러 더빙을 시작한다. 번역이 끝나면 대본을 바로 볼 수 있고, 다 만들어지면 영상 위 덮어 재생·새 탭·한국어 자막으로 본다. 줄 길이는 번역 단계(및 선택형 `dubsel` 브리지)가 맞춘다.

![구조도](docs/pipeline.png)

## 흐름

1. **시작 설정(사이드 패널 / 선택형 시작 전 대화 API)**: 사이드 패널(`extension/sidepanel.js`)에서 구간(전체·일부분 시작/끝)과 입모양 여부를 고르고 마이크를 눌러 바로 시작한다(진행 중 취소 가능). 백엔드의 시작 전 대화 에이전트(`server/agents/intake_agent.py`)와 대본 확인 멈춤(`until=translate`) API 도 함께 제공한다.
2. **받기·분리·전사**(`pipeline/media.py`, `separate.py`, `transcribe.py`): yt-dlp 로 받고, Mel-Band RoFormer 로 목소리와 배경음을 나누고, WhisperX large-v3-turbo 받아쓰기와 낱말 단위 정렬로 영어 문장과 그 시각을 얻는다. 목소리는 MOSS-TTS 의 참고 음성에, 배경음은 섞기에 쓴다.
3. **번역**(`pipeline/translate/`): 번역단 + 검사단. 번역단이 대본 전체를 한 번에 옮기고(맥락 분석 → 줄마다 앞뒤 단서 → 관용구·속어 탐지 → 자기 점검 → 번역, 원본 구간 길이로 정한 줄마다 목표 음절 수에 가깝게), 독립 검사자 둘(CED: 치명적 오류가 있는 줄 찾기 → CETC: 오류 유형 확인)이 모두 오류라고 본 줄만 고친다. Claude Haiku 5.5 를 추론 없이 부르고, 영상 하나에 2~4번 묻는다. 자세한 내용과 측정은 [pipeline/translate/README.md](pipeline/translate/README.md).
   - *(선택)* **발화 덩어리 분할(`pipeline/dubsel_bridge.py`, `pipeline/dubsel/`)**: 번역과 TTS 사이에서 원본 쉼 자리에 맞춰 대본을 덩어리로 나누는 브리지 CLI([pipeline/dubsel/README.md](pipeline/dubsel/README.md)).
4. **대본 보기 / 확인**(LangGraph `script_gate`, `server/chat_log.py`): 번역이 끝나면 사이드 패널에 대본이 표시된다(줄을 누르면 해당 위치로 이동). API 에서 `until=translate` 를 쓰면 대본 확인에서 멈췄다가 체크포인트에서 이어 갈 수 있다.
5. **목소리**(`pipeline/tts.py`): MOSS-TTS 4B 로 원래 화자 목소리를 복제해 확정 대본을 합성한다. 줄마다 허용 길이를 합성 길이로 준다.
6. **섞기**(`pipeline/mix.py`): 48kHz 타임라인 배치·비대칭 헤드룸 정렬·라우드니스 정규화·배경음 사이드체인 더킹으로 섞는다.
7. **립싱크**(`pipeline/lipsync/`): VidDub (Wan2.1-VACE 1.3B 기반 2-step 전구간 립싱크, 장면 분할 + V2 측면·턱 보호 `profile` 기본).

전 과정은 작업 하나당 LangGraph 상태 그래프(`server/job_graph.py`)로 돈다. 기본 원클릭 실행은 끝까지 진행하고, `until=translate` 모드에서는 대본 확인에서 멈췄다가 체크포인트에서 이어 간다.

시작 전 대화 에이전트와 번역 단계는 Claude API 를 쓴다(`.env` 의 `ANTHROPIC_API_KEY`, 에이전트 `claude-sonnet-5-5`, 번역 `claude-haiku-5-5`). 키가 없으면 'API 키가 없습니다'를 띄운다. 자세한 구조는 [server/README.md](server/README.md) 의 "에이전트 구조".

## 폴더

| 폴더 | 내용 |
|---|---|
| `extension/` | 크롬 확장(0.7.0): 영상 위 더빙 버튼, 사이드 패널(구간·입모양 선택, 마이크 시작·취소, 대본 보기, 영상 위·새 탭·자막) |
| `server/` | 더빙 서버(`server.py`)와 작업 실행기(`worker.py`, `job_graph.py`), LLM 연결 |
| `server/agents/` | 시작 전 대화 에이전트 API, 도우미(자막 검색) |
| `pipeline/` | 더빙 단계: 받기, 분리(RoFormer), 전사(WhisperX), 번역, `dubsel` 브리지, 목소리(MOSS-TTS), 섞기 |
| `pipeline/translate/` | 번역단 + 검사단 코드(`translator.py`)와 프롬프트(영어·중국어) |
| `pipeline/dubsel/` | 번역 → TTS 사이 발화 덩어리 분할 모듈과 계약 검사기 |
| `pipeline/lipsync/` | VidDub 장면 분할·측면 보호 립싱크 실행 도구(`run_viddub.py`, `viddub_job.py`, `viddub/ko-sync-dub.patch`) |
| `docker/`, `Dockerfile`, `compose.yaml` | 실행 환경(conda 환경 넷: dub, front, moss, viddub) |
| `docs/` | 구조도(`pipeline.puml`, `pipeline.png`) |

## 실행

준비물: NVIDIA 그래픽카드(16GB 이상 권장, VidDub 16~20GB+ / MOSS-TTS 4B 약 7.8GiB), Docker Desktop(윈도는 WSL 2 기반), Claude API 키, 디스크 약 60~80GB(`DUB_FETCH_MODELS=lipsync` 약 60GB, `all` 시 약 80GB).

### 처음 한 번 (이 순서대로 입력)

```powershell
# 1. 저장소 받기
git clone https://github.com/jonghyun02/ko-sync-dub.git
cd ko-sync-dub

# 2. 그래픽카드가 도커에서 보이는지 확인(표에 그래픽카드 이름이 나오면 됨)
docker run --rm --gpus all ubuntu nvidia-smi

# 3. 설정 파일 만들기 → 메모장에서 ANTHROPIC_API_KEY= 뒤에 키를 적고 저장
copy .env.example .env
notepad .env

# 4. 이미지 받기(또는 직접 빌드: docker compose build, 약 30~60분)
docker compose pull

# 5. 서버 켜기(첫 실행은 입모양 VidDub 가중치 약 25.5GB 를 받은 뒤 뜸)
docker compose up -d

# 6. 준비 확인: 로그에 '더빙 서버 준비'가 나오면 Ctrl+C 로 빠져나옴
docker compose logs -f dub
```

7. 크롬에서 `chrome://extensions` 를 열고 오른쪽 위 **개발자 모드**를 켠 뒤, **압축해제된 확장 프로그램을 로드합니다** 로 저장소의 `extension` 폴더를 고른다.
8. 유튜브 영상 오른쪽 아래 **한국어 더빙** 버튼을 눌러 사이드 패널을 열고, 구간·입모양을 고른 뒤 가운데 마이크를 누른다.

첫 더빙 작업은 목소리(MOSS-TTS 4B)·받아쓰기·분리 모델(약 19GB)을 받느라 오래 걸린다. 미리 받아 두려면 `.env` 의 `DUB_FETCH_MODELS=all` 로 바꾸고 `docker compose up -d` 를 다시 입력한다.

### 다음부터

```powershell
cd ko-sync-dub
docker compose up -d      # 켜기
docker compose down       # 끄기(결과 영상과 받은 모델은 남음)
```

막힐 때와 그 밖의 명령은 [docker/README.md](docker/README.md).

쓰는 법과 에이전트 구조는 [server/README.md](server/README.md), 확장은 [extension/README.md](extension/README.md).

### 단일 화자 더빙에 VidDub 립싱크 적용하기

믹스까지 끝난 작업을 로컬에서 처리한다. 순수 더빙 보컬로 장면별 입 모양을 만들고
최종 믹스를 붙여 출력 폴더의 `result_ls.mp4`에 저장한다. 여러 화자의 대사를 구분하지 않는다.
[VidDub 라이선스](pipeline/lipsync/viddub/LICENSE)에 따라 개인·연구 용도로 사용한다.
제3자에게 원격으로 추론 기능을 제공하려면 별도의 서면 허가가 필요하다.

처음 설치할 때만 저장소 루트에서 아래 명령으로 [VidDub](https://github.com/LAW1223/VidDub)의
지정 버전에 합성 코드와 테스트 변경분을 적용한다. 이미 적용한 작업 폴더는 그대로 쓴다.

```powershell
git clone https://github.com/LAW1223/VidDub.git ../VidDub
git -C ../VidDub checkout 175ec80a7b02292c0d374f2c9cdc4374cc1efea8
git -C ../VidDub apply (Resolve-Path pipeline/lipsync/viddub/ko-sync-dub.patch)
```

VidDub README에 따라 전용 `.venv`와 `weights`를 준비한다. FFmpeg와 ffprobe가 필요하다.
서버 환경에서 다음 명령을 실행한다. 턱 움직임까지 합성하려면 `--keep-jaw`를 추가한다.
`--prepare-only`로 25fps 영상과 보컬 경로, 프레임 수를 담은 `inputs.json`을 먼저 만들 수도 있다.

```powershell
python pipeline/lipsync/viddub_job.py --job server/jobs/JOB_ID --out-dir work/shot-run
```

#### 기존 VidDub 렌더로 측면 합성 비교하기

한 명이 말하는 장면에서 기존 더빙 작업의 한국어 음성과 25fps VidDub 렌더를 재사용할 수 있다.
아래 명령은 서버의 파이썬 환경에서 실행한다. VidDub 저장소와 그 가상환경이 옆 폴더에 있어야 한다.
다른 위치라면 `--viddub-root`와 `--viddub-python`으로 경로를 지정한다.

```powershell
python pipeline/lipsync/viddub_job.py --job server/jobs/JOB_ID --rendered base.mp4 --protect-profile --out-dir work/profile-run
```

`--protect-profile`은 고개를 돌릴 때 입술 주변의 생성 영상을 유지하면서 턱 바깥을 원본으로 복원한다.
턱이 겹쳐 보이면 같은 시점의 기존 VidDub 렌더부터 확인한다. 실험용 `--protect-chin`은 음성 동기 손실이 커 실제 더빙에 권하지 않는다.
기존 턱 보호 방식은 `--protect-jaw`로 선택한다. 얼굴 추적이 끊기면 원본 프레임을 사용한다.
[실행 방법과 마스크 구현 문서](pipeline/lipsync/VIDDUB.md)에서 입력과 결과 파일을 확인할 수 있다.
얼굴을 가리는 물체가 있거나 입 모양이 크게 어긋나는 장면은 결과를 직접 확인한다.
출력 폴더는 실행마다 새로 지정한다. 기존 작업과 서버의 기본 립싱크 엔진은 그대로 유지된다.

## 구현 상태

- 환경은 torch 판이 달라 넷으로 나뉜다: 서버·번역·섞기(dub), 분리·전사(front, torch 2.8, `docker/conda/front-requirements.txt`), 목소리(moss, `docker/conda/moss-requirements.txt`), 립싱크(viddub, torch 2.7.1, `docker/conda/viddub-requirements.txt`). 실행기는 단계마다 그 환경의 파이썬을 따로 띄운다.
- 전사는 WhisperX large-v3-turbo + 낱말 단위 정렬이다. 대본이 나오기까지 사용자가 기다리므로 속도를 위해 large-v3 에서 turbo 로 바꿨다(turbo 는 디코더만 32층→4층, 인코더·정렬은 같음). 바꾸기 전 측정은 공식 자막 기준 영상 20개 낱말 오류율 WhisperX large-v3 5.19%, 유튜브 자동 자막 7.88%, 옛 faster-whisper turbo 7.80% 이고, WhisperX + turbo 는 아직 재지 않았다. 이 측정은 분리 전 원본 소리로 했기 때문에 전사 입력은 원본 소리이고, 참고 목소리는 분리한 목소리에서 자른다. 낱말 정렬을 빼면 문장 시각이 없어 목표 음절이 문장 절반 이상에서 25% 넘게 틀어진다.
- 분리는 Mel-Band RoFormer(Kim 보컬 모델, audio-separator)다. 분리를 두는 까닭은 배경음 섞기와 MOSS 참고 음성이다(전사 정확도에는 분리가 필요 없었음).
