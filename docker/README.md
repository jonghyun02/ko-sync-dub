# 도커로 실행하기

더빙 서버(dubapp)와 파이프라인 전체를 도커 이미지 하나로 묶었다. 팀원은 이미지를 받고 `docker compose up` 한 줄로 같은 환경을 띄운다. 파이썬·CUDA·ffmpeg·yt-dlp·Claude Code CLI·LatentSync 를 각자 설치하지 않아도 된다.

## 구성

| 서비스 | 하는 일 | 포트(호스트 127.0.0.1) | 켜는 법 |
|---|---|---|---|
| `dub` | 더빙 서버(크롬 확장이 부름), 작업 실행기, 입모양 합성. GPU 사용 | 8765 | `docker compose up -d` |
| `mcp` | MCP 서버(streamable HTTP). 컨테이너 안에서 `http://dub:8765` 로 더빙 서버를 부름 | 8766 | `docker compose --profile mcp up -d` |
| `dev` | GPU 없이 채팅 에이전트만 개발(받기·분리·목소리·입모양은 견본) | 8765 | `docker compose --profile dev up dev` |

이미지 안의 conda 환경은 둘이다. torch·CUDA 판이 서로 달라 한 환경에 넣을 수 없어서 나눴다.

| conda 환경 | 파이썬 | torch | 쓰는 곳 | 정의 파일 |
|---|---|---|---|---|
| `dub`(기본) | 3.11 | 2.11.0 cu128 | 서버·에이전트, 받기·분리·받아쓰기·번역·목소리·섞기 | `docker/conda/dub.yml` |
| `latentsync` | 3.10 | 2.5.1 cu121 | 입모양 합성(LatentSync 1.5), 얼굴 전처리 | `docker/conda/latentsync.yml` |

패키지 판은 개발 PC 에서 실제로 돌린 가상환경과 같게 전부 고정했다(`*-requirements.txt`). 그래서 언제 빌드해도 같은 판이 깔린다.

## 준비물

- **윈도**: Docker Desktop(WSL 2 기반)과 NVIDIA 드라이버. 확인 명령 `docker run --rm --gpus all ubuntu nvidia-smi` 에 그래픽카드가 나오면 된다.
- **리눅스**: Docker Engine 과 NVIDIA Container Toolkit.
- 그래픽카드 메모리 8GB 이상(목소리 합성 약 5.4GB, 입모양 약 3.6GB, 단계별로 따로 씀).
- 디스크: 이미지와 모델 캐시를 합쳐 약 40GB.
- Claude Code 구독(번역·대화 에이전트가 `claude -p` 로 씀).

## 처음 한 번

1. 저장소를 받는다(`compose.yaml` 과 `.env.example` 이 필요하다).
2. 호스트에서 `claude setup-token` 을 실행해 로그인 토큰을 받고, `.env.example` 을 `.env` 로 복사해 `CLAUDE_CODE_OAUTH_TOKEN=` 뒤에 붙인다. `.env` 는 git 과 이미지에 들어가지 않는다.
3. 이미지를 받는다: `docker compose pull`. 레지스트리에 아직 없거나 직접 만들려면 `docker compose build`(약 30~60분).
4. 켠다: `docker compose up -d`. 첫 실행은 입모양 가중치(약 5.5GB)를 받은 뒤 서버가 뜬다. `docker compose logs -f dub` 에 `더빙 서버 준비` 가 나오고 `docker compose ps` 의 상태가 `healthy` 면 준비된 것이다.
5. 크롬 확장은 예전과 같다. `chrome://extensions` 에서 개발자 모드를 켜고 `dubapp/extension` 폴더를 올린다. 서버 주소는 기본값(127.0.0.1:8765) 그대로 둔다.

첫 작업 때 목소리·받아쓰기·분리 모델(약 10GB)을 받느라 오래 걸린다. 시연 전에 미리 받아 두려면 `.env` 에 `DUB_FETCH_MODELS=all` 을 넣고 다시 켠다.

## 컨테이너 안에서 conda 쓰기

```bash
docker compose exec dub bash          # 들어가면 dub 환경이 켜져 있다
conda env list                        # dub, latentsync
python -X utf8 dubapp/tests/test_offline.py    # LLM·GPU 없이 도는 시험
python -X utf8 dubapp/tests/test_platform.py   # 프로세스 끄기·잠금·접근 검사(리눅스)
conda activate latentsync             # 입모양 쪽 환경
```

- 컨테이너 안에서 `pip install` 한 것은 컨테이너를 다시 만들면 사라진다. 패키지를 바꾸려면 `docker/conda/*-requirements.txt` 를 고치고 `docker compose up -d --build` 로 다시 만든다.
- 이미지 없이 리눅스에서 conda 로 바로 만들 때는 `conda env create -f docker/conda/dub.yml`, `conda env create -f docker/conda/latentsync.yml`.

## 자주 쓰는 명령

| 명령 | 언제 |
|---|---|
| `docker compose up -d --build` | 코드나 환경을 고친 뒤 다시 만들어 켜기(코드만 고쳤으면 마지막 층만 다시 만듦) |
| `docker compose logs -f dub` | 서버·작업 로그 보기. 막히면 로그부터 |
| `docker compose restart dub` | 코드 변경 없이 서버만 다시 켜기 |
| `docker compose down` | 끄기. 볼륨(결과·모델)은 남는다 |
| `docker compose down -v` | 볼륨까지 지우기. 결과 영상과 받은 모델이 전부 지워진다 |
| `docker compose exec dub nvidia-smi` | 컨테이너에서 그래픽카드가 보이는지 |

## 데이터는 볼륨에

| 볼륨 | 컨테이너 안 경로 | 내용 |
|---|---|---|
| `jobs` | `/data/jobs` | 작업 폴더(결과 영상, 대본, 대화, 채널별 기억) |
| `cache` | `/root/.cache` | Hugging Face·torch 모델 캐시(VoxCPM2, Whisper, Demucs, VAE) |
| `latentsync` | `/opt/LatentSync/checkpoints` | LatentSync 1.5 가중치, 얼굴 검출 모델 |

결과 영상은 결과 화면의 파일 받기 링크로 받거나 `docker compose cp dub:/data/jobs/<작업 id>/result_ls.mp4 .` 로 꺼낸다.

## 접근 범위(바꾸지 말 것)

- `compose.yaml` 의 포트는 `"127.0.0.1:8765:8765"` 처럼 **호스트의 127.0.0.1 에만** 연다. 이 서버에는 로그인이 없어서, 앞의 `127.0.0.1:` 을 지우면 같은 망의 누구나 작업을 넣고 결과를 볼 수 있다.
- 서버는 compose 가 주는 `DUBAPP_LOOPBACK_PUBLISHED=1` 이 있을 때만 컨테이너 밖 요청을 받는다. 그래서 `docker run -p 8765:8765 ...` 처럼 compose 없이 켜면 요청이 403 으로 막힌다. 꼭 compose 로 켠다.
- 다른 기기(노트북)에서 쓰려면 도커판 대신 `start_server.cmd` 의 Tailscale 원격을 쓴다(같은 계정 기기만 받음).

## MCP(HTTP)

강의 Day 5 처럼 MCP 서버를 stdio 대신 HTTP 로 띄운 별도 컨테이너다.

```bash
docker compose --profile mcp up -d
claude mcp add --transport http dubapp http://127.0.0.1:8766/mcp
```

`dub` 이 healthy 가 된 뒤에 뜬다(`depends_on: condition: service_healthy`). MCP 가 돌려주는 결과 주소는 호스트에서 여는 `http://127.0.0.1:8765/...` 로 바꿔서 준다.

## GPU 없이 채팅 에이전트 개발

```bash
docker compose stop dub                 # 같은 8765 를 쓰므로 먼저 끈다(또는 .env 의 DUB_PORT 를 바꿈)
docker compose --profile dev up dev
```

가벼운 이미지(`dev` 대상)라 노트북에서도 된다. 번역은 진짜 claude 를 부른다. 자세한 것은 `dubapp/devkit/README.md`.

## 막힐 때

- **포트가 이미 쓰임**: 이 PC 에서 `start_server.cmd` 서버가 켜져 있으면 8765 가 겹친다. 하나를 끄거나 `.env` 의 `DUB_PORT` 를 바꾸고 확장 설정(대화창 오른쪽 위 ⚙)의 서버 주소도 같이 바꾼다.
- **claude 로그인 오류**: `docker compose exec dub claude -p 안녕` 으로 확인한다. 안 되면 `.env` 의 토큰을 다시 받는다.
- **유튜브 받기 403**: yt-dlp 가 낡은 것이다. `docker/conda/dub-requirements.txt` 의 `yt-dlp` 판을 올리고 다시 만든다.
- **노트북 원격(Tailscale)**: 도커판은 이 PC 의 127.0.0.1 에만 열린다. 노트북에서 데스크톱 GPU 를 쓰려면 지금처럼 `start_server.cmd` 로 켠다.
- **403 "docker compose 로 켜 주세요"**: compose 없이 `docker run` 으로 켠 것이다. 위 "접근 범위" 참고.
- **이미지 공유**: 이미지 안에 Claude Code 프로그램이 들어 있으니 레지스트리(ghcr.io)에 올릴 때는 비공개 패키지로 두고 팀원에게만 권한을 준다.

## 강의 내용과 대응

| Day 5 에서 배운 것 | 여기서 |
|---|---|
| 이미지 · 컨테이너 · 볼륨 · 네트워크 | 이미지 하나, 서비스 셋(dub·mcp·dev), 볼륨 셋(jobs·cache·latentsync), 서비스 이름 통신(`http://dub:8765`) |
| 레이어 캐시(의존성 먼저, 코드 나중) | 환경 정의 파일을 먼저 복사해 conda 환경을 만들고, 자주 판을 올리는 Claude Code·deno 는 따로 단계에서 받아 환경 뒤에 복사, 코드는 맨 끝 |
| 멀티 스테이지 빌드 | `tools`·`latentsync-src` 단계에서 받고 `full`·`dev` 대상이 복사해 씀 |
| `.dockerignore` | `.env`, 작업 폴더, 모델, 로컬 가상환경을 이미지에서 뺌 |
| 비밀은 환경변수로 | 로그인 토큰은 `.env` 로 넣고 이미지에 굽지 않음 |
| 공개는 진입점만 | 8765·8766 만, 그것도 호스트의 127.0.0.1 에만. compose 없이 켜면 닫힌 채로 뜸 |
| 시작과 준비는 다름, healthcheck | `/api/health` 응답으로 healthy 판정, mcp 는 `service_healthy` 뒤에 시작 |
| stdio MCP 를 HTTP 로 | `mcp_server.py --http` |
| 태그 고정(버전 표류 막기) | 바탕 이미지 `miniforge3:26.9.4-2`, Claude Code·deno·LatentSync 커밋·파이썬 패키지 판 전부 고정 |
