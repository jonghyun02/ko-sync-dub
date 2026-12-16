# 도커로 실행하기

더빙 서버(server/)와 파이프라인(pipeline/) 전체를 도커 이미지 하나로 묶었다. 팀원은 이미지를 받고 `docker compose up` 한 줄로 같은 환경을 띄운다. 파이썬·CUDA·ffmpeg·yt-dlp·VidDub 을 각자 설치하지 않아도 된다.

## 구성

| 서비스 | 하는 일 | 포트(호스트 127.0.0.1) | 켜는 법 |
|---|---|---|---|
| `dub` | 더빙 서버(크롬 확장이 부름), 작업 실행기, 입모양 합성. GPU 사용 | 8765 | `docker compose up -d` |

이미지 안의 conda 환경은 다섯이다. torch·transformers·CUDA 판이 서로 달라 한 환경에 넣을 수 없어서 나눴다.

| conda 환경 | 파이썬 | torch | 쓰는 곳 | 정의 파일 |
|---|---|---|---|---|
| `dub`(기본) | 3.11 | 2.11.0 cu128 | 서버, 받기·번역·섞기 | `docker/conda/dub.yml` |
| `front` | 3.11 | 2.8.0 cu128 | 분리(Mel-Band RoFormer)·받아쓰기(WhisperX) | `docker/conda/front.yml` |
| `dubsel` | 3.10 | 2.9.0 cu128 | 발화 덩어리 나누기(dubsel: Gemini·CometKiwi, numpy 2 미만) | `docker/conda/dubsel.yml` |
| `moss` | 3.12 | 2.9.1 cu128 | 목소리 합성(MOSS-TTS 4B) | `docker/conda/moss.yml` |
| `viddub` | 3.11 | 2.7.1 cu126 | 입모양 합성(VidDub 2스텝) | `docker/conda/viddub.yml` |

주요 패키지 판은 개발 PC 에서 실제로 돌린 가상환경 기준으로 고정했다(`*-requirements.txt`). `viddub` 은 VidDub 의 requirements.txt 를 리눅스 기준으로 푼 전체 버전을, `dub` 은 `yt-dlp[default]` extras 를 제외한 전체 버전을, `front`·`moss` 는 핵심 패키지 버전을, `dubsel` 은 `dubsel_service/requirements/` 목록을 깔아 나온 판을 지정한다.

## 준비물

- **윈도**: Docker Desktop(WSL 2 기반)과 NVIDIA 드라이버. 확인 명령 `docker run --rm --gpus all ubuntu nvidia-smi` 에 그래픽카드가 나오면 된다.
- **리눅스**: Docker Engine 과 NVIDIA Container Toolkit.
- 그래픽카드 메모리: 입모양까지 하려면 16\~20GB 이상(VidDub 안내 기준). 입모양을 끄면 12GB 이상 권장(MOSS-TTS 4B 가중치 약 7.8GiB). 단계별로 따로 쓴다.
- 디스크: 이미지와 모델 캐시를 합쳐 약 75GB.
- API 키: Claude(번역, 꼭 필요, [Claude Console](https://console.anthropic.com)), Gemini 와 Hugging Face 토큰(dubsel 용). 자세한 것은 [루트 README](../README.md) 의 준비물 표.

## 처음 한 번

1. 저장소를 받는다(`compose.yaml` 이 필요하다).
2. 저장소 루트에 `.env` 파일을 만들고(`copy .env.example .env`) `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `HF_TOKEN` 을 적는다(뒤의 둘은 dubsel 용, 없으면 dubsel 만 건너뛰고 원래 번역으로 더빙). `.env` 는 git 과 이미지에 들어가지 않는다.
3. 이미지를 받는다: `docker compose pull`. 레지스트리에 아직 없거나 직접 만들려면 `docker compose build`(약 30\~60분).
4. 켠다: `docker compose up -d`. 첫 실행은 모든 모델(입모양 약 25.5GB, 목소리·받아쓰기·분리 약 19GB, dubsel 의미 검사 CometKiwi)을 받은 뒤 서버가 뜬다. `docker compose logs -f dub` 에 `더빙 서버 준비` 가 나오고 `docker compose ps` 의 상태가 `healthy` 면 준비된 것이다.
5. 크롬 확장은 예전과 같다. `chrome://extensions` 에서 개발자 모드를 켜고 `extension` 폴더를 올린다. 서버 주소는 기본값(127.0.0.1:8765) 그대로 둔다.


## 컨테이너 안에서 conda 쓰기

```bash
docker compose exec dub bash                 # 들어가면 dub 환경이 켜져 있다(비-root dubapp)
conda env list                               # dub, front, dubsel, moss, viddub
conda activate viddub                        # 입모양 쪽 환경(GPU 실행 시 /usr/local/bin/viddub-python 권장)
```

- 컨테이너는 비-root(`dubapp`)로 실행되어 `/opt/conda` 가 읽기 전용이다. 패키지를 바꾸려면 `docker/conda/*-requirements.txt` 를 고치고 `docker compose up -d --build` 로 이미지를 다시 만든다.
- 이미지 없이 리눅스에서 conda 로 바로 만들 때는 `docker/conda/{dub,front,dubsel,moss,viddub}.yml` 다섯 환경을 모두 만든다(`conda env create -f docker/conda/<환경>.yml`).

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
| `jobs` | `/data/jobs` | 작업 폴더(결과 영상, 대본, 알림 기록) |
| `cache` | `/data/cache` | Hugging Face·torch·RoFormer·NLTK 모델 캐시(MOSS-TTS, WhisperX, RoFormer), VidDub 가중치(`/data/cache/viddub`) |

컨테이너는 보안을 위해 비-root 사용자(`dubapp`, UID 1000)로 실행된다. 예전 root 기반 이미지에서 쓰던 볼륨을 그대로 이어 쓸 때 권한 오류가 나면 한 번만 아래 명령으로 소유권을 맞춘 뒤 다시 켠다.

```bash
docker compose run --rm -u root --entrypoint sh dub -c 'chown -R 1000:1000 /data/jobs /data/cache'
```

결과 영상은 결과 화면의 파일 받기 링크로 받거나 `docker compose cp dub:/data/jobs/<작업 id>/result_ls.mp4 .` 로 꺼낸다.

## 접근 범위(바꾸지 말 것)

- `compose.yaml` 의 포트는 `"127.0.0.1:8765:8765"` 처럼 **호스트의 127.0.0.1 에만** 연다. 이 서버에는 로그인이 없어서, 앞의 `127.0.0.1:` 을 지우면 같은 망의 누구나 작업을 넣고 결과를 볼 수 있다.
- 서버는 compose 가 주는 `DUBAPP_LOOPBACK_PUBLISHED=1` 이 있을 때만 컨테이너 밖 요청을 받는다. 그래서 `docker run -p 8765:8765 ...` 처럼 compose 없이 켜면 요청이 403 으로 막힌다. 꼭 compose 로 켠다.
- 기본(`compose.yaml` 만)은 이 PC 에서만 쓴다. 크롬 확장도 같은 PC 에서 `http://127.0.0.1:8765` 로 부른다.
- 노트북 접속은 아래 Tailscale 사이드카로만 연다. 사이드카 모드에서도 같은 Tailscale 계정의 기기만 받는다.

## 노트북에서 쓰기(Tailscale 사이드카, 시연판 전용)

이 브랜치(`demo/tailscale`)는 제출판(`main`)에 노트북 접속만 더한 시연용이다. 바뀌는 곳은 `compose.tailscale.yaml`, `server/remote.py`,
`server/server.py` 의 접속 검사·`/extension.zip`, 확장의 서버 주소 설정(⚙)뿐이고 더빙 파이프라인은 `main` 과 같다.

`.env.example` 의 `COMPOSE_FILE=compose.yaml,compose.tailscale.yaml` 이 `.env` 에 있으면 `docker compose up -d` 만으로
`tailscale/tailscale` 사이드카가 함께 뜬다. 더빙 서버는 사이드카와 네트워크를 같이 쓰고, tailscaled LocalAPI 소켓으로
**같은 Tailscale 계정(태그 없는 개인 계정)의 기기**와 **이 PC 의 MagicDNS 이름·주소로 온 Host** 만 받는다. 공유기(LAN)에는 포트를 열지 않는다.

```powershell
# 1) 켜기 (이 PC 의 127.0.0.1:8765 와 Tailscale 망 둘 다)
docker compose up -d

# 2) 처음 한 번 로그인 (.env 에 태그 없는 TS_AUTHKEY 를 넣지 않았다면)
docker compose exec tailscale tailscale up --accept-dns=false

# 3) 노트북 접속 주소 확인 ('[Tailscale] 계정 ...' 아래 MagicDNS 주소와 /extension.zip 안내)
docker compose logs -f dub
```

노트북 크롬에서 로그에 나온 `http://<DUB_TS_HOSTNAME>.<tailnet>.ts.net:8765/extension.zip` 을 받아 압축을 풀어 올리면 설정 없이 바로 이 PC 로 연결된다.
이미 올린 확장이라면 더빙 창 오른쪽 위 ⚙ 에서 서버 주소를 그 전체 이름(…ts.net)이나 Tailscale 주소(100.x)로 바꾼다.
짧은 이름(`ko-sync-dub`)은 공유기의 이름 응답으로 남의 주소에 풀릴 수 있어(DNS 리바인딩) 서버가 받지 않는다.
`.env` 에 `DUBAPP_REMOTE=0` 을 넣으면 사이드카를 켜도 노트북 접속을 받지 않는다. 사이드카에는 `.env` 중 `TS_AUTHKEY` 만 넘긴다. 이 PC 에서만 쓰려면 `.env` 의 `COMPOSE_PATH_SEPARATOR`·`COMPOSE_FILE` 두 줄을 지운다.

## 막힐 때

- **포트가 이미 쓰임**: 이 PC 에서 다른 프로그램이 8765 를 쓰고 있으면 겹친다. 하나를 끄거나 `.env` 의 `DUB_PORT` 를 바꾸고 크롬 확장 설정(`chrome://extensions` → 이 확장의 **세부정보** → **확장 프로그램 옵션**)의 서버 주소도 같이 바꾼다.
- **API 키 오류**: 더빙 창에 'API 키가 없습니다'나 'Claude API 키가 맞지 않습니다'가 나오면 `.env` 의 `ANTHROPIC_API_KEY` 를 확인하고 `docker compose up -d` 로 다시 켠다(`.env` 는 켤 때 읽는다).
- **유튜브 받기 403**: yt-dlp 가 낡은 것이다. `docker/conda/dub-requirements.txt` 의 `yt-dlp` 판을 올리고 다시 만든다.
- **403 "docker compose 로 켜 주세요"**: compose 없이 `docker run` 으로 켠 것이다. 위 "접근 범위" 참고.

## 강의 내용과 대응

| Day 5 에서 배운 것 | 여기서 |
|---|---|
| 이미지 · 컨테이너 · 볼륨 · 네트워크 | 이미지 하나, 서비스 하나(dub), 볼륨 둘(jobs·cache) |
| 레이어 캐시(의존성 먼저, 코드 나중) | 환경 정의 파일을 먼저 복사해 conda 환경을 만들고, 자주 판을 올리는 deno 는 따로 단계에서 받아 환경 뒤에 복사, 코드는 맨 끝 |
| 멀티 스테이지 빌드 | `tools`·`viddub-src` 단계에서 받고 `full` 대상이 복사해 씀 |
| `.dockerignore` | `.env`, 작업 폴더, 모델, 로컬 가상환경을 이미지에서 뺌 |
| 비밀은 환경변수로 | API 키는 `.env` 로 넣고 이미지에 굽지 않음 |
| 공개는 진입점만 | 8765 만, 그것도 호스트의 127.0.0.1 에만. compose 없이 켜면 닫힌 채로 뜸 |
| 시작과 준비는 다름, healthcheck | `/api/health` 응답으로 healthy 판정. 작업 실행 루프가 멈췄거나 작업 폴더 남은 공간이 모자라거나 쓸 수 없으면 503 이라 unhealthy |
| 태그 고정(버전 표류 막기) | 바탕 이미지 `miniforge3:26.9.4-2`, deno SHA-256·VidDub 커밋과 가중치 커밋·핵심 파이썬 패키지 판 고정 |
