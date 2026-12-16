# 도커로 실행하기

더빙 서버(server/)와 파이프라인(pipeline/) 전체를 도커 이미지 하나로 묶었다. 팀원은 이미지를 받고 `docker compose up` 한 줄로 같은 환경을 띄운다. 파이썬·CUDA·ffmpeg·yt-dlp·LatentSync 를 각자 설치하지 않아도 된다.

## 구성

| 서비스 | 하는 일 | 포트(호스트 127.0.0.1) | 켜는 법 |
|---|---|---|---|
| `dub` | 더빙 서버(크롬 확장이 부름), 작업 실행기, 입모양 합성. GPU 사용 | 8765 | `docker compose up -d` |

이미지 안의 conda 환경은 넷이다. torch·transformers·CUDA 판이 서로 달라 한 환경에 넣을 수 없어서 나눴다.

| conda 환경 | 파이썬 | torch | 쓰는 곳 | 정의 파일 |
|---|---|---|---|---|
| `dub`(기본) | 3.11 | 2.11.0 cu128 | 서버·에이전트, 받기·번역·섞기 | `docker/conda/dub.yml` |
| `front` | 3.11 | 2.8.0 cu128 | 분리(Mel-Band RoFormer)·받아쓰기(WhisperX) | `docker/conda/front.yml` |
| `moss` | 3.12 | 2.9.1 cu128 | 목소리 합성(MOSS-TTS 4B) | `docker/conda/moss.yml` |
| `latentsync` | 3.10 | 2.5.1 cu121 | 입모양 합성(LatentSync 1.5), 얼굴 전처리 | `docker/conda/latentsync.yml` |

주요 패키지 판은 개발 PC 에서 실제로 돌린 가상환경 기준으로 고정했다(`*-requirements.txt`). `latentsync` 는 전체 버전을, `dub` 은 `yt-dlp[default]` extras 를 제외한 전체 버전을, `front`·`moss` 는 핵심 패키지 버전을 지정한다.

## 준비물

- **윈도**: Docker Desktop(WSL 2 기반)과 NVIDIA 드라이버. 확인 명령 `docker run --rm --gpus all ubuntu nvidia-smi` 에 그래픽카드가 나오면 된다.
- **리눅스**: Docker Engine 과 NVIDIA Container Toolkit.
- 그래픽카드 메모리 12GB 이상 권장(MOSS-TTS 4B 가중치 약 7.8GiB, 입모양 LatentSync 약 3.6GB, 단계별로 따로 씀).
- 디스크: 이미지와 모델 캐시를 합쳐 약 35~55GB(`lipsync` 기본 약 35GB, `DUB_FETCH_MODELS=all` 포함 약 55GB).
- Claude API 키(번역·대화 에이전트가 씀, [Claude Console](https://console.anthropic.com)).

## 처음 한 번

1. 저장소를 받는다(`compose.yaml` 이 필요하다).
2. 저장소 루트에 `.env` 파일을 만들고 `ANTHROPIC_API_KEY=키` 를 적는다. `.env` 는 git 과 이미지에 들어가지 않는다.
3. 이미지를 받는다: `docker compose pull`. 레지스트리에 아직 없거나 직접 만들려면 `docker compose build`(약 30~60분).
4. 켠다: `docker compose up -d`. 첫 실행은 입모양 가중치(약 5.5GB)를 받은 뒤 서버가 뜬다. `docker compose logs -f dub` 에 `더빙 서버 준비` 가 나오고 `docker compose ps` 의 상태가 `healthy` 면 준비된 것이다.
5. 크롬 확장은 예전과 같다. `chrome://extensions` 에서 개발자 모드를 켜고 `extension` 폴더를 올린다. 서버 주소는 기본값(127.0.0.1:8765) 그대로 둔다.

첫 작업 때 목소리(MOSS-TTS 4B)·받아쓰기·분리 모델(약 19GB)을 받느라 오래 걸린다. 시연 전에 미리 받아 두려면 `.env` 에 `DUB_FETCH_MODELS=all` 을 넣고 다시 켠다.

## 컨테이너 안에서 conda 쓰기

```bash
docker compose exec dub bash                 # 들어가면 dub 환경이 켜져 있다(비-root dubapp)
conda env list                               # dub, front, moss, latentsync
conda activate latentsync                    # 입모양 쪽 환경(GPU 실행 시 /usr/local/bin/latentsync-python 권장)
```

- 컨테이너는 비-root(`dubapp`)로 실행되어 `/opt/conda` 가 읽기 전용이다. 패키지를 바꾸려면 `docker/conda/*-requirements.txt` 를 고치고 `docker compose up -d --build` 로 이미지를 다시 만든다.
- 이미지 없이 리눅스에서 conda 로 바로 만들 때는 `docker/conda/{dub,front,moss,latentsync}.yml` 네 환경을 모두 만든다(`conda env create -f docker/conda/<환경>.yml`).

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
| `jobs` | `/data/jobs` | 작업 폴더(결과 영상, 대본, 대화, 시작 전 대화의 장기 기억) |
| `cache` | `/data/cache` | Hugging Face·torch·RoFormer·NLTK 모델 캐시(MOSS-TTS, WhisperX, RoFormer, VAE) |
| `latentsync` | `/opt/LatentSync/checkpoints` | LatentSync 1.5 가중치, 얼굴 검출 모델 |

컨테이너는 보안을 위해 비-root 사용자(`dubapp`, UID 1000)로 실행된다. 예전 root 기반 이미지에서 쓰던 볼륨을 그대로 이어 쓸 때 권한 오류가 나면 한 번만 아래 명령으로 소유권을 맞춘 뒤 다시 켠다.

```bash
docker compose run --rm -u root --entrypoint sh dub -c 'chown -R 1000:1000 /data/jobs /data/cache /opt/LatentSync/checkpoints'
```

결과 영상은 결과 화면의 파일 받기 링크로 받거나 `docker compose cp dub:/data/jobs/<작업 id>/result_ls.mp4 .` 로 꺼낸다.

## 접근 범위(바꾸지 말 것)

- `compose.yaml` 의 포트는 `"127.0.0.1:8765:8765"` 처럼 **호스트의 127.0.0.1 에만** 연다. 이 서버에는 로그인이 없어서, 앞의 `127.0.0.1:` 을 지우면 같은 망의 누구나 작업을 넣고 결과를 볼 수 있다.
- 서버는 compose 가 주는 `DUBAPP_LOOPBACK_PUBLISHED=1` 이 있을 때만 컨테이너 밖 요청을 받는다. 그래서 `docker run -p 8765:8765 ...` 처럼 compose 없이 켜면 요청이 403 으로 막힌다. 꼭 compose 로 켠다.
- **노트북에서 Tailscale 원격 접속(권장: 사이드카 모드 `compose.tailscale.yaml`)**:
  `tailscale/tailscale` 사이드카 컨테이너와 네트워크를 공유하고 LocalAPI 유닉스 소켓(`/var/run/tailscale/tailscaled.sock`)으로 **같은 Tailscale 계정(태그 없는 개인 계정)·MagicDNS Host 검증**을 컨테이너 안에서도 그대로 수행한다.
  ```powershell
  # 1) 실행 (이 PC 의 127.0.0.1:8765 와 Tailscale 망 둘 다 지원, 공유기 LAN 은 차단)
  docker compose -f compose.yaml -f compose.tailscale.yaml up -d

  # 2) 처음 한 번 로그인 (.env 에 태그 없는 TS_AUTHKEY 를 넣지 않은 경우)
  docker compose -f compose.yaml -f compose.tailscale.yaml exec tailscale tailscale up --accept-dns=false

  # 3) 노트북 접속 주소 확인 ('[Tailscale] 계정 ...' 아래 MagicDNS 주소와 /extension.zip 안내 출력)
  docker compose -f compose.yaml -f compose.tailscale.yaml logs -f dub
  ```
  노트북 크롬에서는 로그에 뜬 `http://<DUB_TS_HOSTNAME>.<tailnet>.ts.net:8765/extension.zip` 을 받아 압축을 풀어 올리면 별도 설정 없이 바로 연결된다.
- *(대안, 계정 검사 없음)* 사이드카 없이 기본 `compose.yaml` 만 쓸 때는 이 PC 에서 `tailscale serve --bg --tcp 8765 tcp://127.0.0.1:8765` 를 실행하고 확장 ⚙ 에 이 PC 의 Tailscale 숫자 주소(`100.x.x.x`)를 넣는다. 이 방식은 같은 계정 여부를 검사하지 못하므로 Tailscale 망에서 이 PC 에 닿는 기기가 모두 쓸 수 있다. 끄기: `tailscale serve --tcp=8765 off`.

## 막힐 때

- **포트가 이미 쓰임**: 이 PC 에서 다른 프로그램(도커 없이 켠 더빙 서버 등)이 8765 를 쓰고 있으면 겹친다. 하나를 끄거나 `.env` 의 `DUB_PORT` 를 바꾸고 크롬 확장 설정(`chrome://extensions` → 이 확장의 **세부정보** → **확장 프로그램 옵션**)의 서버 주소도 같이 바꾼다.
- **API 키 오류**: 대화창에 'API 키가 없습니다'나 'Claude API 키가 맞지 않습니다'가 나오면 `.env` 의 `ANTHROPIC_API_KEY` 를 확인하고 `docker compose up -d` 로 다시 켠다(`.env` 는 켤 때 읽는다).
- **유튜브 받기 403**: yt-dlp 가 낡은 것이다. `docker/conda/dub-requirements.txt` 의 `yt-dlp` 판을 올리고 다시 만든다.
- **403 "docker compose 로 켜 주세요"**: compose 없이 `docker run` 으로 켠 것이다. 위 "접근 범위" 참고.

## 강의 내용과 대응

| Day 5 에서 배운 것 | 여기서 |
|---|---|
| 이미지 · 컨테이너 · 볼륨 · 네트워크 | 이미지 하나, 서비스 하나(dub), 볼륨 셋(jobs·cache·latentsync) |
| 레이어 캐시(의존성 먼저, 코드 나중) | 환경 정의 파일을 먼저 복사해 conda 환경을 만들고, 자주 판을 올리는 deno 는 따로 단계에서 받아 환경 뒤에 복사, 코드는 맨 끝 |
| 멀티 스테이지 빌드 | `tools`·`latentsync-src` 단계에서 받고 `full` 대상이 복사해 씀 |
| `.dockerignore` | `.env`, 작업 폴더, 모델, 로컬 가상환경을 이미지에서 뺌 |
| 비밀은 환경변수로 | API 키는 `.env` 로 넣고 이미지에 굽지 않음 |
| 공개는 진입점만 | 8765 만, 그것도 호스트의 127.0.0.1 에만. compose 없이 켜면 닫힌 채로 뜸 |
| 시작과 준비는 다름, healthcheck | `/api/health` 응답으로 healthy 판정 |
| 태그 고정(버전 표류 막기) | 바탕 이미지 `miniforge3:26.9.4-2`, deno SHA-256·LatentSync 커밋·핵심 파이썬 패키지 판 고정 |
