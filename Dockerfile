# syntax=docker/dockerfile:1
# 한국어 더빙 서버(server/) 실행 환경 이미지.
# conda 환경 여섯 개를 미리 만들어 둡니다(torch·transformers 판이 서로 달라 한 환경에 못 넣음).
#   dub         파이썬 3.11, torch 2.11 cu128: 받기·번역·섞기, 서버
#   front       파이썬 3.11, torch 2.8 cu128: 분리(Mel-Band RoFormer)·받아쓰기(WhisperX large-v3-turbo + 낱말 정렬)
#   dubsel      파이썬 3.10, torch 2.9 cu128, numpy 1.26: 발화 덩어리 나누기(dubsel, Gemini·CometKiwi)
#   moss        파이썬 3.12, torch 2.9.1 cu128, transformers 5.0: 목소리 합성(MOSS-TTS 4B)
#   viddub      파이썬 3.11, torch 2.7.1 cu128: 입모양 합성(VidDub 2스텝)
#   diar        파이썬 3.12, torch 2.9.1 cu128, NeMo Speech 고정 커밋: 화자 분리(Nemotron 3 Diarization)
# 대상(target) full: GPU 로 더빙 전체(compose 의 dub 서비스)
# 레이어 순서: 오래 걸리고 잘 안 바뀌는 것(시스템 패키지, conda 환경) 먼저, 자주 바뀌는 것은 뒤에.
#   deno·VidDub 코드는 따로 단계(tools, viddub-src)에서 받아 두고 conda 환경 뒤에 복사합니다.
#   그래서 이 판들을 올려도 conda 환경은 다시 만들지 않고, 코드만 고치면 마지막 COPY 만 다시 합니다.

ARG MINIFORGE_TAG=26.9.4-2

# ---------------------------------------------------------------- 공통 바탕
FROM condaforge/miniforge3:${MINIFORGE_TAG} AS base
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    TZ=Asia/Seoul \
    PYTHONUTF8=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DISABLE_AUTOUPDATER=1 \
    HF_HUB_DISABLE_TELEMETRY=1

# ffmpeg(영상·소리 처리), tini(자식 프로세스를 거두는 PID 1)
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg tini curl ca-certificates unzip \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# ---------------------------------------------------------------- 받아 오는 도구(판을 자주 올림)
FROM base AS tools
# yt-dlp 가 유튜브의 JS 확인을 풀 때 쓰는 런타임. 받은 파일은 판마다 고정한 해시로 확인합니다
ARG DENO_VERSION=v2.9.8
ARG DENO_SHA256=e890975bc2549807bbcc0b584ffafda72cc7c93349dd99c80483dd784f6c4609
RUN curl -fsSL -o /tmp/deno.zip \
      "https://github.com/denoland/deno/releases/download/${DENO_VERSION}/deno-x86_64-unknown-linux-gnu.zip" \
 && echo "${DENO_SHA256}  /tmp/deno.zip" | sha256sum -c - \
 && unzip -q /tmp/deno.zip -d /usr/local/bin && rm /tmp/deno.zip && deno --version

# ---------------------------------------------------------------- VidDub 코드(고정 커밋 + 장면별 합성 패치)
FROM base AS viddub-src
ARG VIDDUB_COMMIT=175ec80a7b02292c0d374f2c9cdc4374cc1efea8
COPY pipeline/lipsync/viddub/ko-sync-dub.patch /tmp/ko-sync-dub.patch
# 가중치는 여기 두지 않고 볼륨 cache 의 /data/cache/viddub 에 받습니다
RUN mkdir -p /opt/VidDub \
 && curl -fsSL "https://github.com/LAW1223/VidDub/archive/${VIDDUB_COMMIT}.tar.gz" \
    | tar xz --strip-components=1 -C /opt/VidDub \
 && cd /opt/VidDub \
 && git apply /tmp/ko-sync-dub.patch \
 && test -f scripts/infer_shots.py

# ---------------------------------------------------------------- GPU 더빙 전체
FROM base AS full

# opencv 는 libGL 이 있어야 뜹니다. build-essential 은 C/C++ 확장을 컴파일하는 층(front)에서만 설치·제거합니다.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# 1) viddub 환경(입모양 합성)
COPY docker/conda/viddub.yml docker/conda/viddub-requirements.txt /build/docker/conda/
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=cache,target=/opt/conda/pkgs,sharing=locked \
    conda env create -f /build/docker/conda/viddub.yml \
 && conda clean -y --index-cache --tempfiles

# 2) moss 환경(목소리 합성)
COPY docker/conda/moss.yml docker/conda/moss-requirements.txt /build/docker/conda/
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=cache,target=/opt/conda/pkgs,sharing=locked \
    conda env create -f /build/docker/conda/moss.yml \
 && conda clean -y --index-cache --tempfiles

# 3) front 환경(분리·받아쓰기 — audio-separator 의 Linux diffq Cython 빌드를 위해 같은 층에서 build-essential 설치·제거)
COPY docker/conda/front.yml docker/conda/front-requirements.txt /build/docker/conda/
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=cache,target=/opt/conda/pkgs,sharing=locked \
    apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && conda env create -f /build/docker/conda/front.yml \
 && conda clean -y --index-cache --tempfiles \
 && apt-get purge -y --auto-remove build-essential \
 && rm -rf /var/lib/apt/lists/*

# 3-0) diar 환경(화자 분리 — NeMo 를 git 커밋으로 설치. 의존성 중 C 확장을 빌드할 때를 위해 같은 층에서 build-essential 설치·제거)
# gcc·libc6-dev 는 남깁니다: NeMo 가 실행 중 torch.compile(triton)로 GPU 코드를 만들 때 C 컴파일러가 필요합니다
COPY docker/conda/diar.yml docker/conda/diar-requirements.txt /build/docker/conda/
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=cache,target=/opt/conda/pkgs,sharing=locked \
    apt-get update \
 && apt-get install -y --no-install-recommends build-essential git libsndfile1 gcc libc6-dev \
 && conda env create -f /build/docker/conda/diar.yml \
 && conda clean -y --index-cache --tempfiles \
 && apt-get purge -y --auto-remove build-essential \
 && rm -rf /var/lib/apt/lists/*

# 3-1) dubsel 환경(발화 덩어리 나누기 — Python 3.10·numpy 2 미만. g2pk 의 python-mecab-ko 를 빌드할 때를 위해 같은 층에서
#      build-essential 설치·제거)
COPY docker/conda/dubsel.yml docker/conda/dubsel-requirements.txt /build/docker/conda/
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=cache,target=/opt/conda/pkgs,sharing=locked \
    apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && conda env create -f /build/docker/conda/dubsel.yml \
 && conda clean -y --index-cache --tempfiles \
 && apt-get purge -y --auto-remove build-essential \
 && rm -rf /var/lib/apt/lists/*

# 4) dub 환경
COPY docker/conda/dub.yml docker/conda/dub-requirements.txt /build/docker/conda/
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=cache,target=/opt/conda/pkgs,sharing=locked \
    conda env create -f /build/docker/conda/dub.yml \
 && conda clean -y --index-cache --tempfiles \
 && rm -rf /build

# 기본 파이썬은 dub 환경. viddub·front·moss·diar 환경은 docker/viddub-python·front-python·moss-python·diar-python 이
# 자기 CUDA 라이브러리 경로(LD_LIBRARY_PATH)를 맞춰 끼운 뒤 실행합니다(전역 LD_LIBRARY_PATH 는 두지 않아
# 대화형 conda activate 시 다른 CUDA 판과 충돌하지 않습니다).
# 모델 캐시(HF·torch·RoFormer·WhisperX nltk punkt_tab·models)는 비-root 도 접근 가능한 /data/cache 볼륨에 둡니다.
# 보낸 쪽 검사를 푸는 DUBAPP_LOOPBACK_PUBLISHED 는 여기 넣지 않습니다(compose.yaml 에만, compose 없이 켜면 닫힌 채로 뜸).
ENV PATH=/opt/conda/envs/dub/bin:$PATH \
    DUBAPP_JOBS_DIR=/data/jobs \
    DUBAPP_MODELS_DIR=/data/cache/models \
    DUBAPP_VIDDUB_DIR=/opt/VidDub \
    DUBAPP_VIDDUB_PY=/usr/local/bin/viddub-python \
    DUBAPP_VIDDUB_WEIGHTS=/data/cache/viddub \
    DUBAPP_MOSS_PY=/usr/local/bin/moss-python \
    DUBAPP_FRONT_PY=/usr/local/bin/front-python \
    DUBAPP_DUBSEL_PY=/usr/local/bin/dubsel-python \
    DUBAPP_DIAR_PY=/usr/local/bin/diar-python \
    XDG_CACHE_HOME=/data/cache \
    HF_HOME=/data/cache/huggingface \
    TORCH_HOME=/data/cache/torch \
    DUBAPP_SEPARATOR_MODELS=/data/cache/audio-separator \
    NLTK_DATA=/data/cache/nltk_data

# 비-root 실행 사용자(dubapp, UID/GID 1000) 생성 및 대화형 셸(docker compose exec dub bash) 기본 conda 환경 활성화
# Ubuntu 24.04 기반 이미지에는 기본 ubuntu(1000:1000) 계정이 있어 기존 1000 계정을 정리한 뒤 생성합니다.
RUN if old_user=$(getent passwd 1000 | cut -d: -f1) && [ -n "$old_user" ] && [ "$old_user" != "dubapp" ]; then \
      userdel -r "$old_user" 2>/dev/null || true; \
      if id -u "$old_user" >/dev/null 2>&1; then userdel "$old_user"; fi; \
    fi \
 && if old_group=$(getent group 1000 | cut -d: -f1) && [ -n "$old_group" ] && [ "$old_group" != "dubapp" ]; then \
      groupdel "$old_group"; \
    fi \
 && (getent group dubapp >/dev/null || groupadd --gid 1000 dubapp) \
 && (id -u dubapp >/dev/null 2>&1 || useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash dubapp) \
 && /opt/conda/bin/conda init bash > /dev/null \
 && echo "conda activate dub" >> /root/.bashrc \
 && su - dubapp -c "/opt/conda/bin/conda init bash > /dev/null" \
 && echo "conda activate dub" >> /home/dubapp/.bashrc

# 5) 받아 둔 도구와 VidDub 코드
COPY --from=tools /usr/local/bin/deno /usr/local/bin/deno
COPY --from=viddub-src /opt/VidDub /opt/VidDub

# 6) 코드(가장 자주 바뀜). 필요한 폴더만 넣습니다(.dockerignore 가 그 안의 비밀·작업 폴더를 한 번 더 뺍니다)
COPY server /app/server
COPY extension /app/extension
COPY pipeline /app/pipeline
COPY docker /app/docker
# 윈도에서 받은 저장소(줄 끝 CRLF)로 빌드해도 셸 스크립트가 돌게 줄 끝을 고칩니다
RUN sed -i 's/\r$//' /app/docker/entrypoint.sh /app/docker/viddub-python /app/docker/moss-python /app/docker/front-python \
    /app/docker/dubsel-python /app/docker/diar-python \
 && install -m 755 /app/docker/viddub-python /usr/local/bin/viddub-python \
 && install -m 755 /app/docker/diar-python /usr/local/bin/diar-python \
 && install -m 755 /app/docker/moss-python /usr/local/bin/moss-python \
 && install -m 755 /app/docker/front-python /usr/local/bin/front-python \
 && install -m 755 /app/docker/dubsel-python /usr/local/bin/dubsel-python \
 && chmod 755 /app/docker/entrypoint.sh \
 && mkdir -p /data/jobs /data/cache/models /data/cache/dubsel \
 && ln -sfn /data/cache/dubsel /app/pipeline/dubsel/dubsel_service/.cache \
 && chown -R dubapp:dubapp /data

USER dubapp
EXPOSE 8765
ENTRYPOINT ["/usr/bin/tini", "-g", "--", "/app/docker/entrypoint.sh"]
CMD ["python", "-X", "utf8", "/app/server/server.py"]
