# syntax=docker/dockerfile:1
# 한국어 더빙 서버(server/) 실행 환경 이미지.
# conda 환경 네 개를 미리 만들어 둔다(torch·transformers 판이 서로 달라 한 환경에 못 넣음).
#   dub         파이썬 3.11, torch 2.11 cu128: 받기·번역·섞기, 서버와 에이전트
#   front       파이썬 3.11, torch 2.8 cu128: 분리(Mel-Band RoFormer)·받아쓰기(WhisperX large-v3-turbo + 낱말 정렬)
#   moss        파이썬 3.12, torch 2.9.1 cu128, transformers 5.0: 목소리 합성(MOSS-TTS 4B)
#   viddub      파이썬 3.11, torch 2.7.1 cu128, transformers 4.56.2: 입모양 합성(VidDub)
# 대상(target) full: GPU 로 더빙 전체(compose 의 dub 서비스)
# 레이어 순서: 오래 걸리고 잘 안 바뀌는 것(시스템 패키지, conda 환경) 먼저, 자주 바뀌는 것은 뒤에.
#   deno·VidDub 코드는 따로 단계(tools, viddub-src)에서 받아 두고 conda 환경 뒤에 복사한다.
#   그래서 이 판들을 올려도 conda 환경은 다시 만들지 않고, 코드만 고치면 마지막 COPY 만 다시 한다.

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
# yt-dlp 가 유튜브의 JS 확인을 풀 때 쓰는 런타임. 받은 파일은 판마다 고정한 해시로 확인한다
ARG DENO_VERSION=v2.9.8
ARG DENO_SHA256=e890975bc2549807bbcc0b584ffafda72cc7c93349dd99c80483dd784f6c4609
RUN curl -fsSL -o /tmp/deno.zip \
      "https://github.com/denoland/deno/releases/download/${DENO_VERSION}/deno-x86_64-unknown-linux-gnu.zip" \
 && echo "${DENO_SHA256}  /tmp/deno.zip" | sha256sum -c - \
 && unzip -q /tmp/deno.zip -d /usr/local/bin && rm /tmp/deno.zip && deno --version

# ---------------------------------------------------------------- VidDub 코드(고정 커밋 + ko-sync-dub 패치)
FROM base AS viddub-src
ARG VIDDUB_COMMIT=175ec80a7b02292c0d374f2c9cdc4374cc1efea8
COPY pipeline/lipsync/viddub/ko-sync-dub.patch /tmp/ko-sync-dub.patch
# 가중치는 볼륨 /opt/VidDub/weights 에 받는다.
RUN apt-get update \
 && apt-get install -y --no-install-recommends patch \
 && rm -rf /var/lib/apt/lists/* \
 && mkdir -p /opt/VidDub \
 && curl -fsSL "https://github.com/LAW1223/VidDub/archive/${VIDDUB_COMMIT}.tar.gz" \
    | tar xz --strip-components=1 -C /opt/VidDub \
 && patch -d /opt/VidDub -p1 --batch --forward < /tmp/ko-sync-dub.patch \
 && rm -f /tmp/ko-sync-dub.patch \
 && mkdir -p /opt/VidDub/weights

# ---------------------------------------------------------------- GPU 더빙 전체
FROM base AS full

# opencv·mediapipe 는 libGL 이 있어야 뜬다. build-essential 은 C/C++ 확장을 컴파일하는 층(front)에서만 설치·제거한다.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# 1) viddub 환경(입모양 합성 — mediapipe 가 GUI opencv 를 함께 끌고 오므로 headless 판으로 정리)
COPY docker/conda/viddub.yml docker/conda/viddub-requirements.txt /build/docker/conda/
RUN --mount=type=cache,target=/root/.cache/pip \
    conda env create -f /build/docker/conda/viddub.yml \
 && /opt/conda/envs/viddub/bin/pip uninstall -y opencv-contrib-python opencv-python \
 && /opt/conda/envs/viddub/bin/pip install --force-reinstall --no-deps opencv-contrib-python-headless==4.11.0.86 \
 && conda clean -afy

# 2) moss 환경(목소리 합성)
COPY docker/conda/moss.yml docker/conda/moss-requirements.txt /build/docker/conda/
RUN --mount=type=cache,target=/root/.cache/pip \
    conda env create -f /build/docker/conda/moss.yml \
 && conda clean -afy

# 3) front 환경(분리·받아쓰기 — audio-separator 의 Linux diffq Cython 빌드를 위해 같은 층에서 build-essential 설치·제거)
COPY docker/conda/front.yml docker/conda/front-requirements.txt /build/docker/conda/
RUN --mount=type=cache,target=/root/.cache/pip \
    apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && conda env create -f /build/docker/conda/front.yml \
 && conda clean -afy \
 && apt-get purge -y --auto-remove build-essential \
 && rm -rf /var/lib/apt/lists/*

# 4) dub 환경
COPY docker/conda/dub.yml docker/conda/dub-requirements.txt /build/docker/conda/
RUN --mount=type=cache,target=/root/.cache/pip \
    conda env create -f /build/docker/conda/dub.yml \
 && conda clean -afy \
 && rm -rf /build

# 기본 파이썬은 dub 환경. viddub·front·moss 환경은 docker/viddub-python·front-python·moss-python 이
# 자기 CUDA 라이브러리 경로(LD_LIBRARY_PATH)를 맞춰 끼운 뒤 실행한다(전역 LD_LIBRARY_PATH 는 두지 않아
# 대화형 conda activate 시 다른 CUDA 판과 충돌하지 않는다).
# 모델 캐시(HF·torch·RoFormer·WhisperX nltk punkt_tab·models)는 비-root 도 접근 가능한 /data/cache 볼륨에 둔다.
# 보낸 쪽 검사를 푸는 DUBAPP_LOOPBACK_PUBLISHED 는 여기 넣지 않는다(compose.yaml 에만, compose 없이 켜면 닫힌 채로 뜸).
ENV PATH=/opt/conda/envs/dub/bin:$PATH \
    DUBAPP_CONTAINER=1 \
    DUBAPP_JOBS_DIR=/data/jobs \
    DUBAPP_MODELS_DIR=/data/cache/models \
    DUBAPP_VIDDUB_DIR=/opt/VidDub \
    DUBAPP_VIDDUB_PY=/usr/local/bin/viddub-python \
    DUBAPP_VIDDUB_WEIGHTS=/opt/VidDub/weights \
    VIDDUB_DIR=/opt/VidDub \
    VIDDUB_WEIGHT_ROOT=/opt/VidDub/weights \
    DUBAPP_MOSS_PY=/usr/local/bin/moss-python \
    DUBAPP_FRONT_PY=/usr/local/bin/front-python \
    XDG_CACHE_HOME=/data/cache \
    HF_HOME=/data/cache/huggingface \
    TORCH_HOME=/data/cache/torch \
    DUBAPP_SEPARATOR_MODELS=/data/cache/audio-separator \
    NLTK_DATA=/data/cache/nltk_data

# 비-root 실행 사용자(dubapp, UID/GID 1000) 생성 및 대화형 셸(docker compose exec dub bash) 기본 conda 환경 활성화
# Ubuntu 24.04 기반 이미지에는 기본 ubuntu(1000:1000) 계정이 있어 기존 1000 계정을 정리한 뒤 생성한다.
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

# 6) 코드(가장 자주 바뀜). 필요한 폴더만 넣는다(.dockerignore 가 그 안의 비밀·작업 폴더를 한 번 더 뺀다)
COPY server /app/server
COPY pipeline /app/pipeline
COPY extension /app/extension
COPY docker /app/docker
# 윈도에서 받은 저장소(줄 끝 CRLF)로 빌드해도 셸 스크립트가 돌게 줄 끝을 고친다
RUN sed -i 's/\r$//' /app/docker/entrypoint.sh /app/docker/viddub-python /app/docker/moss-python /app/docker/front-python \
 && install -m 755 /app/docker/viddub-python /usr/local/bin/viddub-python \
 && install -m 755 /app/docker/moss-python /usr/local/bin/moss-python \
 && install -m 755 /app/docker/front-python /usr/local/bin/front-python \
 && chmod 755 /app/docker/entrypoint.sh \
 && mkdir -p /data/jobs /data/cache/models /opt/VidDub/weights \
 && chown -R dubapp:dubapp /data /opt/VidDub/weights

USER dubapp
EXPOSE 8765
ENTRYPOINT ["/usr/bin/tini", "--", "/app/docker/entrypoint.sh"]
CMD ["python", "-X", "utf8", "/app/server/server.py"]
