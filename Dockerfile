# dub-pipe 실행 환경. 코드와 설정은 compose.yaml 이 /app 에 마운트한다.
#   GPU(CUDA 12.8): docker compose build
#   CPU:            docker build --build-arg DEVICE=cpu -t dubpipe .
FROM python:3.11-slim-bookworm

ARG DEVICE=gpu

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg curl ca-certificates build-essential libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# Context Agent 와 claude 번역 백엔드가 부르는 Claude Code CLI
RUN curl -fsSL https://claude.ai/install.sh | bash
ENV PATH=/root/.local/bin:$PATH \
    DISABLE_AUTOUPDATER=1 \
    PYTHONUTF8=1 \
    PYTHONUNBUFFERED=1

# torch 와 audio-separator 는 cpu/gpu 판이 달라 여기서 고른다. whisperx 3.8.6 이 torch~=2.8.0 을 요구한다.
# GPU 판: insightface 가 CPU 판 onnxruntime 을 끌고 와서 onnxruntime-gpu 와 겹친다. CPU 판을 지우고 GPU 판을 다시 깐다.
WORKDIR /app
COPY requirements.txt .
RUN set -eux; \
    if [ "$DEVICE" = cpu ]; then idx=https://download.pytorch.org/whl/cpu; sep=cpu; \
    else idx=https://download.pytorch.org/whl/cu128; sep=gpu; fi; \
    pip install --no-cache-dir torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url "$idx"; \
    pip install --no-cache-dir -r requirements.txt "audio-separator[$sep]==0.49.0"; \
    if [ "$DEVICE" != cpu ]; then \
      pip uninstall -y onnxruntime; \
      pip install --no-cache-dir --force-reinstall --no-deps onnxruntime-gpu; \
    fi; \
    python -c "import torch, whisperx, insightface, onnxruntime as o; print('ok', torch.__version__, o.get_available_providers())"

# whisperX(ctranslate2)와 onnxruntime-gpu 가 torch 와 함께 깔린 CUDA·cuDNN 라이브러리를 찾게 한다(CPU 판에서는 없는 경로라 무시됨).
ENV NV=/usr/local/lib/python3.11/site-packages/nvidia
ENV LD_LIBRARY_PATH=$NV/cublas/lib:$NV/cudnn/lib:$NV/cuda_runtime/lib:$NV/cufft/lib:$NV/curand/lib

COPY . .
ENTRYPOINT ["python", "main.py"]
