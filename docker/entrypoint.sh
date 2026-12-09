#!/usr/bin/env bash
# 컨테이너 시작: 모델 가중치가 볼륨에 없으면 먼저 받고(다음부터는 건너뜀) 명령을 실행한다.
#   DUB_FETCH_MODELS=lipsync  립싱크 가중치만(기본, 약 5.5GB)
#   DUB_FETCH_MODELS=all      분리·받아쓰기·목소리·자막 검색 모델까지 미리(첫 작업이 빨라짐, 약 10GB 더)
#   DUB_FETCH_MODELS=none     받지 않음(첫 작업 때 그 자리에서 받음)
set -uo pipefail

what="${DUB_FETCH_MODELS:-lipsync}"
if [ "$what" != "none" ]; then
  if ! python -X utf8 /app/docker/fetch_models.py --what "$what"; then
    echo "[경고] 모델을 다 받지 못했습니다. 서버는 켜고, 빠진 모델은 작업할 때 다시 받습니다." >&2
  fi
fi
exec "$@"
