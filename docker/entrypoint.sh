#!/usr/bin/env bash
# 컨테이너 시작: 모델 가중치가 볼륨에 없으면 먼저 받고(다음부터는 건너뜀) 명령을 실행한다.
#   DUB_FETCH_MODELS=lipsync  립싱크 가중치만(기본, 약 5.5GB)
#   DUB_FETCH_MODELS=all      분리·받아쓰기·목소리·자막 검색 모델까지 미리(첫 작업이 빨라짐, 약 19GB 더)
#   DUB_FETCH_MODELS=none     받지 않음(첫 작업 때 그 자리에서 받음)
set -uo pipefail

# root 로 기동된 경우 볼륨 소유권을 정리한 뒤 비-root(dubapp)로 권한을 낮춰 이어서 실행한다
if [ "$(id -u)" -eq 0 ] && id -u dubapp >/dev/null 2>&1; then
  for dir in /data/jobs /data/cache /opt/LatentSync/checkpoints; do
    if [ -d "$dir" ] && ! chown -R dubapp:dubapp "$dir"; then
      echo "[오류] $dir 볼륨 소유권 변경에 실패했습니다. 마운트 권한(읽기 전용 여부 등)을 확인하세요." >&2
      exit 1
    fi
  done
  HOME=/home/dubapp USER=dubapp LOGNAME=dubapp exec setpriv \
    --reuid="$(id -u dubapp)" --regid="$(id -g dubapp)" --init-groups --inh-caps=-all -- "$0" "$@"
fi

# 예전 root 소유 볼륨(하위 디렉터리·SQLite/로그 파일 포함)을 그대로 이어 쓴 경우 명확한 복구 명령을 안내한다
# (현재 사용자 소유의 0444/0555 읽기 전용 캐시 항목은 오탐하지 않도록 타 사용자 소유의 쓰기 불가 항목만 검사)
my_uid="$(id -u)"
for dir in /data/jobs /data/cache /opt/LatentSync/checkpoints; do
  if [ -d "$dir" ]; then
    bad=$(find "$dir" \( -type d -o -type f \) ! -user "$my_uid" ! -writable -print -quit 2>/dev/null || true)
    if [ ! -w "$dir" ] || [ -n "$bad" ]; then
      target="${bad:-$dir}"
      echo "[오류] $target 쓰기 권한이 없습니다(예전 root 볼륨 업그레이드). 한 번만 아래 명령으로 소유권을 맞춘 뒤 다시 켜세요:" >&2
      echo "  docker compose run --rm -u root --entrypoint sh dub -c 'chown -R 1000:1000 /data/jobs /data/cache /opt/LatentSync/checkpoints'" >&2
      exit 1
    fi
  fi
done

what="${DUB_FETCH_MODELS:-lipsync}"
case "$what" in
  lipsync|all|none) ;;
  *)
    echo "[오류] DUB_FETCH_MODELS 값('$what')이 올바르지 않습니다(lipsync, all, none 중 하나)." >&2
    exit 1
    ;;
esac
if [ "$what" != "none" ]; then
  python -X utf8 /app/docker/fetch_models.py --what "$what" &
  fetch_pid=$!
  trap 'kill -TERM "$fetch_pid" 2>/dev/null || true; wait "$fetch_pid" 2>/dev/null || true; exit 143' TERM
  # 비대화형 셸 백그라운드 프로세스는 SIGINT 를 무시(SIG_IGN)하므로 INT 수신 시 SIGTERM 으로 종료시킨다
  trap 'kill -TERM "$fetch_pid" 2>/dev/null || true; wait "$fetch_pid" 2>/dev/null || true; exit 130' INT
  wait "$fetch_pid"
  fetch_rc=$?
  trap - TERM INT
  if [ "$fetch_rc" -eq 130 ] || [ "$fetch_rc" -eq 143 ]; then
    exit "$fetch_rc"
  fi
  if [ "$fetch_rc" -ne 0 ]; then
    echo "[경고] 모델을 다 받지 못했습니다(exit $fetch_rc). 서버는 켜고, 빠진 모델은 작업할 때 다시 받습니다." >&2
  fi
fi
exec "$@"
