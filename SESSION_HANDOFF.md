# 세션 인수인계 정리 (ko-sync-dub)

> 작성 시각: 2026-12-17 12:52 (KST)
> 목적: 새 세션에서 `D:\ko-sync-dub` 기준으로 지금까지의 작업 내역, 트러블슈팅, 도커/볼륨 상태를 바로 이어받기 위한 요약 문서입니다.
> *(개인 인수인계용 로컬 파일이므로 커밋 전 제외하거나 삭제하세요.)*

---

## 1. 작업 환경 및 저장소 현황

| 항목 | 내용 |
|---|---|
| OS / GPU | Windows 11, PowerShell 5.1, NVIDIA RTX 5060 Ti (16 GB VRAM, Blackwell `sm_120`) |
| 디스크 여유 공간 | `C:` 약 23 GB / `D:` 약 963 GB (Docker 가상 디스크 내부 여유 **863 GB**) |
| **작업 폴더 (현재 위치)** | `D:\ko-sync-dub` — 브랜치 `demo/tailscale` (`ea88499`, 깨끗한 최신 상태) |
| 이전 폴더 (정리 대상) | `D:\ko-dub\ko-sync-dub` (구 브랜치 미완료 병합 충돌 상태 — 새 작업은 `D:\ko-sync-dub` 기준 진행) |
| Tailscale 계정 | `inisw.03@gmail.com` |
| 현재 실행 중인 도커 서버 | `ko-sync-dub-dub-1` + `ko-sync-dub-tailscale-1` (정상 기동, `/api/health` `ok: true`) |
| 현재 Tailscale 접속 주소 | `http://ko-sync-dub-1.tailfacc9c.ts.net:8765` (`100.69.118.84`) |

---

## 2. `D:\ko-sync-dub` (`demo/tailscale` @ `ea88499`) 포함 사항

`ea88499`는 **`main` 최종판 + Tailscale 시연판 층**이 깔끔하게 합쳐진 상태입니다.

- **립싱크 VidDub 최종판**: LatentSync 1.5·LR-ASD·`face_prep` 전면 제거, VidDub 립싱크 + 장면 안 앞뒤 128프레임 마스크 적용 (`pipeline/lipsync/viddub/ko-sync-dub.patch`).
- **도커 전용 5개 conda 환경**: `dub`, `front`, `dubsel`(jsonschema 포함), `moss`, `viddub` (`windows-local`, LangGraph/에이전트 제거).
- **긴 대본 번역 자동 분할**: `pipeline/translate/translator.py` (`MAX_CHUNK_SEGS=50`, `split_chunks`, 앞 구간 맥락 전달).
- **서버 안정화**: `server/server.py` 클라이언트 조기 연결 종료 한 줄 안내 로그(`_log_disconnect`, 토큰 마스킹 포함), `server/access.py`·`server/pages.py` 분리.
- **Tailscale 도커 사이드카**: `compose.tailscale.yaml` + `server/remote.py` (LocalAPI 유닉스 소켓 `/var/run/tailscale/tailscaled.sock`으로 같은 계정·MagicDNS Host 검증, 짧은 이름 Host 거부, `DUBAPP_REMOTE=0` 끄기 지원).

---

## 3. 지금까지 해결한 주요 이슈 / 트러블슈팅 기록

1. **Tailscale ACL (`grants`) 타임아웃 해결**
   - `src`/`dst`에 `:8765`를 붙였던 잘못된 규칙을 수정해 `"src": ["inisw.03@gmail.com"]`, `"dst": ["inisw.03@gmail.com"]`, `"ip": ["tcp:8765"]`로 정상 연결 확인.
2. **긴 영상 번역 `max_tokens` 실패 해결**
   - 25분 영상(233문장)이 단일 호출에서 잘리던 문제를 50문장/6000자 구간 분할 + 앞 구간 맥락 전달로 해결.
3. **클라이언트 조기 연결 종료(`BrokenPipeError`) 로그 개선**
   - 노트북 폴링 중 연결이 끊겨도 서버 작업은 정상 계속되며, 트레이스백 대신 한 줄 안내 로그(`_log_disconnect`)로 표시.
4. **비-root 도커 업그레이드 볼륨 권한 오류 (`/data/jobs 쓰기 권한이 없습니다`)**
   - 예전 `root` 컨테이너 볼륨을 비-root(`dubapp`, UID 1000) 이미지가 이어 쓰며 발생 → `chown -R 1000:1000 /data/jobs /data/cache /opt/VidDub/weights` 1회로 해결.
5. **사이드카 네트워크 네임스페이스 분리 (`Temporary failure in name resolution` / `Network is unreachable`)**
   - `tailscale` 컨테이너만 내부 재시작되면서 `dub`이 `lo`만 남은 옛 네임스페이스에 고립되어 가중치 다운로드 57% 시점에 중단됨.
   - `docker compose restart dub`으로 재연결해 해결(앞으로 PC 절전/재시작 뒤 비슷한 네트워크 오류가 나면 `dub`만 재시작하면 즉시 복구됨).
6. **`extension.zip`과 로컬 `extension/` 차이**
   - `Dockerfile`이 빌드 시점의 `extension/`을 이미지 안에 복사하므로, 코드 수정 후 재빌드 전에는 `/extension.zip`이 구버전으로 내려감.
   - 정상 차이는 zip 내부에 `extension/server.json` 추가 + `manifest.json` `host_permissions`에 서버 주소 추가 2가지뿐.

---

## 4. 현재 도커 자원 상태 (2026-12-17 12:52 기준)

- **실행 중 컨테이너**: `ko-sync-dub-dub-1`, `ko-sync-dub-tailscale-1` (`current: null`, 대기 중)
- **기존 볼륨 (`name: ko-sync-dub`으로 `D:\ko-sync-dub`에서도 그대로 공유됨)**
  - `ko-sync-dub_viddub`: **VidDub 가중치 약 25.5 GB 전부 다운로드 완료** (`AIPeanutman/VidDub` 5.5 GB + `Wan2.1-VACE-1.3B` 19 GB + `whisper-small` 1 GB)
  - `ko-sync-dub_cache`: MOSS-TTS·WhisperX·RoFormer 캐시
  - `ko-sync-dub_jobs`: 기존 더빙 작업 폴더
  - `ko-sync-dub_tailscale_state`: Tailscale 로그인 상태 (`ko-sync-dub-1.tailfacc9c.ts.net`, `100.69.118.84`)
  - **주의**: `docker compose down -v`는 절대 실행하지 말 것 (25.5 GB 가중치·로그인 상태 전부 삭제됨).

---

## 5. 새 세션 시작 시 바로 해야 할 일

1. **`D:\ko-sync-dub\.env` 준비** (`.env.example` 복사 후 키 채우기)
   - 필수: `ANTHROPIC_API_KEY=...`
   - `dubsel` 사용 시: `HF_TOKEN=...`, `GEMINI_API_KEY=...`
   - `.env.example`에 이미 아래 두 줄이 들어 있어 앞으로 `docker compose up -d` / `logs -f dub` / `down` 만으로 Tailscale까지 함께 동작함:
     ```env
     COMPOSE_PATH_SEPARATOR=,
     COMPOSE_FILE=compose.yaml,compose.tailscale.yaml
     ```
2. **새 클론(`ea88499`) 이미지 반영**
   - 현재 떠 있는 컨테이너는 이전 폴더(`d3ee316`) 기준 이미지이므로, `ea88499`(`dubsel` 환경 + 128프레임 립싱크 마스크 + 최신 확장)를 반영하려면 `D:\ko-sync-dub`에서 아래 실행:
     ```powershell
     docker compose up -d --build
     docker compose logs -f dub
     ```
   - 참고: `ko-sync-dub_viddub` 볼륨을 그대로 쓰므로 **25.5 GB VidDub 가중치는 다시 받지 않습니다.**
3. **RTX 5060 Ti 16 GB VRAM에서 VidDub 실제 추론 검증**
   - VidDub 공식 권장 VRAM이 16~20 GB+이므로(추론 상주 ~6.5~7 GB + 81프레임 활성화 메모리), 10~20초 짧은 영상으로 립싱크 켠 더빙을 돌려 CUDA OOM 없이 완료되는지 먼저 테스트.
   - OOM 발생 시 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 적용 또는 `encode_empty_text_context` CPU 우회 검토.
4. **Tailscale 기기 이름 및 노트북 확장 갱신 (선택)**
   - [Tailscale Admin](https://login.tailscale.com/admin/machines)에서 오프라인 `ko-sync-dub`(`100.68.85.62`)을 지우고 `ko-sync-dub-1` 이름을 `ko-sync-dub`으로 바꾸면 기존 주소 그대로 사용 가능.
   - 새 이미지 반영 후 노트북에서 `http://<Tailscale주소>:8765/extension.zip`을 다시 받아 확장 새로고침.
5. **보안·계약 주의**
   - `.env`는 절대 git 커밋 금지.
   - `pipeline/dubsel/dubsel_service/dubsel/**` 등은 팀원 계약 범위이므로 변경 전 확인 필요.
