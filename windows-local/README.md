# windows-local: 윈도 PC 에서 도커 없이 직접 돌리기

이 폴더는 이 PC 전용이다. 저장소 루트 `.gitignore` 의 `/windows-local/` 때문에 git 에 올라가지 않고, 제출본(도커 전용)에도 들어가지 않는다.
저장소 루트 바로 아래(`<저장소>\windows-local`)에 있어야 스크립트의 경로(`..\server`, `..\pipeline`, `..\.venv`, `..\third_party`)가 맞는다.

## 파일

| 파일 | 하는 일 |
|---|---|
| `1_install_dubapp.cmd` | 처음 한 번 설치(`scripts\setup.ps1`). 이미 된 것은 건너뛰므로 끊기면 다시 실행 |
| `2_run_dub_server.cmd` | 더빙 서버 켜기(창을 닫으면 꺼짐). 설치가 안 끝났거나 설치 판이 옛것이면 1번부터 부름 |
| `run_chat_dev_server_no_gpu.cmd` | GPU·모델 없이 채팅 에이전트만 개발하는 서버 |
| `allow_tailscale_firewall.cmd` | 노트북(Tailscale)에서 이 PC 서버를 부를 수 있게 방화벽 규칙 하나 추가(관리자 권한, 처음 한 번) |
| `local.cmd.example` | 이 PC 만의 설정 본보기. `local.cmd` 로 복사해 쓰면 1번·2번이 먼저 읽음 |
| `scripts\setup.ps1` | 설치 본체(1번이 부름) |
| `scripts\tailscale_firewall.ps1` | 방화벽 규칙 본체 |
| `scripts\setup_latentsync.py` | LatentSync 가중치 받기·불러오기 점검(setup.ps1 이 부름) |
| `scripts\constraints-dubpipe.txt` | dubpipe 가상환경 판 고정(pip `PIP_CONSTRAINT`) |
| `scripts\constraints-torch.txt`, `scripts\requirements-latentsync.txt` | LatentSync 가상환경 판 고정 |
| `scripts\insightface-0.7.3-cp310-cp310-win_amd64.whl` | 윈도용 insightface 휠(C++ 빌드 도구 없이 설치) |
| `scripts\test_windows_setup.py` | 설치 파일 형식·경로 시험 |

`.cmd`·`local.cmd.example`·고정 목록은 ASCII·CRLF, `setup.ps1` 은 UTF-8 BOM·CRLF 로 둔다(윈도 cmd·PowerShell 5.1 이 한글을 잘못 읽지 않게). 시험이 이것을 본다.

## 처음 한 번

윈도와 NVIDIA GPU(VRAM 12GB 이상 권장) PC 한 대에서 받기부터 입모양까지 모두 돈다.

0. **받을 자리**: `C:\dub` 처럼 짧은 로컬 경로에 저장소를 둔다. 설치물이 30GB 가 넘어서 OneDrive 폴더(바탕 화면·문서)는 피하고, LatentSync 가상환경 안 경로가 길어서 저장소 경로는 90자 안쪽이 안전하다. 경로에 한글·공백·`( )` 는 되지만 `[ ]` 는 안 된다(GPU 라이브러리 cuDNN 9 가 DLL 을 불러오지 못해 목소리 분리에서 멈춤, 1번·2번이 처음에 알려 주고 멈춘다).
1. **설치**: `1_install_dubapp.cmd` 를 더블클릭한다(처음 25GB 넘게 받음, 첫 더빙 때 MOSS 모델 16GB·WhisperX 약 3GB·RoFormer 약 0.9GB 더). 모든 단계가 끝나야 `third_party\.setup_ok` 에 설치 판 번호가 적히고, `2_run_dub_server.cmd` 는 이 표시가 없거나 판 번호가 옛것이면 설치부터 부른다. pip·uv 내려받기 캐시도 `third_party\.pip-cache`·`.uv-cache` 에 두어 저장소가 있는 드라이브를 쓴다(설치 뒤 지워도 됨).
   - 파이썬 3.11 64비트(없으면 winget 으로 설치), 저장소 가상환경 `.venv`(torch cu128, 서버·번역·섞기). `pipeline\requirements.txt` 는 버전이 열려 있어서 이 PC 에서 끝까지 돈 판을 `scripts\constraints-dubpipe.txt` 로 묶어 설치한다
   - 앞단(분리·받아쓰기): `third_party\front\.venv` 에 파이썬 3.11 가상환경(uv)과 `pipeline\requirements-front.txt`(torch 2.8.0 cu128, WhisperX 3.8.6, audio-separator 0.49.1). WhisperX large-v3(약 3GB)는 첫 받아쓰기 때 HF 캐시로, RoFormer 모델(약 0.9GB)은 첫 분리 때 `models\audio-separator` 에 받는다. 이미 만든 환경이 있으면 `local.cmd` 에 `DUBAPP_FRONT_PY` 를 적는다
   - MOSS-TTS 4B(목소리 합성): `third_party\MOSS-TTS\.venv` 에 파이썬 3.12 가상환경(uv)과 `pipeline\requirements-moss.txt`(torch 2.9.1 cu128, transformers 5.0.0). 모델(약 16GB)은 첫 합성 때 HF 캐시로 받는다. 이미 받아 둔 가중치·가상환경이 있으면 `local.cmd` 에 `DUBAPP_MOSS_MODEL`·`DUBAPP_MOSS_CODEC`(폴더)·`DUBAPP_MOSS_PY` 를 적는다
   - 에이전트 패키지(`server\requirements-agent.txt`, sentence-transformers), uv, deno(yt-dlp 가 유튜브를 풀 때 쓰는 JS 런타임), 최신 yt-dlp(dubapp 은 PATH 의 yt-dlp 보다 이것을 `python -m yt_dlp` 로 먼저 씀)
   - ffmpeg: PATH 에 없으면 `third_party\ffmpeg` 에 받는다(FFmpeg-Builds 의 n8.1 GPL 빌드, rubberband·libx264 포함). PATH 의 ffmpeg 에 libx264 가 없으면 PATH 에서 빼라는 안내와 함께 멈춘다
   - LatentSync 1.5: `third_party\LatentSync` 에 코드(bytedance/LatentSync 고정 커밋 a229c39), 파이썬 3.10 가상환경(uv), torch 2.5.1 cu121(`scripts\constraints-torch.txt`), `scripts\requirements-latentsync.txt`, insightface, 가중치(HF `ByteDance/LatentSync-1.5`, VAE `stabilityai/sd-vae-ft-mse`, 둘 다 커밋 고정, InsightFace buffalo_l 다섯 파일 크기 확인)
   - insightface 0.7.3 은 PyPI 에 소스만 있어 C++ 빌드 도구가 필요하다. 그래서 `pip wheel insightface==0.7.3 --no-deps`(파이썬 3.10, VS 2022 C++ 도구)로 빌드한 휠을 `scripts\` 에 두고, 설치가 sha256(`fe2fa6d5…c189`)을 확인한 뒤 넣는다.
   - LatentSync 를 이미 다른 곳에 설치했으면 `local.cmd.example` 을 `local.cmd` 로 복사해 `DUBAPP_LATENTSYNC_DIR`(가상환경이 그 안 `.venv` 가 아니면 `DUBAPP_LATENTSYNC_PY` 도)을 적는다(cmd 가 읽는 파일이라 경로는 영문으로, 한글이면 메모장에서 ANSI 로 저장). 설치는 그 폴더에 빠진 것만 채운다.
   - 새로 설치한 윈도에서 torch 가 DLL 을 못 찾는다고 하면 Microsoft Visual C++ 2015-2022 재배포 패키지(x64)를 설치한다.
2. **claude 로그인**: 없으면 PowerShell 에서 `irm https://claude.ai/install.ps1 | iex` 로 설치하고 `claude` 를 한 번 실행해 로그인한다. 설치가 끝에 있는지 알려 준다.
3. **크롬 확장**: `chrome://extensions` → 개발자 모드 → 압축해제된 확장 프로그램 로드 → `extension`.

## 켜기

`2_run_dub_server.cmd` 를 실행한다. 쓰는 법은 `server\README.md` 의 "쓰는 법"과 같다. 도커판(`docker compose up -d`)과 같은 8765 를 쓰므로 둘 중 하나만 켠다.

## 노트북에서 쓰기(Tailscale)

도커판에서는 꺼져 있고, 이 폴더로 직접 켠 서버에서만 된다. 노트북에서 버튼을 누르면 영상 주소가 데스크톱으로 가고, 받기부터 립싱크까지 데스크톱 GPU 가 돌린 뒤, 데스크톱 서버의 결과 화면이 노트북에 새 탭으로 열린다.

**처음 한 번(데스크톱)**

1. Tailscale 설치(`winget install Tailscale.Tailscale`) 후 작업 표시줄 Tailscale 아이콘에서 로그인.
2. 서버를 켜기 **전에** `allow_tailscale_firewall.cmd` 실행(관리자 권한 한 번). 저장소 가상환경(.venv) 파이썬에 대해 Tailscale 주소(100.64.0.0/10, fd7a:115c:a1e0::/48)에서 오는 TCP 8765 만 여는 규칙 `dubapp (Tailscale 8765)` 을 만든다. 그래도 Windows 방화벽 창이 뜨면 **허용**을 누른다(서버가 이 PC·Tailscale 대역이 아닌 연결은 받자마자 끊는다). **취소**를 누르면 그 파이썬을 막는 규칙이 생겨 노트북에서 닿지 않는다(그때는 `wf.msc` 에서 python.exe 차단 규칙을 지운다).
3. `2_run_dub_server.cmd` 를 켜면 창에 노트북에서 쓸 주소가 나온다(예: `http://desktop.tail1234.ts.net:8765`, `http://100.x.y.z:8765`).

**처음 한 번(노트북)**

1. Tailscale 설치 후 데스크톱과 **같은 계정**으로 로그인.
2. 노트북 크롬에서 `http://<데스크톱 Tailscale 이름이나 주소>:8765/extension.zip` 을 받아 압축을 풀고 `chrome://extensions` 에서 풀린 `extension` 폴더를 올린다. 이 zip 에는 데스크톱 주소(`server.json`)와 그 권한이 들어 있다.
   - 다른 방법: 저장소의 확장 폴더를 올리고 대화창 ⚙ 에서 서버 주소에 데스크톱 이름을 넣고 **저장하고 연결 시험**.
3. 데스크톱 쪽 확장이 바뀌면 같은 zip 을 다시 받아 덮어쓰고 `chrome://extensions` 에서 새로고침.

**누가 쓸 수 있나**: Tailscale 이 깔려 있으면 서버는 모든 주소에서 듣지만, 이 PC·Tailscale 대역이 아닌 연결은 받자마자 끊고 남은 요청도 보낸 기기를 본다(`server\remote.py`). 이 PC 자신과 `tailscale status` 에서 같은 계정(UserID)이고 태그가 없는 기기만 받고, 공유받아 들어온 남의 기기는 403(서버 창에 `[원격 막음]`). `tailscale serve`/`funnel` 같은 프록시를 거친 요청은 막는다. Host 머리글도 127.0.0.1·localhost 와 이 PC 의 Tailscale 이름·주소만 받는다. `DUBAPP_REMOTE=0` 이면 127.0.0.1 에서만 듣는다.

**주의**

- `/extension.zip` 은 노트북용이다. 데스크톱 자신에는 `extension` 폴더를 그대로 올린다(이미 올렸다면 설정의 **이 PC(127.0.0.1)로 되돌리기**).
- 이 포트(8765)에 `tailscale serve`/`funnel` 을 걸지 않는다. 특히 `serve --tcp` 는 머리글 없이 127.0.0.1 로 넘겨 계정 검사를 건너뛴다.
- 서버를 바꾸면(설정 화면) 확장이 기억하던 탭별 작업은 지워진다. 열려 있는 영상 탭은 새로고침한다.
- 노트북 확장의 대본 줄 누르기(영상 이동)는 노트북에서 열어 둔 영상 탭을 움직인다. 서버는 영상을 직접 받아(yt-dlp) 데스크톱에서 돌린다.

## 채팅 개발 모드(GPU 없이)

`run_chat_dev_server_no_gpu.cmd` 를 실행한다. Python 3.11 권장(`py -3.11`, 없으면 `py -3`·`python`)과 Claude Code 로그인만 있으면 된다. 이 PC 에 `.venv` 가 있으면 그것을, 없으면 `server\devkit\.venv` 를 만들어 numpy 와 에이전트 패키지만 넣는다. 견본·진짜의 차이는 `server\devkit\README.md`.

| 이름 | 기본 | 뜻 |
|---|---|---|
| `DUBAPP_DEV_JOBS_DIR` | `server\devkit\jobs` | 개발 모드 작업 폴더. `DUBAPP_JOBS_DIR` 는 무시(진짜 작업과 섞이지 않게) |
| `DUBAPP_REMOTE` | `0` | 개발 모드는 이 PC 에서만 받음 |

## 윈도에서 달라지는 기본값

| 이름 | 윈도 직접 실행 기본값 |
|---|---|
| `DUBAPP_PORT` | 8765 |
| `DUBAPP_REMOTE` | 1. Tailscale 이 깔려 있으면 같은 계정 기기에서도 받음. 0 이면 127.0.0.1 에서만 |
| `DUBAPP_JOBS_DIR` | `server\jobs` |
| `DUBAPP_LATENTSYNC_DIR` | `third_party\LatentSync`(상대 경로는 저장소 루트 기준) |
| `DUBAPP_LATENTSYNC_PY` | `<LATENTSYNC_DIR>\.venv\Scripts\python.exe` |
| `DUBAPP_YTDLP` | `.venv` 파이썬의 `-m yt_dlp`(없으면 PATH 의 `yt-dlp`) |

## 시험

이 폴더에서 `..\.venv\Scripts\python.exe -X utf8 scripts\test_windows_setup.py`(GPU·네트워크 없이, 11개).
