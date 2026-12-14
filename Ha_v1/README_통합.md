# 통합 담당 전달 안내 (2026-12-14)

본인 구간 = 입력단(영상 → 01·refs·음성 분리) + dubsel(01·04 → 05). 앞뒤 구간(번역, TTS·렌더)과는 파일로만 연결됨.

## 폴더
- `CONTRACT.md`, `dubsel_service/integration/contracts/` : 연결 규격(필드·단위 ms·규칙), 파일별 생산자·소비자(`README.md`), 경계 파일 스키마 10개, 검사기 `check.py`
- `dubsel_service/` : dubsel 실행 일체 — `dubsel/`, `config/`, `requirements/`, `pyproject.toml`, `integration/`(`run_dubsel.py`, `run_e2e.py`, `pack_a.py`, `pack_b.py`, `readmes.py`, `_util.py`, `config/service.yaml`)
- `dubsel_frontend_v2/` : 입력단 — `frontend/`, `configs/frontend.yaml`, `schemas/`, `notebooks/frontend_v2.ipynb`, `requirements_frontend.txt`
- `example/linnet4-interview/` : 동작 확인용 1세트(입력단 출력 + 04 번역 + 기대 05)

## 실행 순서
1. **입력단** (영상 1개 → 클립 폴더). 노트북 없이 CLI 로:
   `cd dubsel_frontend_v2` 후 `python -m frontend.run --video <영상.mp4> --out <클립 폴더>` (설정 기본값 `configs/frontend.yaml`, 필요하면 `--config`). Colab 에서 여러 영상을 한 번에 돌리려면 `notebooks/frontend_v2.ipynb`.
   결과 = 클립 폴더: `01_asr.json`, `vocals_16k.wav`, `audio/bgm_48k.wav`, `refs.json`, `refs/`, `media_info.json`, `reports/`(sep_report.json, stages.json), `report.md`, `run.log`.
   환경: `pip install -r dubsel_frontend_v2/requirements_frontend.txt` + 시스템 `ffmpeg`. GPU(Colab T4 권장)와 환경변수 `HF_TOKEN` 필요(화자 분리 모델 약관 동의 포함).
2. **번역(A)**: `<클립 폴더>/a_return/04_translation.json` 과 `04_translation_failed.json` 을 채움.
3. **dubsel**: `cd dubsel_service` 후 `python integration/run_dubsel.py --clip-dir <클립 폴더> [--mock]` → `<클립 폴더>/dubsel/05_script_final.json`.
   종료코드 0 완료 / 1 검사 또는 dubsel 실패 / 2 입력 없음. 단계별 실행은 `--only {K04,D1,K02,D2,K05}`.
   전 단계를 이어서 돌리는 통합 실행기: `python integration/run_e2e.py --clip-dir <클립 폴더> [--mock] [--from K01] [--to PACK_B]`. 마지막 단계 `KB`·`V` 는 렌더·평가 쪽 파일이 있어야 하며 이 묶음에는 없으므로 `--to PACK_B` 이하로 쓸 것.
4. **TTS·렌더(B)** 가 05 를 받음.
- dubsel 환경: Python 3.10, numpy 2.0 미만. 설치는 `dubsel_service/requirements/base.txt` 와 나머지 `requirements/*.txt`(c1_analysis, c2, c3_style, c4_semantic, c5, p0_calib, pipeline, units, torch).

## 환경 변수(이름만, 값은 주지 않음)
- `GEMINI_API_KEY` : 실제 LLM(C2) 호출용(비용 발생)
- `HF_TOKEN` : 입력단 화자 분리 모델, dubsel CometKiwi(Hugging Face 모델 약관 동의 필요)

## --mock
`--mock` 이면 LLM·CometKiwi 없이 배관만 시험함(비용 0). 이 결과의 05 는 K05-b 가 "제외"로 표시되는 배관 시험용이라 B 에게 넘기지 않음.
(예시로 K04→D1→D2→K05 가 끝까지 도는 것, 05 의 필드 구조가 기대 출력과 같은 것을 확인함. LLM 실행이면 문장은 달라질 수 있어 구조·필드만 비교할 것.)

## 예시 사용법
`example/linnet4-interview/` 를 통째로 다른 곳에 복사해 `--clip-dir` 로 지정하면 됨. 복사하지 않고 그대로 돌리면 `dubsel/05_script_final.json`(기대 출력)을 덮어씀.
- `01_asr.json`, `refs/`, `refs.json`, `media_info.json`, `vocals_16k.wav`(01 의 `vocals_path` 가 클립 폴더 바로 아래를 가리킴), `audio/bgm_48k.wav` : 입력단 출력(`PACK_B` 단계까지 쓰려면 `audio/enhanced_48k.wav` 도 필요한데 예시에는 없음)
- wav(vocals_16k, bgm_48k, refs)는 저작권·음성 보호로 저장소에서 제외, 입력단 실행 시 생성됨
- `a_return/04_translation.json`, `04_translation_failed.json` : 번역 쪽 형식 예시(K04 가 둘 다 읽음)
- `dubsel/05_script_final.json` : 기대 출력
- `frozen_01_sha256.json` : 이 클립의 01 sha256 등(입력 동일성 확인)

## 수정 금지
`dubsel_service/dubsel/**`, `dubsel_service/config/`, `dubsel_service/integration/config/service.yaml` — 바꾸면 05 결과가 달라짐.

## 현재 없는 것
`02_video_meta.json` 은 아직 없음(w_lip 기본 1.0). 넣을 자리는 계약에 정의돼 있음. `reports/stages.json` 은 입력단이 쓰지만 대응 스키마 파일은 없음.
