# dubsel: 번역 결과를 원본 발화 길이에 맞추는 단계

번역(`pipeline/translate`)과 목소리(`pipeline/tts.py`) 사이에 들어간다. 번역 대본(04)을 받아 원본 쉼 자리에 맞춰 덩어리로 나누고, 덩어리마다 시작 시점·목표 길이를 정한 대본(05)을 낸다.
이 폴더의 코드(팀원 전달본)는 고치지 않고, main 쪽 연결은 `pipeline/dubsel_bridge.py` 가 맡는다.

## main 과 연결 (`pipeline/dubsel_bridge.py`)

```
python -X utf8 -m pipeline.dubsel_bridge prepare --work <작업 work 폴더>   # s2_asr·manifest_translate → work/s3b_dubsel/(01·refs·04)
python -X utf8 -m pipeline.dubsel_bridge run --work <work> [--mock] [--python <dubsel 환경 파이썬>]   # run_dubsel.py → 05
python -X utf8 -m pipeline.dubsel_bridge apply --work <work> [--allow-mock]  # 05 덩어리 → manifest_translate.json 한 줄씩
python -X utf8 -m pipeline.dubsel_bridge all --work <work> [--mock] [--allow-mock]  # prepare → run → apply 한 번에
```

- `prepare`: 줄 번호 `segment_id` n → `seg_id` `s000n`, 초 → ms, 낱말 시각은 `s2_asr/whisperx.json`. 화자 ID 는 입력 매니페스트의 `speaker_id` 를 그대로 보존해 `refs.json` 의 `speaker_map` 에 반영한다(기본 `SPEAKER_00`).
  번역문의 숫자는 한글로 풀어 쓰고(11 → 십일), 그래도 영문 등 04 에 못 쓰는 글자가 남은 줄은 `04_translation_failed.json` 으로 빼서 원래 번역 그대로 합성한다.
- `apply`: 05 의 덩어리 하나가 TTS 한 줄이 된다(`start_ms` → `start_sec`, `start_ms + target_ms` → `end_sec`, `target_ms` → `allowed_duration_sec`).
  dubsel 이 건너뛴 줄과 번역 실패로 뺀 줄은 원래 줄 그대로 둔다. 원래 대본은 `manifest_translate_seg.json` 에 남기고, 줄마다 `dubsel` 항목에 원래 줄 번호·`seg_id`·덩어리 번호를 적는다.
  `--mock` 결과(배관 시험)는 `--allow-mock` 을 줘야만 넣는다.
- 키는 저장소 맨 위 `.env` 한 곳에 둔다: `GEMINI_API_KEY`·`HF_TOKEN`(환경변수에 없으면 `run`·실행기가 `.env` 에서 읽어 dubsel 에 환경변수로 넘김, 이미 환경변수가 있으면 그 값). `--mock` 이면 둘 다 필요 없다.
- 실행기(`server/worker.py`)가 번역 다음 단계 `dubsel` 로 prepare → run → apply 를 돌린다. 실패하거나(키·환경 없음, Gemini·CometKiwi 오류) `DUBAPP_DUBSEL_TIMEOUT`(기본 1800초)을 넘기면 작업을 멈추지 않고 원래 줄 단위 번역으로 목소리를 만들며, 결과 화면(사이드 패널)에 경고를 띄운다. 예전처럼 멈추게 하려면 `DUBAPP_DUBSEL_REQUIRED=1`. dubsel 환경(Python 3.10)은 도커 이미지의 conda 환경 `dubsel`(`docker/conda/dubsel.yml`, `/usr/local/bin/dubsel-python`)이고, 도커 밖에서는 `DUBAPP_DUBSEL_PY`(또는 `DUBSEL_PY`)로 알려 준다.
- dubsel 이 읽는 목소리(칸 정보·prepare)는 분리 단계에서 htdemucs 로 따로 뽑은 `work/s1_preprocess/htdemucs/vocals.wav` 다(dubsel 설정값이 htdemucs 목소리 기준). TTS 참고 음성·배경음은 RoFormer 결과를 쓴다. 서버는 이 목소리를 `prepare` 에 직접 넘긴다. 위 CLI 로 직접 돌릴 때는 `--vocals <work>/s1_preprocess/htdemucs/vocals.wav` 를 줘야 한다(생략하면 RoFormer 목소리를 씀).
- 받아쓰기 단계 끝에서 `integration/make_slot.py` 로 칸 정보 `work/s2_asr/01_asr_slot.json` 을 만든다(앞단 환경).

# 통합 담당 전달 안내 (2026-12-14, 팀원 원문)

> main 에 넣으면서 서버가 쓰지 않는 `dubsel_frontend_v2/`(입력단, main 의 분리·전사가 대신함), `translation_handoff/`, `integration/` 의 `run_e2e.py`·`pack_a.py`·`pack_b.py`·`readmes.py` 는 뺐다(`MANIFEST.txt` 도 맞춤). 아래 원문에서 그 파일을 쓰는 부분은 참고용이다.

본인 구간 = 입력단(영상 → 01·refs·음성 분리) + dubsel(01·04 → 05). 앞뒤 구간(번역, TTS·렌더)과는 파일로만 연결됨.

## 폴더
- `CONTRACT.md`, `dubsel_service/integration/contracts/` : 연결 규격(필드·단위 ms·규칙), 파일별 생산자·소비자(`README.md`), 경계 파일 스키마 11개, 검사기 `check.py`
- `dubsel_service/` : dubsel 실행 일체 — `dubsel/`, `config/`, `requirements/`, `pyproject.toml`, `integration/`(`run_dubsel.py`, `run_e2e.py`, `pack_a.py`, `pack_b.py`, `readmes.py`, `_util.py`, `config/service.yaml`)
- `dubsel_frontend_v2/` : 입력단 — `frontend/`, `configs/frontend.yaml`, `schemas/`, `notebooks/frontend_v2.ipynb`, `requirements_frontend.txt`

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

## 수정 금지
`dubsel_service/dubsel/**`, `dubsel_service/config/`, `dubsel_service/integration/config/service.yaml` — 바꾸면 05 결과가 달라짐.

## 현재 없는 것
`02_video_meta.json` 은 아직 없음(w_lip 기본 1.0). 넣을 자리는 계약에 정의돼 있음. `reports/stages.json` 은 입력단이 쓰지만 대응 스키마 파일은 없음.
