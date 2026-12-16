# 파일 계약 표

> main 에는 입력단(F-*)·`run_e2e.py`·`pack_a.py`·`pack_b.py` 와 그 결과(`handoff_A/B`, `b_return/`, `e2e_summary.json`, `run_cost.json`)가 없다. 서버가 쓰는 것은 `01_asr_slot`·`refs`·`04`·`05` 와 검사기 `check.py` 의 `contract_report` 뿐이다. 아래는 팀원 원문 그대로다.

- 스키마: JSON Schema draft 2020-12. `schema` 필드는 `const: "pstts.<이름>.v1"`. 추가 필드 허용(`additionalProperties` 미지정). 모든 `*_ms` 는 정수 ≥ 0.
- 같은 폴더의 `*.v1.schema.json` 11개가 이 저장소(H)에서 새로 정의한 계약이다. `01·02·03·04·05` 는 dubsel 이 이미 가진 스키마(`dubsel/io/schemas.py`)를 쓴다(수정 금지).
- 생산자·소비자 표기: 본인 = 입력단(F) + H 실행 + 검사, A = 1차 번역, B = TTS·렌더·리믹스·출력.

| 파일 | 스키마 | 생산자 | 소비자 |
|---|---|---|---|
| `media_info.json` | `pstts.media_info.v1` (이 폴더) | 본인(F-S0) | 본인(K01), B |
| `01_asr.json` | `pstts.asr.v1` (dubsel) | 본인(F-S9) | 본인(K01, D1), A(참고) |
| `01_asr_slot.json` | `pstts.asr.v1` + `slot`·`slot_meta` (`01_asr_slot.v1.schema.json`, 이 폴더) | 본인(Ha_v1, 입력 신호; integration/make_slot.py `--asr`·`--whisperx`) | A(1차 번역) |
| `audio/vocals_16k.wav` | — (wav) | 본인(F-S9) | 본인(D1) |
| `audio/bgm_48k.wav` | — (wav) | 본인(F-S2) | B |
| `audio/vocals_48k.wav` (= enhanced_48k.wav 복사) | — (wav) | 본인(PACK_B) | B(음량 기준) |
| `reports/sep_report.json` | `pstts.sep_report.v1` (이 폴더) | 본인(F-S2) | 본인(기술통계) |
| `refs/SPK_xx.wav` + `refs.json` | `pstts.refs.v1` (이 폴더) | 본인(F-S6) | 본인(K01-d, K05-e), B |
| `02_video_meta.json` (선택) | `pstts.video_meta.v1` (dubsel) | 본인(F-S7) | 본인(K02, D2) |
| `handoff_A/translate_request.json` | `pstts.translate_request.v1` (이 폴더) | 본인(PACK_A) | A |
| `a_return/04_translation.json` | `pstts.translation.v1` (dubsel) | A | 본인(K04, D2) |
| `a_return/04_translation_failed.json` | `pstts.translation_failed.v1` (이 폴더) | A | 본인(K04-d) |
| `dubsel/03_analysis.json` | `pstts.analysis.v1` (dubsel) | 본인(D1) | 본인(D2, K05-d) |
| `dubsel/05_script_final.json` | `pstts.script_final.v1` (dubsel) | 본인(D2) | 본인(K05, V), B |
| `b_return/dub/render_log.json` | `pstts.render_log.v1` (이 폴더) | B | 본인(KB, V) |
| `b_return/dub/dub_vocals_48k.wav`, `dub/tracks/SPK_xx.wav` | — (wav) | B | 본인(KB7, V) |
| `b_return/out/dub_mix_48k.wav`, `out/output.mp4` | — (wav, mp4) | B | 본인(KB8\~KB10) |
| `b_return/out/remix_report.json` | `pstts.remix_report.v1` (이 폴더) | B | 본인(KB1, KB8) |
| `handoff_B/manifest.json` | `pstts.manifest.v1` (이 폴더) | 본인(PACK_B) | B(받은 파일 무결성 확인) |
| `contract_report_<id>.json` | `pstts.contract_report.v1` (이 폴더) | 본인(check.py) | 본인(run_e2e), A·B(실패 시 반환) |
| `e2e_summary.json` | `pstts.e2e_summary.v1` (이 폴더) | 본인(run_e2e) | 본인 |
| `run_cost.json` | 스키마 없음(키만 정의: `llm_calls`, `llm_tokens_in`, `llm_tokens_out`, `seconds_by_stage`) | 본인(run_e2e) | 본인 |

## 스키마 선택 사항 (이 폴더가 고른 것)
- `render_log.input_05_sha256`, `render_log.asr_model`: 서비스 렌더는 문자열, **서비스 렌더가 아니면 null 허용**(05 도 ASR 검증도 쓰지 않는 조건이라서).
- `render_log.items[]` 의 합성 후 수치(`raw_ms`, `trim_*`, `a`, `stretched_ms`, `placed_ms`, `push_ms`)는 `source:"silent"` 항목에서 null 허용. 키 자체는 필수.
- `contract_report.checks[].skipped`(선택, bool): K01-d 처럼 입력 파일이 없어 "skipped" 로 기록해야 하는 검사용. `passed:true` 이면 `n_violations == 0` 이어야 함(skipped 제외).
