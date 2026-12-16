# 파일 계약 (입출력 형식)

JSON, UTF-8. 최상위 `schema`(`pstts.<이름>.v1`)와 `clip_id` 필수. 시간은 모두 ms 정수(≥ 0). 정의되지 않은 추가 필드는 무시됨. `seg_id` 는 `s0001` 형식.

## 01_asr.json — `pstts.asr.v1`
필수: `sample_rate`(정수), `vocals_path`(문자열), `segments[]`
구간: `seg_id`, `speaker_id`, `start_ms`, `end_ms`, `text`(영어), `words[]`(`w`, `start_ms`, `end_ms`)
```json
{"schema":"pstts.asr.v1","clip_id":"clip01","sample_rate":16000,"vocals_path":"vocals.wav",
 "segments":[{"seg_id":"s0001","speaker_id":"spk0","start_ms":420,"end_ms":2600,
  "text":"I'm usually quiet, but today I want to talk.",
  "words":[{"w":"I'm","start_ms":420,"end_ms":610}]}]}
```

## 02_video_meta.json — `pstts.video_meta.v1` (선택)
필수: `fps`(실수 > 0), `segments[]`
구간: `seg_id`, `speaker_id`, `w_lip`(실수 또는 null), `frames[]`
프레임: `t_ms`(정수), `face_found`(bool), `is_speaker`(bool), `face_h_ratio`(실수), `yaw_deg`(실수), `mar`(실수)
규칙: 01 의 `seg_id` 와 같은 집합. `frames[].t_ms` 는 해당 구간 `[start_ms, end_ms)` 안이고 구간 안에서 증가.
```json
{"schema":"pstts.video_meta.v1","clip_id":"clip01","fps":25.0,"segments":[{"seg_id":"s0001","speaker_id":"spk0","w_lip":null,
 "frames":[{"t_ms":440,"face_found":true,"is_speaker":true,"face_h_ratio":0.31,"yaw_deg":-12.0,"mar":0.42}]}]}
```

## a_return/04_translation.json — `pstts.translation.v1`
필수: `items[]`. 항목: `seg_id`, `text_ko` 필수 / `style`, `listener`, `ctx_prev[]`, `ctx_next[]` 선택.
규칙: `text_ko` 는 한글·공백·`. , ? ! … ~ · " ' ( ) -` 만 허용(숫자·영문·줄바꿈·탭 불가, 숫자는 한글로 풀어 씀), 한글 음절 1개 이상. 01 의 모든 `seg_id` 가 있어야 하며 번역하지 못한 구간은 `a_return/04_translation_failed.json` 에 기록.
```json
{"schema":"pstts.translation.v1","clip_id":"clip01","items":[{"seg_id":"s0001","text_ko":"저는 보통 조용하지만, 오늘은 말하고 싶어요.","style":"HAEYO","listener":"친구","ctx_prev":[],"ctx_next":[]}]}
```

## dubsel/05_script_final.json — `pstts.script_final.v1`
최상위: `selector`, `run_id`, `config_hash`, `calibration_source`, `mock`, `created_at`, `segments[]`, `skipped[]`(`seg_id`, `reason`)
구간: `seg_id`, `speaker_id`, `status`("ok"|"relaxed"|"forced"), `fallback_level`(0\~3), `reparaphrased`, `needs_human_review`, `text_ko`, `chunks[]`, `applied_rho_bounds`, `applied_delta`, `alternates[]`, `scores`, `lip`, `verify`, `tts_params`, `warnings[]`
덩어리: `idx`, `text`, `start_ms`, `target_ms`, `pause_after_ms`, `rho`, `rho_tts` — 렌더는 `text` 를 `start_ms` 에 시작해 `target_ms` 길이로 맞춰 합성.
```json
{"seg_id":"s0001","speaker_id":"SPK_00","status":"relaxed","fallback_level":1,"text_ko":"아폴로 십일호는 우리가 기억하는 그 첫 번째",
 "chunks":[{"idx":0,"text":"아폴로 십일호는 우리가 기억하는","start_ms":222,"target_ms":1860,"pause_after_ms":390,"rho":1.16,"rho_tts":1.22}]}
```
(위 예시는 일부 필드만 표시)
