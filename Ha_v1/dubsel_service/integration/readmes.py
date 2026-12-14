"""README_A / README_B 본문."""

README_A = """# README_A — 1차 번역 인수인계 (팀원 A)

## 받는 것 (`handoff_A/`)
| 파일 | 형식 |
|---|---|
| `01_asr.json` | `pstts.asr.v1` (읽기만, 참고용) |
| `translate_request.json` | `pstts.translate_request.v1`: `{schema, clip_id, source_01_sha256, source_lang:"en", target_lang:"ko", items:[{seg_id, speaker_id, start_ms, end_ms, dur_ms, text_en, prev_seg_id|null, next_seg_id|null}]}` — 01 구간 순서 그대로. `text_en` = 01 `text` 그대로(소문자·구두점 없음일 수 있음) |
| `README_A.md` | 이 문서 |

## 돌려줄 것 (`a_return/`)
| 파일 | 형식 |
|---|---|
| `04_translation.json` | `pstts.translation.v1`: `{schema, clip_id, engine:{name, model, version, uses_llm:bool}, items:[{seg_id, text_ko, style:"HASIPSHO"|"HAEYO"|"HAE"|"HAERA"|null, listener:str|null, ctx_prev:[str], ctx_next:[str]}]}` |
| `04_translation_failed.json` | `pstts.translation_failed.v1`: `{schema, clip_id, items:[{seg_id, reason}]}` (실패 없으면 `items: []`) |

## 번역 규칙
| # | 규칙 | 이유·근거 |
|---|---|---|
| 1 | 구간 1개 = 항목 1개. 합치거나 나누지 않음. `seg_id` 는 그대로 복사 | dubsel 이 seg_id 로 03 과 짝지음 |
| 2 | `text_ko` 에는 한글·공백·문장부호(`. , ? ! … ~ · " ' ( ) -`)만. **아라비아 숫자 금지**(읽는 대로 한글로: "3명" → "세 명"), **영문자 금지**(고유명사는 한글 표기: "TED" → "테드"), 태그(`<pause>`)·`/`·줄바꿈 금지 | 1-best 는 숫자 검사 없이 후보 0번이 되고, 음절 계수기가 숫자를 1음절·영문을 0음절로 셈 → 목표 길이 계산이 틀어짐 |
| 3 | 한글 음절 1개 이상. 빈 문자열 금지 | 빈 문장은 C2 에서 버려짐 |
| 4 | `style` = 문장 끝 말투 1개(하십시오체 HASIPSHO / 해요체 HAEYO / 해체 HAE / 해라체 HAERA). 정하기 어려우면 `null` | null 이면 C3 가 `pass_warn` |
| 5 | `listener` = 듣는 사람을 짧은 말로("청중", "친구", "진행자"). 모르면 `null` | 기록·말투 판단용 |
| 6 | `ctx_prev` = 바로 앞 구간 최대 2개의 `text_ko`(먼저 오는 것부터), `ctx_next` = 바로 뒤 최대 2개. 처음·끝이면 `[]` | C2 프롬프트의 [앞 대사]·[뒤 대사] 칸 |
| T7 | 길이 제한은 두지 않음(원문 뜻 우선). 길이 맞춤은 dubsel 이 함 | 선택기 역할 분리 |
| T8 | 번역 실패 구간은 04 `items` 에서 **빼고** failed 파일에 `reason` 을 적음 | dubsel 이 `NO_TRANSLATION` 으로 skipped |
| T9 | 원문이 소문자·구두점 없음이어도 그 구간만 번역. 앞뒤 구간과 이어 붙여 다시 나누지 않음 | 구간 경계는 시간축이라 바꾸면 안 됨 |
| T10 | `engine.uses_llm` 을 정직하게 기록 | 서비스 조건 "LLM 은 의역 후보 생성에만" |
| T11 | UTF-8, NFC, JSON `ensure_ascii=False` | 공통 규칙 |

받는 쪽(본인)이 하는 검사: K04 a~h. 하나라도 실패하면 `contract_report_K04.json` 을 돌려드립니다.

## 전달용 체크리스트
- [ ] `translate_request.json` 의 모든 `seg_id` 가 04 items 또는 failed items 중 정확히 한 곳에 있음
- [ ] 숫자 0 개, 영문자 0 개(검사: 정규식 `[0-9A-Za-z]` 검색 결과 0)
- [ ] style 값은 5개 중 하나(`null` 포함)
- [ ] `engine` 에 name·model·version·uses_llm 기입
- [ ] 파일 2개를 `a_return/` 에 둠
"""

README_B = """# README_B — TTS·렌더 v5·리믹스·출력 인수인계 (팀원 B)

> 충돌하면 이 문서가 우선.

## 받는 것 (`handoff_B/`)
| 파일 | 형식·의미 |
|---|---|
| `05_script_final.json` | `pstts.script_final.v1`. 렌더는 `segments[].chunks[]` 의 `text, start_ms, target_ms, rho_tts`, `segments[].tts_params`, `segments[].verify`, `alternates[]`, `skipped[]` 를 씀 |
| `refs/SPK_xx.wav` + `refs.json` | `pstts.refs.v1`. 05 의 speaker_id → `speaker_map` → 참조 항목(`ref_wav`, `ref_text`) |
| `audio/bgm_48k.wav` | 배경 트랙, 48 kHz 모노, 길이 = 원본 |
| `audio/vocals_48k.wav` | 원본 말소리(= enhanced_48k.wav 와 바이트 동일), **음량 기준으로만** 사용 |
| `media_info.json` | `pstts.media_info.v1`. `duration_ms` = 모든 출력 오디오 길이 |
| `video/source.<ext>` | 원본 영상 복사본(영상 스트림 그대로 복사용) |
| `manifest.json` | 파일별 sha256 |
| `README_B.md` | 이 문서 |

## 렌더 v5 규칙 (서비스 경로)
| # | 규칙 | 값·근거 |
|---|---|---|
| R1 | 합성 단위 = 05 의 덩어리(chunk) 하나 | 고정 |
| R2 | `s_tts = clip(rho_tts, 0.7, 1.6)` | 고정 v5 |
| R3 | OmniVoice 0.2.1 `generate(text=chunk.text, ref_audio=refs[speaker_map[speaker_id]].ref_wav, ref_text=…ref_text, speed=s_tts, num_step=32)`. `duration` 인자는 쓰지 않음(쓰면 speed 무시) | num_step 32 = 공식 권장값 |
| R3b | **서비스 렌더**는 05 `segments[].tts_params` 의 `postprocess_output`, `pad_duration`, `fade_duration` 을 같은 이름 인자로 **그대로** 넘김. **평가 렌더**는 넘기지 않음(v4 와 같은 기본값) | OmniVoice 기본: postprocess_output True(긴 무음 제거), pad_duration 0.1 s, fade_duration 0.1 s. 정확한 길이에는 postprocess_output=False 권장 |
| R4 | trim: 10 ms 프레임 RMS 가 (최댓값 − 40 dB) 미만인 앞뒤를 자르고 양쪽 20 ms 여유 | 고정 v4/v5 |
| R5 | **`a = (trimmed_ms − 40) / target_ms`** (말소리 길이 = 배치 길이 − 앞뒤 여유 20 ms × 2). 자르는 범위 **`[0.7/s_tts, 1.6/s_tts]`** (곱 `s_tts × a ∈ [0.7, 1.6]`). 잘리면 `a_clamped=true` | 사용자 12-12 v5 지시 |
| R6 | `atempo=a` 적용. **a 가 [0.5, 2.0] 밖이면** atempo 를 두 개 이어 붙여 각 값이 [0.5, 2.0] 안에 들게 함(예: a=0.45 → 0.5 × 0.9, a=2.2 → 2.0 × 1.1). 곱 = a. `atempo_chain` 에 기록 | atempo 단일 필터 범위 [0.5, 100], 2 초과는 표본 건너뜀 |
| R7 | 놓는 시각 = `max(chunk.start_ms, 같은 화자 트랙 직전 소리 끝 + 80 ms)`, 밀린 양 `push_ms` 기록 | 고정 v4/v5. 겹침 방지는 화자별 트랙 안에서만 |
| R8 | 24 kHz → 48 kHz 변환(`scipy.signal.resample_poly(y, 2, 1)` 또는 soxr), 화자 트랙에 더함 | OmniVoice 출력 24 kHz |
| R9 | `dub_vocals_48k.wav` = 화자 트랙 합. 길이를 `duration_ms` 로 맞춤(뒤 0 채움, 넘치면 자르고 `tail_cut_ms` 기록) | 계약 |
| R10 | **합성 검증**: ① 합성 → ② Whisper `large-v3`(language=ko) 받아쓰기 → ③ CER = 편집 거리(한글 음절만, 공백·문장부호 제거) / 정답 음절 수 → ④ CER > `verify.max_cer`(0.15) 이면 같은 텍스트로 재합성, 최대 `verify.max_resynth`(2)회 → ⑤ 그래도 넘으면 `alternates` 순서로 교체(각각 ①~④) → ⑥ 모두 실패면 CER 이 가장 낮은 합성본을 쓰고 `cer_fail: true`(무음 처리 안 함). 합성 예외는 1회 재시도 후 다음 후보 → 전부 예외면 silent(`source:"silent"`, 경고 `TTS_FAILED`) | CER 0.15 는 근거 없는 값이라 **재합성 조건으로만** 쓰고 평가 판정에는 쓰지 않음 |
| R10b | `verify.max_reparaphrase`(1)는 본인 쪽 재선택이 필요해 마감 범위 밖. ⑥ 에 해당하는 덩어리는 render_log `needs_reparaphrase: [seg_id]` 로만 돌려줌 | |
| R11 | `skipped` 구간은 더빙하지 않음(배경만, 원어 말소리도 빠짐) + render_log `skipped_segments` 에 기록 | |
| R12 | 리믹스: 1) BS.1770 통합 음량 측정(vocals_48k, dub_vocals_48k) 2) 더빙 이득 = 차이(dB) 3) bgm + 더빙 4) 진피크 > −1 dBTP 면 **전체 믹스**를 (진피크 + 1.0) dB 만큼 낮춤(리미터 금지) | 원본 대사 음량에 맞춤 |
| R13 | 출력: `ffmpeg -i video/source.<ext> -i out/dub_mix_48k.wav -map 0:v:0 -c:v copy -map 1:a:0 -c:a aac -b:a 192k out/output.mp4`. `-shortest` 금지 | 원본 무수정, 오디오 트랙 1개 |
| R14 | `needs_human_review == true` 구간도 렌더하고 render_log 에 표시 | |

## 평가용 렌더 (서비스와 별도)
- 입력: `H/work/dub/{ted,linnet4-interview,linnet4-review}_plan_v4.json` 의 ours_chunks(05 아님).
- 목소리: `plan_v4` 내 `instruct` 값을 그대로 사용(`ted`: `"female, moderate pitch"`, `linnet4-interview`·`linnet4-review`: `"male, moderate pitch"` — v4 렌더와 동일 조건). R2~R9 동일. **`tts_params` 넘기지 않음, CER 검증 안 함**(v4 와 같은 조건).
- 파일 이름 `<name>_ours_v5.wav`. render_log 는 `voice_mode:"instruct"`, `tts_params_applied:null`, `input_05_sha256:null`, `asr_model:null`.

## 돌려줄 것 (`b_return/`)
| 파일 | 형식 |
|---|---|
| `dub/dub_vocals_48k.wav` | 48 kHz 모노, 표본 수 = `duration_ms × 48` (±1) |
| `dub/tracks/SPK_xx.wav` | 화자별, 같은 길이 |
| `dub/render_log.json` | `pstts.render_log.v1` (아래) |
| `out/dub_mix_48k.wav` | 48 kHz 모노 |
| `out/output.mp4` | 영상 스트림 = 원본 그대로 |
| `out/remix_report.json` | `pstts.remix_report.v1`: `{schema, clip_id, lufs_orig_vocals, lufs_dub_before, gain_db, lufs_dub_after, true_peak_dbtp, mix_gain_db, video_stream_md5_in, video_stream_md5_out, duration_ms, loudness_tool}` |

`render_log.json` 머리: `schema, clip_id, renderer{script,version}, omnivoice_version, voice_mode("ref_clone"|"instruct"), instruct(str|null), num_step, ffmpeg_version, input_05_sha256(서비스=05 의 sha256, 평가=null), created_at, tail_cut_ms, skipped_segments[seg_id], tts_params_applied({…}|null), asr_model(str|null), needs_reparaphrase[seg_id]`.
항목(`items[]`): `seg_id, idx, speaker_id, ref_speaker_id, text, start_ms, target_ms, rho_tts, s_tts, raw_ms, trim_lead_ms, trim_tail_ms, trimmed_ms, a, a_clamped, atempo_chain[float], stretched_ms, placed_ms, push_ms, source("main"|"alt1"|"alt2"|"silent"), needs_human_review, error, cer(float|null), n_resynth(int), cer_fail(bool), asr_text(str|null)`.
`speed` 대신 `s_tts` 를 씀. `source:"silent"` 항목은 합성 후 수치를 null 로 둘 수 있음.

## 받는 쪽(본인)이 하는 검사 KB
KB1 스키마 / KB2 `input_05_sha256` 일치 / KB3 items 수 = 05 chunk 수 합 / **KB4 `0.7 ≤ s_tts × a ≤ 1.6`** / KB5 같은 화자 트랙 안 겹침 0 / KB6 silent 비율 ≤ 0.10(참고) / KB7 표본 수 / KB8 영상 스트림 md5 / KB9 오디오 길이 차 ≤ 21 ms(참고) / KB10 진피크 ≤ −1 dBTP / KB11 voice_mode / **KB12 atempo_chain 각 값 ∈ [0.5, 2.0], 곱 == a** / **KB13 n_resynth ≤ max_resynth** / **KB14 서비스 렌더는 `tts_params_applied` == 05 의 `tts_params`, 평가 렌더는 null**.

## 전달용 체크리스트
- [ ] 서비스 렌더 입력 = `handoff_B/05_script_final.json`, 목소리 = `refs.json` 참조 복제, `tts_params` 를 generate 에 그대로 전달
- [ ] 숫자: 0.7, 1.6, −40 dB, 20 ms, 40 ms(=20×2), 80 ms, num_step 32, 48 kHz
- [ ] a = (trimmed_ms − 40) / target_ms, 범위 [0.7/s, 1.6/s], atempo 는 [0.5, 2.0] 밖이면 두 개 연결
- [ ] CER 검증: Whisper large-v3 ko, CER > 0.15 → 재합성 ≤ 2회 → alternates → 최저 CER 사용 + `cer_fail`
- [ ] skipped 구간 더빙 없음, `needs_human_review` 구간도 렌더
- [ ] 리믹스 R12, `-c:v copy`, `-shortest` 금지
- [ ] render_log·remix_report 정의 키로 저장(추가 필드 포함), `input_05_sha256` 기입
- [ ] 평가 렌더: plan_v4 3개 → plan_v4 내 instruct 그대로(ted: female, linnet4 2종: male), `tts_params` 넘기지 않음, CER 검증 안 함 → `<name>_ours_v5.wav`
- [ ] 결과를 `b_return/` 에 둠
"""
