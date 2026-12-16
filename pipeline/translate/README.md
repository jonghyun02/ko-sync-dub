# 번역 (pipeline/translate) — 번역단 + 검사단, 한국어 더빙 번역 (EN·ZH 자동 판단)

> **한 줄 요약**: 대본 전체를 Claude로 한 번에 번역하고(긴 대본은 구간을 나눔), 독립 검사자 둘이 모두 치명적 오류라고 본 줄만 고친다. 앞단(전사)이 넘긴 언어(`lang`)를 우선 따르고, 값이 없을 때만 원문 글자로 영어·중국어를 판단해 맞는 프롬프트로 갈아탄다.

```
받기 → 분리(Mel-Band RoFormer) → 전사(WhisperX large-v3-turbo) ─▶ manifest_asr.json ─▶ [번역단 → 검사단] ─▶ manifest_translate.json ─▶ 목소리(MOSS-TTS)
```

---

## 1. 서버에서 쓰는 법

- 서버 작업 실행기(`server/worker.py` 의 `stage_translate`)가 `translator.run` 을 부른다.
- 입력: 전사 단계가 만든 줄 목록(`manifest_asr.json`, 아래 "3. 데이터 형식").
- 출력: 대사는 다음 단계가 읽는 `translated_ko` 칸에 넣는다(`run` 이 돌려주는 칸 이름은 `translation_ko`). `cetc`·`translation_before_revision`·`asr_suspect` 는 그대로 남긴다.
- 기록: 모델에 보낸 프롬프트·응답 전문, CED/CETC 판정, 토큰·비용은 작업 폴더의 `work/s3_translate/log.json`.
- 모델: `DUBAPP_CLAUDE_MODEL`(기본 `claude-haiku-5-5`, thinking 끔), 키는 저장소 루트 `.env` 의 `ANTHROPIC_API_KEY`.

---

## 2. 파일 구성

```
pipeline/translate/
├── __init__.py                  # 대본 보기의 음절 수 세기 (count_ko_syllables)
├── translator.py                # 번역단 + 검사단 (run, Claude, TranslateError)
└── prompts/
    ├── english/                 # 원문이 영어일 때
    │   ├── step1_translate.txt          # ① 번역단
    │   ├── step2_find_errors.txt        # ② CED  (오류 줄 찾기)
    │   ├── step3_confirm_error_type.txt # ③ CETC (오류 유형 확인)
    │   ├── step3_error_types.json       #    CETC 라벨 정의 (TOX/SAF/NAM/NUM/SEN/POL/NOT)
    │   └── step4_fix.txt                # ④ 수정
    └── chinese/                 # 원문이 중국어일 때 (구조 동일, 원문 언어 설명·예시만 다름)
```

- 프롬프트는 코드와 **분리된 txt**. 프롬프트만 고쳐도 동작이 바뀌게 했다. `//` 로 시작하는 줄은 사람용 주석이라 모델에 안 보낸다. `{{name}}` 자리는 코드가 채운다.
- **숫자는 한글로**: 숫자·시간·날짜·수량은 소리 내어 읽는 대로 한글로 쓴다 (예: 10살 → 열 살, 2014년 → 이천십사 년). 번역(`step1`)과 수정(`step4`) 프롬프트 양쪽에 같은 규칙이 있다.

---

## 3. 데이터 형식

**입력 (전사 결과)**: 줄(segment) 배열
```json
{"segment_id": 1, "speaker_id": "SPEAKER_00", "start_sec": 0.14, "end_sec": 5.6,
 "orig_duration_sec": 5.46, "allowed_duration_sec": 5.84,
 "source_en": "In 2014, my beautiful wife ...",
 "target_ko_syllables": 29}
```
원문 칸은 `source_en` → `source_zh` → `source` → `text` 순서로 찾는다.

**출력**: 위 각 줄에 아래 칸이 붙는다

| 칸 | 언제 | 내용 |
|---|---|---|
| `translation_ko` (서버에서는 `translated_ko`) | 항상 | 최종 한국어 더빙 대사 |
| `cetc` | 검사단이 오류로 확인한 줄 | `{"label": "NUM", "reason": "..."}` 오류 유형·이유 |
| `translation_before_revision` | 검사단이 고친 줄만 | 고치기 전 번역 |
| `asr_suspect` | 전사 오류가 의심되는 이름이 있을 때 | 표시만 함 (자동으로 고치지 않음) |

---

## 4. 원문 언어 판단 (EN / ZH)

- ① **앞단(전사)이 알려 준 언어**(`run(llm, segs, lang=...)`, `zh-CN`·`English` 같은 표기도 받음)를 그대로 쓴다 → ② 없을 때만 원문 글자를 직접 센다: **한자 수 vs 영어 단어 수** (한자 1자 ≈ 1단어). `zh` → `prompts/chinese/`, `en` → `prompts/english/`.
- 앞단 값과 원문 글자가 달라 보이면 **앞단 값을 따르고 경고**한다. 앞단이 en/zh 밖의 언어(예: `ja`)를 주면 프롬프트가 없으므로 **멈춘다**.
- 앞단 값 없이 글자로 판단할 때, 칸 이름(`source_en`)과 실제 글자(중국어)가 다르면 **글자를 따르고 경고**한다.
- 서버는 전사 언어(`pipeline/config.py` 의 `ASR_LANGUAGE`, 지금 `en` 고정)를 앞단 값으로 넘긴다.

---

## 5. 번역 구조: 번역단 + 검사단

| 단계 | 누가 | 하는 일 | 근거 논문 |
|---|---|---|---|
| ① 번역단 | 번역자 (호출 1번) | **대본 전체를 한 번에** 번역: 맥락 분석(장르·인물·이름·말투) → 줄마다 앞뒤 단서 → 관용구·속어 등 현상 탐지 → 자기 점검 → 번역 | #03 WMT24 문맥 번역, #05 CAP |
| ② CED | 독립 검사자 A (새 대화) | 치명적 오류가 있는 줄만 고름. 없으면 **여기서 끝** | #04 KNOTICED |
| ③ CETC | 독립 검사자 B (새 대화) | ②가 고른 줄의 오류 유형 분류. `NOT`이면 안 고침 | #04 KNOTICED |
| ④ 수정 | 번역자 | ②와 ③이 **모두** 오류라고 한 줄만 최소 수정 (영어 설명이 섞인 수정은 버림) | |

- 모델: **Claude Haiku 5.5, thinking(추론) 끔** (수업 조건상 추론형 모델 사용 금지).
- 영상 1개에 호출 **2\~4번** (오류 없으면 2번). 1\~2분 영상 기준 약 **$0.003**.
- 두 검사자가 모두 동의해야 고치므로 멀쩡한 줄을 망치는 과수정이 적다.
- 대본이 50문장 또는 6000자를 넘으면 구간을 나눠 번역·검수한다(`MAX_CHUNK_SEGS`·`MAX_CHUNK_CHARS`). 뒤 구간에는 첫 구간의 맥락 분석(최대 2000자)을 넘겨 이름·용어·말투를 맞춘다. 그래도 답이 max_tokens 에 걸리면 그 구간을 절반으로 나눠 다시 묻고, 한 문장에서도 잘릴 때만 멈춘다. 구간을 나누면 호출 수는 구간마다 2\~4번씩 늘어난다.

---

## 6. 결과 요약

자동 지표(COMET-22, BERTScore-KLUE)로 논문 #03 방식(같은 모델)과 비교. 최종판은 3회 평균, P = paired bootstrap 1,000회에서 최종판 > #03 비율 (P ≥ .95 유의).

| 영상 | 정답 번역 | #03 COMET / KLUE | 최종판 COMET / KLUE | P (COMET / KLUE) |
|---|---|---|---|---|
| 애니메이션 A | 공식 자막 | 80.59 / 66.18 | **82.81 / 70.17** | .971 / 1.00 |
| 애니메이션 B | 공식 자막 | 78.91 / 64.55 | **81.63 / 69.00** | .960 / 1.00 |
| TED 강연 A | GPT 번역 | 88.69 / 77.73 | **90.14 / 81.88** | .996 / 1.00 |
| TED 강연 B | GPT 번역 | 82.48 / 71.56 | **85.51 / 75.83** | .972 / .999 |
| 중국어 인터뷰 (자막 원문) | 직접 번역 | 78.50 / 66.30 | **86.52 / 77.10** | 1.00 / 1.00 |
| 중국어 인터뷰 (Whisper 원문) | 직접 번역 | 85.90 / 73.88 | **89.20 / 77.36** | .999 / .958 |

- 영어 영상 4개 모두 COMET·KLUE 둘 다 #03보다 유의하게 높음.
- 검사단은 점수를 거의 바꾸지 않음(85.31 → 85.27). 대신 **뜻이 뒤집힌 오역을 잡는 안전장치** (4영상×3회에서 6줄 = 1.1% 수정).
- 실험 영상·자막·전사는 저작권 때문에 저장소에 넣지 않았다.

---

## 7. 주의

- **API 키는 절대 커밋하지 말 것.** 키는 저장소 루트 `.env`(gitignore됨)에만 둔다.
- `speaker_id` 는 지금 전사 단계가 `SPEAKER_00` 하나로 둔다 (화자 분리 미포함).
