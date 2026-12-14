# dub_translation — 영상 → 전사 → 한국어 더빙 번역 (EN·ZH 자동 판단)

> **한 줄 요약**: Colab 노트북 하나(`dub_translation.ipynb`)로 **음성 분리 → Whisper 전사 → Claude 번역 + 독립 검수**까지 한 번에. 원문이 영어인지 중국어인지 **자동으로 판단**해서 맞는 설정·프롬프트로 갈아탄다.

```
video.mp4 ─▶ [Demucs] 목소리 분리 ─▶ [Whisper] 언어 판단 + 전사 ─▶ [Claude] 언어 판단 + 번역 ─▶ [Claude] 검수(CED→CETC→수정) ─▶ *_transcript_ko.json
             Cell 3                    Cell 4~5                      Cell 6~8 (Cell 4 결과를 메모리로 그대로 이어받음)
```

---

## 1. 빠른 시작 (Colab, T4 GPU)

1. `dub_translation.ipynb` 를 Colab에서 열기 → 런타임 유형 **T4 GPU**
2. 왼쪽 🔑 **보안 비밀**에 `ANTHROPIC_API_KEY` 등록 → "노트북 액세스" 켜기
3. **Cell 1** 실행 → `/content/dubbing_interactive_workspace/input/` 에 영상 업로드 → **Cell 2** 맨 위 `VIDEO_NAME` 수정
4. **Cell 2 → 8** 순서대로 실행 → `<영상>_transcript_ko.json` 자동 다운로드

다른 영상은 Cell 2~5, 8만 다시 돌리면 된다 (1·6·7은 한 번이면 됨).

---

## 2. 파일 구성

```
dub_translation/
├── dub_translation.ipynb        # 전체 파이프라인 (Cell 1~8)
├── prompts/
│   ├── english/                 # 원문이 영어일 때
│   │   ├── step1_translate.txt          # ① 번역단
│   │   ├── step2_find_errors.txt        # ② CED  (오류 줄 찾기)
│   │   ├── step3_confirm_error_type.txt # ③ CETC (오류 유형 확인)
│   │   ├── step3_error_types.json       #    CETC 라벨 정의 (TOX/SAF/NAM/NUM/SEN/POL/NOT)
│   │   └── step4_fix.txt                # ④ 수정
│   └── chinese/                 # 원문이 중국어일 때 (구조 동일, 원문 언어 설명·예시만 다름)
├── .env.example                 # (로컬 실행용 빈 양식, 키 쓰지 말 것)
└── .gitignore                   # .env, 영상·소리, 대사가 든 결과 JSON 제외
```

- 프롬프트는 코드와 **분리된 txt**. 프롬프트만 고쳐도 동작이 바뀌게 했다. `//` 로 시작하는 줄은 사람용 주석이라 모델에 안 보낸다. `{{name}}` 자리는 코드가 채운다.
- 노트북은 프롬프트를 이 저장소에서 읽는다 (Colab에서는 Cell 6이 저장소를 `git clone --depth 1`).

---

## 3. 노트북 셀 구성

| Cell | 하는 일 | 핵심 변수·함수 |
|---|---|---|
| 1 | 패키지 설치 (ffmpeg, faster-whisper, demucs …) | |
| 2 | 영상 → 소리 추출 | `VIDEO_NAME`, `INPUT_VIDEO_PATH` |
| 3 | Demucs(htdemucs)로 목소리/배경음 분리 | `VOCALS_WAV` |
| 4 | **언어 판단** → faster-whisper large-v3-turbo 전사 → 줄마다 허용 시간·목표 음절 | `LANG`, `MIN_LANG_PROB` → `segments_manifest` |
| 5 | 전사 결과 저장 | `<영상>_transcript.json` |
| 6 | 번역 준비: `anthropic` 설치, 프롬프트 위치, API 키 | `PROMPTS_ROOT` |
| 7 | 번역단 + 검사단 코드 (함수 정의만) | `detect_language`, `run` … |
| 8 | **실행**: `segments_manifest` → 언어 판단 → 번역 → 검수 → 저장·다운로드 | `FORCE_LANG` → `<영상>_transcript_ko.json` |

Cell 1~4는 팀 파이프라인 e2e 데모 노트북의 Stage 0~2 코드를 그대로 가져왔다 (언어 판단만 추가).

---

## 4. 데이터 형식

**전사 결과 (Cell 4 `segments_manifest` = Cell 5 JSON = 번역 입력)**: 줄(segment) 배열
```json
{"segment_id": 1, "speaker_id": "SPEAKER_00", "start_sec": 0.14, "end_sec": 5.6,
 "orig_duration_sec": 5.46, "allowed_duration_sec": 5.84,
 "source_en": "In 2014, my beautiful wife ...",
 "target_ko_syllables": 29}
```
중국어면 `source_en` 대신 `source_zh`.

**번역 결과 (`*_transcript_ko.json`)**: 위 각 줄에 아래 칸이 붙는다

| 칸 | 언제 | 내용 |
|---|---|---|
| `translation_ko` | 항상 | 최종 한국어 더빙 대사 |
| `cetc` | 검사단이 고친 줄만 | `{"label": "NUM", "reason": "..."}` 오류 유형·이유 |
| `translation_before_revision` | 검사단이 고친 줄만 | 고치기 전 번역 |
| `asr_suspect` | 전사 오류가 의심되는 이름이 있을 때 | 표시만 함 (자동으로 고치지 않음) |

`*_transcript_ko.log.json`: 모델에 보낸 프롬프트·응답 전문, CED/CETC 판정 (디버깅용).

> 번역 코드(Cell 7)는 원문 칸을 `source_en` → `source_zh` → `source` → `text` 순서로 찾으므로, 다른 단계에서 만든 줄 배열도 그대로 넣을 수 있다.

---

## 5. 언어 자동 판단 (EN / ZH)

| 어디서 | 방법 | 결과 |
|---|---|---|
| **전사** (Cell 4) | 분리된 목소리를 Whisper가 듣고 판단 (`model.transcribe(language=None)`의 `info.language`, 말소리 앞 30초) | `en` → `language='en'`, 칸 `source_en` · `zh` → `language='zh'` + 간체·문장부호 `initial_prompt`, 칸 `source_zh` |
| **번역** (Cell 8) | ① `FORCE_LANG` → ② **앞단(전사)이 알려 준 언어** (`DETECTED_LANG`) → ③ 둘 다 없을 때만 원문 글자를 직접 셈: 한자 수 vs 영어 단어 수 (한자 1자 ≈ 1단어) | `zh` → `prompts/chinese/`, `en` → `prompts/english/` (`zh-CN`, `English` 같은 표기도 받음) |

- **안전장치**: Whisper 판단 확신(`language_probability`)이 `MIN_LANG_PROB = 0.80` 미만이거나 en/zh가 아니면 **전사하지 않고 멈춘다** (음악만 있음, 두 언어 섞임 등).
- **수동 지정**: Cell 4 `LANG = "en" | "zh"`, Cell 8 `FORCE_LANG = "en" | "zh"`.
- 앞단 값과 원문 글자가 달라 보이면 **앞단 값을 따르고 경고**한다. 앞단이 en/zh 밖의 언어(예: `ja`)를 주면 프롬프트가 없으므로 **멈춘다**.
- 앞단 값 없이 글자로 판단할 때, 칸 이름(`source_en`)과 실제 글자(중국어)가 다르면 **글자를 따르고 경고**한다.
- 판단 후의 전사 설정·프롬프트는 예전 언어별 버전과 **완전히 같다**.

| 검증 | 결과 |
|---|---|
| 영어 영상 / 중국어 영상 | `en` 98.3% / `zh` 99.7% → 정상 진행 |
| 잡음만 있는 소리 | 61.7% → 멈춤 |
| 예전 실행 기록 18개(영어 12·중국어 6)를 통합본에 재생 | 언어 판단·프롬프트·출력 **18/18 글자 단위 동일** |

---

## 6. 번역 구조: 번역단 + 검사단

| 단계 | 누가 | 하는 일 | 근거 논문 |
|---|---|---|---|
| ① 번역단 | 번역자 (호출 1번) | **대본 전체를 한 번에** 번역: 맥락 분석(장르·인물·이름·말투) → 줄마다 앞뒤 단서 → 관용구·속어 등 현상 탐지 → 자기 점검 → 번역 | #03 WMT24 문맥 번역, #05 CAP |
| ② CED | 독립 검사자 A (새 대화) | 치명적 오류가 있는 줄만 고름. 없으면 **여기서 끝** | #04 KNOTICED |
| ③ CETC | 독립 검사자 B (새 대화) | ②가 고른 줄의 오류 유형 분류. `NOT`이면 안 고침 | #04 KNOTICED |
| ④ 수정 | 번역자 | ②와 ③이 **모두** 오류라고 한 줄만 최소 수정 | |

- 모델: **Claude Haiku 5.5, thinking(추론) 끔** (수업 조건상 추론형 모델 사용 금지).
- 영상 1개에 호출 **2~4번** (오류 없으면 2번). 1~2분 영상 기준 약 **$0.003**.
- 두 검사자가 모두 동의해야 고치므로 멀쩡한 줄을 망치는 과수정이 적다.

---

## 7. 결과 요약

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

## 8. 주의

- **API 키는 절대 커밋하지 말 것.** Colab은 🔑 보안 비밀, 로컬은 `.env`(gitignore됨). 노트북은 출력(output)을 지운 상태로 커밋.
- 전사 결과·번역 결과 JSON에는 영상 대사가 들어 있어 `.gitignore`로 막아 두었다.
- `speaker_id`는 현재 Cell 4가 `SPEAKER_00` 하나로 둔다 (화자 분리 미포함).
