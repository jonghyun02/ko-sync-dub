# 2차 번역단: 리듬 맞추기 (pipeline/translate/rhythm)

> **한 줄 요약**: 1차 번역의 뜻은 그대로 두고, 원화자가 **실제로 말한 시간**(쉼 뺀 시간)과 **입을 다물고 쉬는 자리**에 맞게 한국어를 고쳐 쓴다. 늘리지는 않는다. 고쳐 쓴 글이 뜻 검사를 통과하지 못하면 1차를 그대로 쓴다.

```
전사(whisperx.json, 낱말 시각) ─┐
분리된 목소리(vocals.wav) ──────┼─▶ ① 재기 ─▶ ② 고쳐 쓰기(Claude 1번) ─▶ ③ 고르기(뜻 검사) ─▶ ④ 쉼표로 바꾸기 ─▶ TTS
1차 번역(translator.run 결과) ──┘
```

---

## 1. 붙이는 법 (통합 담당께)

`translator.run` 바로 뒤에 한 번 부르면 된다. 1차 코드는 고치지 않았다.

```python
from pipeline.translate.translator import Claude, run
from pipeline.translate.rhythm import run_rhythm, context_from_log, RhythmError

llm = Claude(model=CLAUDE_MODEL, say=say)
rows, log = run(llm, manifest, lang=..., say=say)                       # 1차 (지금 그대로)
rows, log2 = run_rhythm(llm, rows, work / "s2_asr" / "whisperx.json",   # 2차 (새로)
                        st["vocals_wav"], context=context_from_log(log), say=say)
for r in rows:
    r["translated_ko"] = r.pop("translation_ko")                         # 다음 단계 칸 이름 (지금과 같음)
```

- **입력**: 1차 결과 줄 목록, 낱말 시각(`s2_asr/whisperx.json`, 이미 전사 단계가 저장함), 분리된 목소리 경로.
- **출력**: 줄마다 칸이 바뀌거나 붙는다.

| 칸 | 내용 |
|---|---|
| `translation_ko` | **TTS 에 넘길 최종 글** (쉼 자리에 쉼표가 들어감). 바뀌지 않은 줄은 1차와 같음 |
| `translation_ko_1st` | 1차 번역 (비교용) |
| `translation_ko_pauses` | 바뀐 줄만, 쉼 자리를 `/` 로 표시한 글 |
| `rhythm` | 빠르기·말한 시간·목표 음절·할 일·선택 결과 |

- **비용**: 영상 하나에 Claude 호출 1번 (Haiku, 시험한 4편은 편당 $0.0005~$0.0015). 고칠 줄이 없으면 호출 안 함.
- **설치**: 뜻 검사에 `unbabel-comet` 이 필요하다 (`pip install unbabel-comet`, 처음 한 번 모델 다운로드, CPU 로 돌아감). 영어 음절은 `cmudict`·`syllables` 가 있으면 그것으로 센다(실험과 같은 결과). 없으면 간단한 모음 세기로 대신한다.
- **확인만**: `--mock` 은 API·뜻 검사 없이 흐름만 돈다.
  ```
  python -m pipeline.translate.rhythm.rhythm_pass --rows 1차.json --words whisperx.json --vocals vocals.wav --out 2차.json --log 1차_log.json --mock
  ```
- **원문 언어**: 2차는 원문 글자(한자 수 vs 영어 단어 수)로 영어/중국어를 정한다 (`ASR_LANGUAGE` 를 따르지 않음).

---

## 2. 무엇을 왜 하나

| 단계 | 하는 일 | 왜 |
|---|---|---|
| ① 쉼 찾기 | 줄 안에서 목소리가 0.1초 이상 거의 없는 곳 = 쉼 | 쉼은 말한 시간이 아니다. 쉼까지 시간에 넣으면 한국어를 너무 길게 쓴다 |
| ① 말한 시간 T | 줄 길이 − 쉼 합계 | 입이 움직이는 시간에만 한국어를 넣기 위해 |
| ① 원화자 빠르기 | 이 줄 속도 ÷ 이 화자의 평균 속도 → 빠름/보통/느림 | 빨리 말한 줄은 한국어도 빠른 말투로 (기계처럼 몰아넣지 않고) |
| ① 목표 음절 | 한국어 속도 × T | 한국어 성우가 보통 속도로 말해서 들어가는 양 |
| ① 할 일 | 1차가 목표보다 확실히 길면 **줄이기**, 0.25초 이상 쉼이 있으면 **쉼 맞추기** | 늘리기는 안 함 (억지로 늘리면 어색함) |
| ② 고쳐 쓰기 | 줄마다 후보 2개(short, fit). 쉼 자리에서 한국어도 끊기게 **어순을 바꿈** | 원화자가 입을 닫는 순간 한국어도 쉬게 (쉼 길이까지 맞출 필요는 없음) |
| ③ 고르기 | 뜻 점수가 1차보다 0.10 넘게 떨어지지 않고, 1차보다 길지 않고, 말투(합쇼/해요/반말)가 같은 후보 중 목표에 가장 가까운 것 | 리듬 때문에 뜻이 망가지면 안 됨 → 못 지키면 1차 그대로 |
| ④ 쉼표 | `/` → 쉼표 (`, `) | TTS 는 `/` 를 모름. 팀 dubsel 은 쉼표로 끝나는 어절에서 덩어리를 우선 자르고 그 덩어리를 원문 쉼 시각에 둔다 |

---

## 3. 값과 근거

**표시**: [논문] 논문 값을 그대로 씀 · [추정] 논문 값으로 계산한 우리 추정 · [실험] 우리 4편 영상에서 보고 정함 · [설정] 근거 없이 정한 값 (바꿔 볼 수 있음)

| 값 | 어디에 | 표시 | 근거 |
|---|---|---|---|
| 한국어 조음 속도 5.99 음절/초, 표준편차 0.96 | 목표 음절 계산 | [논문] | 이나라 외 2017 (쉼 뺀 속도). 대화체도 비슷함: 유승미·이석재 2022 |
| 한국어 속도 범위 4.07 ~ 7.91 | 너무 빠르거나 느린 목표 막기 | [논문] | 위 평균 ± 2 표준편차 |
| 따라가는 정도 0.5 | 한국어 속도 = 5.99 × (1 + 0.5 × (배율 − 1)) | [추정] | Brannon 외 2023: 원문과 더빙의 속도 상관 0.44~0.58. 상관은 기울기와 같지 않고, 그 논문 속도는 쉼을 포함하므로 약한 근거 |
| 쉼 0.1초 이상 | 쉼 찾기 | [논문] | 이나라 외 2017; 유도영·신지영 2019 의 휴지 기준 |
| 살릴 쉼 0.25초 이상 | `/` 표시 | [논문] | Öktem 외 2019 (원문 쉼에 맞춘 운율 단위 정렬); Bain 외 2023 (WhisperX 낱말 시각 오차 약 0.2초라 그보다 긴 쉼만 믿음) |
| 2초 넘는 쉼 | 비유창(표시만) | [논문] | 유도영·신지영 2019 |
| 말한 시간 1초 미만 줄은 손대지 않음 | 줄이기·쉼 맞추기 대상 | [논문] | 김정선 2017: 짧은 발화는 원래 느리게 말함 → 짧은 줄 속도로 판단하면 틀림 |
| 뜻 점수 COMET-QE (wmt20-comet-qe-da) | 후보 뜻 검사 (정답 없이) | [논문] | Rei 외 2020 |
| 줄 길이를 말한 시간에 맞춤 (isochrony) | 전체 목표 | [논문] | Federico 외 2020; Tam 외 2022 |
| 조용함 = 줄 최대 소리보다 35dB 작음, 10ms 프레임 | 쉼 찾기 | [설정] | |
| 평균에서 0.5초 미만 줄 제외 | 화자 평균 속도 | [설정] | 전사 오류·감탄사 줄이 평균을 흔들지 않게 |
| 빠름 > 1.15, 느림 < 0.85 | 빠르기 표시 | [설정] | (1.16 / 0.84 = 이나라 외 2017 의 1 표준편차로 바꿀 수 있음. 다만 그 값은 화자 사이 차이) |
| 목표보다 10% 넘게 + 2음절 이상 길면 줄이기 | 할 일 | [설정] | |
| 쉼 조각 길이 ±2음절은 봐줌 | 고르기 점수 | [설정] | |
| 뜻 점수 하락 허용 0.10 | 고르기 | [설정] | |
| 줄 맨 앞 기능어(In, The, And, 那, 然后 …) 바로 뒤 쉼은 머뭇거림 → `/` 안 붙임 (시간에서는 뺌) | 쉼 찾기 | [실험] | 4편에서 "In / 2014", "The / ..." 를 살리면 한국어가 어색해짐 |
| 쉼표 대신 띄어쓰기만: '-의' 뒤, '-을/-를' 뒤, 보조용언(나면·있·싶·주·보·버리·놓·두) 앞 | ④ 쉼표 | [실험] | 4편·노래 실험에서 "지혜의, 말", "말을, 건네며" 처럼 어색해진 자리 |
| 말투가 1차와 같아야 함 | 고르기 | [실험] | 줄이다가 해요체 → 반말로 바뀌는 후보가 나옴 |

**한계 (정직하게)**
- 영어/중국어 → **한국어** 더빙 연구는 찾지 못했다. 더빙 논문들은 모두 영어가 원문이고 (영→스페인어·독일어·이탈리아어·프랑스어), 중국어 원문 근거는 사실상 없다. 한국어 속도 값은 한국어 말소리 연구에서 따왔다.
- [설정] 값들은 아직 사람 평가로 검증하지 않았다.
- 노래처럼 음을 길게 끄는 소리는 쉼·속도를 잘못 잰다 (실험해 봄). 말하는 영상용이다.
- dubsel 의 쉼 기준은 0.2초, 여기는 0.25초라 dubsel 이 우리보다 쉼을 조금 더 많이 자를 수 있다.
- MOSS-TTS 가 쉼표에서 실제로 쉬는지는 아직 확인 못 했다 (확인 부탁).

---

## 4. 참고 문헌

1. 이나라·신지영·유도영·김경화 (2017). 한국어 발화 속도의 지역, 성별, 세대에 따른 특징 연구. 『말소리와 음성과학』 9(1), 27–39. doi:10.13064/KSSS.2017.9.1.027
2. 유도영·신지영 (2019). 과제, 성별, 세대에 따른 휴지의 실현 양상 연구. 『말소리와 음성과학』 11(2), 33–44. doi:10.13064/KSSS.2019.11.2.033
3. 유승미·이석재 (2022). 한국어 낭독과 자유 발화의 운율적 특성. 『말소리와 음성과학』 14(2), 39–54. doi:10.13064/KSSS.2022.14.2.039
4. 김정선 (2017). 자연발화 음성 코퍼스에서 발화 속도에 대한 발화 길이의 영향. 『말소리와 음성과학』 9(1), 9–17. doi:10.13064/KSSS.2017.9.1.009
5. Öktem, A., Farrús, M., & Bonafonte, A. (2019). Prosodic Phrase Alignment for Machine Dubbing. *Interspeech 2019*, 4215–4219.
6. Bain, M., Huh, J., Han, T., & Zisserman, A. (2023). WhisperX: Time-Accurate Speech Transcription of Long-Form Audio. *Interspeech 2023*, 4489–4493.
7. Brannon, W., Virkar, Y., & Thompson, B. (2023). Dubbing in Practice: A Large Scale Study of Human Localization With Insights for Automatic Dubbing. *TACL* 11.
8. Federico, M., et al. (2020). From Speech-to-Speech Translation to Automatic Dubbing. *IWSLT 2020*, 257–264.
9. Tam, D., Lakew, S. M., Virkar, Y., Mathur, P., & Federico, M. (2022). Isochrony-Aware Neural Machine Translation for Automatic Dubbing. *Interspeech 2022*, 1776–1780.
10. Rei, R., Stewart, C., Farinha, A. C., & Lavie, A. (2020). Unbabel's Participation in the WMT20 Metrics Shared Task. *WMT 2020*, 911–920.

---

## 5. 파일

```
pipeline/translate/rhythm/
├── __init__.py       # run_rhythm, context_from_log, for_tts, RhythmError
├── rhythm_pass.py    # ① 재기 ② 프롬프트 ③ 고르기 ④ 쉼표 + CLI
├── prompt.txt        # 고쳐 쓰기 프롬프트 (// 줄은 사람용 주석, {{context}}·{{script}}·{{lines}} 는 코드가 채움)
└── README.md
```
