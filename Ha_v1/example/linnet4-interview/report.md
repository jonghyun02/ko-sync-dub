# 전단 v2 실행 리포트 — linnet4-interview

- 최종 상태: **SUCCESS**
- run_id: 20261212_184905 | config_hash: a05790306559
- 입력 영상: linnet4-interview.mp4 | 길이: 18920 ms | 장치: cuda
- 분리/정제 방식(enhance.method): demucs
- 배경음 스템(최종 리믹스용): audio/bgm_48k.wav

## 단계

| 단계 | 상태 | 필수 | 시간(초) | 오류 |
|---|---|---|---|---|
| S0 | SUCCESS | 예 | 8.347 |  |
| S1 | SUCCESS | 아니오 | 1.538 |  |
| S2 | SUCCESS | 예 | 2.743 |  |
| S3 | SUCCESS | 예 | 2.453 |  |
| S4 | SUCCESS | 예 | 16.81 |  |
| S6 | SUCCESS | 아니오 | 0.024 |  |
| S8 | SKIPPED | 아니오 | 0.0 |  |
| S9 | SUCCESS | 예 | 0.004 |  |
| S6j | SUCCESS | 아니오 | 0.001 |  |

## 결과 요약

- 구간 수: 3
- 화자 수: 1 (구간 기준: SPK_00)
- 단어 수: 51
- 미정렬 단어 비율: 0.0% (0/51, 보간으로 시간을 채운 단어)

| seg_id | 화자 | 시작(ms) | 끝(ms) | 단어 | 미정렬 | 문장 |
|---|---|---|---|---|---|---|
| s0001 | SPK_00 | 221 | 10113 | 25 | 0.0% | Apollo 11 is the one we remember, the first lunar landing, and we went from Apollo 11 through Apollo 13, had the failed oxygen tank. |
| s0002 | SPK_00 | 10774 | 13057 | 13 | 0.0% | They did not land, but they went to the moon and came back. |
| s0003 | SPK_00 | 13297 | 18503 | 13 | 0.0% | We went all the way to Apollo 17 before the program was ended. |

## 불변식 검사

| ID | 내용 | 결과 | 상세 |
|---|---|---|---|
| I0 | 구간 1개 이상 | 통과 |  |
| I1 | 정수 ms, 음수 없음, start<=end | 통과 |  |
| I2 | 단어 순서 | 통과 |  |
| I3 | 단어가 구간 안 | 통과 |  |
| I4 | 구간 시간순·비겹침 | 통과 |  |
| I5 | seg_id 유일 | 통과 |  |
| I6 | 영상 길이 이내 | 통과 |  |
| I7 | vocals wav 16 kHz | 통과 |  |

## 모델 로드 횟수

{'demucs': 1, 'pyannote': 1, 'whisper': 1, 'whisper_align': 1}

## 미구현 / 미확인

- S5 겹침 분리 (separate.enabled=false, 미구현)
- S7 시각 메타 / meta_lip.json / w_lip (T10 미착수)
- S9 보정 모델 (calibration.json 미생성)
- 화자쌍 참조 임베딩 코사인 표 (미구현)
