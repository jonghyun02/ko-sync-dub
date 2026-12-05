# 립싱크 모델 비교 보고서

- 작성일: 2026-12-05
- 목적: 한국어 더빙 영상에 쓸 립싱크 모델 선정
- 비교 대상: MuseTalk 1.5, LatentSync 1.5, LatentSync 1.6

## 1. 결론

| 모델 | 판정 | 사유 |
|---|---|---|
| MuseTalk 1.5 | 사용 불가 | 생성 품질이 너무 낮음 |
| LatentSync 1.6 | 보류 | 해상도 2배로 품질은 가장 좋으나 추론 최소 VRAM 18GB로 요구 사양이 너무 높음 |
| **LatentSync 1.5** | **채택** | 품질 양호, 추론 최소 VRAM 8GB |

- 1차 립싱크 모델로 LatentSync 1.5 채택
- LatentSync 공통 문제로 한국어 발음 어색함, 고정 마스크로 인한 배경 부자연스러움 확인 (5절)

## 2. 비교 조건

| 항목 | 내용 |
|---|---|
| 영상 1 | TED, Angela Lee Duckworth, Grit. 정면 구간 193.4~207.8초, 측면 구간 277.5~292.3초 (영어 원본) |
| 영상 2 | 세바시 임정열 편 118.2~134.4초 (한국어 원본) |
| 소리 | 원음, 영어 TTS, 한국어 TTS. |
| 평가 | 결과 영상 육안 비교|

## 3. 모델별 결과

### 3.1 MuseTalk 1.5, 사용 불가

- 입 주변 생성 품질이 낮아 실제 더빙 영상에 쓸 수 없는 수준
- SyncNet 점수도 TTS 소리에서 1.98~3.49로 세 모델 중 가장 낮음

### 3.2 LatentSync 1.6, 보류

- 512×512 영상으로 학습, 1.5(256×256)보다 해상도 2배
- 입 주변이 가장 선명하고 품질도 가장 좋음
- 공식 추론 최소 VRAM 18GB, 요구 사양이 너무 높아 보류
- 입과 소리가 맞는 정도(SyncNet 점수)는 1.5와 거의 같음

### 3.3 LatentSync 1.5, 채택

- 256×256 해상도라 1.6보다 덜 선명하나 품질 양호
- 공식 추론 최소 VRAM 8GB
- SyncNet 점수가 1.6과 비슷한 수준

## 4. 측정 결과

- 줄: 위에서부터 MuseTalk 1.5, LatentSync 1.5, LatentSync 1.6
- 칸: 원본, 원음, TTS 2종. 노란 테두리가 그 순간 재생 중인 소리의 칸

TED 정면, 21초 지점

![TED 정면 비교](img/ted_front_compare.png)

세바시, 24초 지점

![세바시 비교](img/sebasi_compare.png)

## 5. LatentSync 문제점

### 5.1 한국어 발음이 어색함

- 학습 데이터가 HDTF, VoxCeleb2 등 영어 위주.한국어 데이터는 없음
- ㅡ처럼 영어에 대응하는 모음이 없는 한국어 발음에서 입 모양이 어색하게 생성됨

### 5.2 고정 마스크로 인한 배경 부자연스러움

- 얼굴을 정렬해 잘라낸 뒤 미리 정해진 모양의 마스크(`latentsync/utils/mask.png`) 영역을 다시 생성하는 방식
- 마스크 모양이 얼굴 크기나 배경과 상관없이 고정되어 있음
- 화면 속 얼굴이 작고 배경이 눈에 띄는 영상에서는 마스크 안에 들어간 배경까지 다시 생성되어 부자연스럽게 보임

## 6. 재현 방법

| 파일 | 내용 |
|---|---|
| `musetalk15_en_ko_compare_local.ipynb` | MuseTalk 1.5 비교 (로컬 실행판, `run_local.cmd`로 실행) |
| `latentsync_compare.py` | MuseTalk와 LatentSync 1.6 비교 |
| `ls15_compare.py` | MuseTalk, LatentSync 1.5, 1.6 세 모델 비교 |
| `clip_compare.py configs/sebasi.json` | 세바시 구간 자르기부터 TTS, 립싱크, 비교 영상, 점수까지 한 번에 실행 |