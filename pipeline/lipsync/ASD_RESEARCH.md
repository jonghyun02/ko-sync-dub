# 다중 화자 추적과 화자 선택의 연구 근거

## 추가 연구와 구현 범위

| 연구 | 반영한 내용 |
|---|---|
| Wu 외, [Simultaneous Clustering and Tracklet Linking for Multi-Face Tracking in Videos](https://openaccess.thecvf.com/content_iccv_2013/papers/Wu_Simultaneous_Clustering_and_2013_ICCV_paper.pdf), ICCV 2013 | 짧은 얼굴 추적 구간의 군집화와 연결을 함께 고려한다는 아이디어를 적용했다. 논문의 HMRF 최적화는 사용하지 않았다. |
| Deng 외, [ArcFace](https://openaccess.thecvf.com/content_CVPR_2019/papers/Deng_ArcFace_Additive_Angular_Margin_Loss_for_Deep_Face_Recognition_CVPR_2019_paper.pdf), CVPR 2019 | 얼굴 특징 벡터의 각도를 비교하는 접근을 참고했다. 실제 특징 추출기는 [InsightFace buffalo_l](https://github.com/deepinsight/insightface/tree/master/model_zoo)의 w600k_r50.onnx다. 사전학습 가중치는 비상업 연구용이다. |
| Sharma와 Narayanan, [Audio-Visual Activity Guided Cross-Modal Identity Association](https://ieeexplore.ieee.org/document/10102534), IEEE Open Journal of Signal Processing 2023 | 여러 발화의 시청각 활동을 이용해 화자와 얼굴의 대응을 추정했다. 논문의 전체 알고리즘 대신 점수 누적과 선택 보류를 포함한 할당 규칙을 직접 구현했다. |
| Liao 외, [LR-ASD](https://doi.org/10.1007/s11263-025-02399-2), IJCV 2025 | [저자 코드](https://github.com/Junhua-Liao/LR-ASD/tree/1b6dcd2d8fc2895683de6508ec6294ec47d388ca)와 pretrain_AVA.model의 시청각 분류기, 보조 영상 분류기를 모두 사용했다. 두 분류기를 추론 단계에서 함께 쓰는 가중치는 이 실험에서 정했다. |
| Wang 외, [WeSpeaker](https://arxiv.org/abs/2210.17016), ICASSP 2023 | 화자 ID가 없을 때 [VoxCeleb ResNet34-LM 공개 가중치](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM)로 원음의 발화 특징을 구했다. 평균 연결 군집화와 편집 보류 규칙은 프로젝트에서 구현했다. |

### 직접 구현한 세부 조건

- **얼굴 연결**은 연속 트랙당 최대 5장을 눈·코·입 5점으로 정렬해 특징 벡터를 평균한다. 코사인 유사도가 0.4 이상인 쌍부터 연결하고, 이미 합쳐진 그룹의 다른 트랙과 시간이 겹쳐도 합치지 않는다. 120초보다 먼 쌍은 직접 비교하지 않는다.
- **시청각 점수**는 최대 75프레임 단위로 앞뒤 12프레임까지 포함해 계산한다. 정렬에 두 눈과 얼굴 상자를 사용하고 추적이 끊긴 구간을 보간하지 않는다. 후보가 구간의 65% 이상 검출돼야 하며 최종 선택에 최소 3프레임이 필요하다.
- **화자 ID 제공 시** 시청각 로그잇 차이에 2를, 영상 로그잇 차이에 1.25를 더한 뒤 15 대 85로 혼합한다. 경쟁 얼굴의 점수 하한은 −1.5다. 혼합점수에서 경쟁 점수에 0.65를 더한 값의 80%를 뺀다. 발화 길이의 제곱근을 이용해 가중 합산한다. 60초 단위 일대일 할당에서 보류 점수는 0.75다.
- **화자 ID를 가릴 때** 0.5초 이상 발화의 80차원 필터뱅크를 WeSpeaker에 넣고 유사도 0.25 기준으로 군집화한다. 짧은 구간은 독립적으로 취급한다. 시청각과 영상 점수 비율은 25 대 75이며 누적 점수 1.0을 초과해야 한다. 한 사람의 목소리가 여러 군집으로 갈라질 수 있어 여러 군집을 한 얼굴에 연결할 수 있다. 현재 근거가 −0.5 미만이면 보류하고, 배정된 얼굴이 없어도 구간 점수 2.5 초과 시 해당 후보를 사용할 수 있다.
- 위 수치는 검증 세션에서 정한 실험값이다. 추가 모델 학습은 수행하지 않았다. 검증에 사용한 조건과 실제 자동 전사의 차이는 별도로 확인해야 한다.

## 기존 방식과 공통 평가 근거

| 단계 | 근거 | 구현 범위 |
|---|---|---|
| 화자 판별 | Liao 외, [LR-ASD](https://doi.org/10.1007/s11263-025-02399-2), International Journal of Computer Vision, 2025. [공개 코드와 가중치](https://github.com/Junhua-Liao/LR-ASD/tree/1b6dcd2d8fc2895683de6508ec6294ec47d388ca) | `active_speaker.py`의 `load_model`과 `score`가 저자의 네트워크와 `pretrain_AVA.model`을 사용한다. 얼굴 영상과 원본 음성으로 후보별 점수를 얻는다. |
| 카메라 이동 보정 | Aharon 외, [BoT-SORT](https://arxiv.org/abs/2206.14651), 2022 프리프린트. [저자 구현](https://github.com/NirAharon/BoT-SORT/blob/main/tracker/gmc.py) | `face_tracks.py`의 `movement`와 `project`에서 이전 상자를 현재 좌표계로 옮긴 뒤 연결하는 아이디어를 적용했다. 칼만 필터와 외형 재식별은 사용하지 않는다. |
| 움직임 추정 | [Lucas와 Kanade, 1981](https://cseweb.ucsd.edu/classes/sp02/cse252/lucaskanade81.pdf), [Fischler와 Bolles, 1981](https://doi.org/10.1145/358669.358692) | OpenCV의 `calcOpticalFlowPyrLK`로 특징점을 추적하고 `estimateAffinePartial2D`와 RANSAC으로 이동, 회전, 균일 배율을 추정한다. |
| 얼굴 검출 | [InsightFace](https://github.com/deepinsight/insightface/tree/master/python-package) | LatentSync 설치본의 FaceDetector가 buffalo_l 검출기와 106점 랜드마크를 사용한다. 검출 크기는 512×512, 점수 하한은 0.5, 최소 상자 크기는 50×80픽셀이다. |
| 추적 평가 | Ristani 외, [Performance Measures and a Data Set for Multi-Target, Multi-Camera Tracking](https://arxiv.org/abs/1609.01775), 2016 | IDF1을 사용한다. 정답과 추적 ID를 영상별로 일대일 최적 배정하고, 전체 일치 수의 두 배를 정답 수와 예측 수의 합으로 나눈다. |
| 검증 데이터 | Donley 외, [EasyCom](https://arxiv.org/abs/2107.04174), [공식 분할](https://github.com/facebookresearch/EasyComDataset#data-split) | 검증은 세션 4와 12, 테스트는 세션 10과 11이다. 개발에 쓴 세션 1은 학습 분할이다. |

### 기존 legacy 모드의 자체 규칙

- `face_tracks.py`의 `assign`은 IoU가 0.3 이상인 일대일 대응만 이어 붙인다. 광류 추정에 실패하면 여러 얼굴의 크기와 이동량이 일치할 때만 공통 이동량을 사용한다. 모호하면 트랙을 새로 만든다. 전체 트랙 캐시도 프로젝트 구현이다.
- `active_speaker.py`의 `score`가 음성을 ±0.6초와 ±1초 순환 이동시켜 점수 차이를 계산한다. `learn_map`은 같은 장면에서 서로 다른 발화 두 개 이상의 근거를 요구한다. `route`는 후보 점수 차이와 매핑 일치 여부를 보고 선택하거나 보류한다. 단일 후보에는 별도 기준을 쓴다. 이 조건과 임계값은 자체 휴리스틱이다.
- 화면 밖 전용 분류기는 없다. 보류에는 화면 밖 발화, 짧은 구간, 얼굴 검출 누락, 낮은 확신이 모두 포함된다. [BoT-FaceSORT, ACCV 2024](https://openaccess.thecvf.com/content/ACCV2024/papers/Kim_BoT-FaceSORT_Bag-of-Tricks_for_Robust_Multi-Face_Tracking_in_Unconstrained_Videos_ACCV_2024_paper.pdf)는 관련 연구이며 이번 실행에는 포함하지 않았다.
- [LatentSync](https://arxiv.org/abs/2412.09262)는 선택된 얼굴의 입 모양을 합성하는 다음 단계다. EasyCom 검증은 얼굴 추적과 편집 대상 선택에 한정한다.
