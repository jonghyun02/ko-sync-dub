# LR-ASD로 편집할 얼굴 선택하기

[사용한 논문, 공개 가중치와 자체 구현 범위](ASD_RESEARCH.md)

이 기능은 선택 사항이다. 서버를 실행하는 프로세스에 아래 환경 변수를 지정하면 다음 립싱크 작업부터 적용된다.

```powershell
$env:DUBAPP_LR_ASD_DIR = 'D:\project\LR-ASD'
```

[LR-ASD](https://github.com/Junhua-Liao/LR-ASD/tree/1b6dcd2d8fc2895683de6508ec6294ec47d388ca)의 해당 버전과 `weight/pretrain_AVA.model`이 필요하다. LatentSync 환경에서 torch, numpy, OpenCV, scipy, soundfile, python_speech_features가 필요하다. 컨테이너에서는 LR-ASD 폴더를 마운트하고 컨테이너 안의 절대 경로를 지정한다. 변수를 설정하지 않으면 기존 단일 얼굴 캐시 경로를 사용한다.

## 모드 선택

- `DUBAPP_ASD_MODE=auto`가 기본이다. LR-ASD가 활성화되고 LatentSync의 `checkpoints/auxiliary/models/buffalo_l/w600k_r50.onnx`가 있으면 context를 사용한다. 이 파일이 없으면 legacy로 처리한다.
- `DUBAPP_ASD_MODE=legacy`는 이전의 시차 점수와 인접 프레임 연결 방식을 유지한다. `context`를 명시하면 얼굴 특징 모델이 필요하다. 실행기에서는 `--asd-mode`로 지정할 수 있다.
- context는 InsightFace와 ONNX Runtime을 사용한다. 얼굴 특징은 영상 안에서 계산하고 이름이나 외부 인물 명단을 사용하지 않는다. [InsightFace 모델 사용 조건](https://github.com/deepinsight/insightface/tree/master/model_zoo)은 비상업 연구용이다.
- 화자 ID가 두 종류 미만이거나 빠진 구간이 있으면 원음으로 발화를 묶는다. [WeSpeaker ResNet34 LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/tree/f0c48c298fd835726c27956a5d617bad7115627e)의 `voxceleb_resnet34_LM.onnx`를 저장소의 `work/models/` 아래에 두거나 `DUBAPP_WESPEAKER_MODEL`로 파일 절대 경로를 지정한다. 이 파일이 없으면 발화별로 독립 판정한다. 자동 다운로드는 하지 않는다.
- WeSpeaker 모델의 SHA-256은 `7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068`이다. Wang 외, ICASSP 2023. 가중치의 [CC BY 4.0 라이선스](https://creativecommons.org/licenses/by/4.0/)와 원저자를 확인한다.

## context 처리 순서

1. 원본 영상과 같은 시간축의 분리된 보컬 `vocals_wav`와 5단계의 `manifest_mix.json`을 사용한다. 합성 음성은 `dub_vocals.wav`에서 가져온다.
2. 25fps 영상 전체에서 InsightFace로 얼굴을 검출한다. 광류와 RANSAC으로 카메라 이동을 추정해 이전 상자를 보정한다. 광류 추정에 실패하면 여러 얼굴의 크기가 유지되고 이동량이 일치하는 경우에만 공통 이동량을 적용한다. 일대일 연결이 모호하면 새 ID를 만든다.
3. 얼굴 특징이 비슷한 트랙을 연결한다. 같은 시각에 등장한 두 얼굴은 서로 다른 ID로 유지한다. 위에서 만든 연속 트랙은 입 모양 합성 단계까지 별도로 보존한다.
4. 발화 경계 앞뒤로 문맥을 포함해 LR-ASD 영상 단독 점수와 시청각 점수를 구한다. 겹말은 제외하고 4초 이하로 나눈 구간별로 후보를 비교한다. 60초 단위로 화자와 얼굴을 연결하며 알맞은 후보가 없으면 보류한다.
5. 얼굴 검출이 구간의 65% 이상이며 최소 3프레임 존재해야 한다. 0.6초보다 짧아도 다른 발화와 주변 프레임의 근거를 쓸 수 있다. 원래 트랙이 바뀌거나 중간에 끊기면 합성 버퍼와 정렬을 초기화한다. TTS의 유효 시간과 원음 발화가 겹치고 TTS가 들리는 프레임만 편집한다.
6. 작업 폴더의 `s6_lipsync/face_tracks.npz`에 트랙과 랜드마크를 저장한다. 25fps 영상 파일 해시와 검출 설정이 같으면 재사용한다. `s6_lipsync/latentsync/asd.json`에 후보 점수, 첫 검출 위치, 선택 사유와 편집 대상 프레임 수를 기록한다. 끝 프레임은 제외한다. `speaker_map.json`에는 매핑과 캐시 사용 여부를 기록한다. 트랙 번호는 영상 안에서만 유효하다. `speaker_source`에는 manifest, wespeaker, window 중 하나가 기록된다.

## 한계와 확인 방법

- 화면 밖 화자 전용 분류기는 없다. 심한 가림, 겹말, 잘못된 화자 그룹, 음악이나 웃음 등은 오선택과 누락을 유발할 수 있다. 한 문장 안에서 화자가 바뀌면 별도로 발화 구간을 나눠야 한다.
- 검증에는 원본 혼합음과 정답 발화 경계를 사용했다. 실제 서버는 분리 보컬과 자동 전사 결과를 사용하므로 같은 성능을 보장할 수 없다. 검증한 파일 길이는 최대 약 1분이다.
- 단위 테스트는 저장소에서 아래 명령으로 실행한다.

```powershell
python -m unittest discover -s tests -p test_context_asd.py
python -m unittest discover -s tests -p test_active_speaker.py
```
