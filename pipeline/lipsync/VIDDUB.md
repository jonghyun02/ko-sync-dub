# 한국어 TTS에 VidDub 립싱크·측면 보호 적용하기

[실행기 코드](run_viddub.py) · [단독 재합성 CLI](viddub_job.py) · [원본 추적과 합성](viddub_protect.py) · [패치](viddub/ko-sync-dub.patch)

서버의 기본 립싱크 엔진은 **VidDub**(`run_viddub.py`)이며, 기본 합성 모드는 장면 분할 + **V2 측면·턱 보호(`DUBAPP_VIDDUB_MODE=profile`)**입니다.
환경변수 `DUBAPP_VIDDUB_MODE`로 `profile`(기본) · `mouth` · `jaw` · `raw` 중 선택할 수 있습니다.

완료된 작업 폴더에 대해 기존 렌더를 재사용하거나 보호 모드를 비교 실험하려면 아래 CLI(`viddub_job.py`)를 사용합니다. 작업 ID와 기존 렌더 경로는 실제 입력에 맞추고 출력 폴더는 실행마다 새로 지정한다.

## 기존 25fps VidDub 렌더가 있을 때

먼저 기존 렌더를 검토하고, 턱 아래에 가로선이 보이거나 손끝까지 덮인 구간에서 V2와 비교한다. TED 측면 18구간의 평균 Sync-C는 기존 7.468, V1 5.554, V2 6.679였다. 원본과 생성한 턱선의 높이가 다르면 V2에서 턱이 겹칠 수 있다. [측면 비교 화면](../../../lipsync-bench/profile/side/index.html) · [측정 결과](../../../lipsync-bench/profile/side/README.md)

마이크나 손가락이 입을 직접 가리면 V2의 입술 보호 범위 안으로 들어올 수 있다. 한국어 음성을 넣은 TalkVid 273번의 [2.52초](../../../lipsync-bench/profile/occlusion/compare_63.jpg)에서는 기존 렌더와 V2가 모두 마이크를 덮었다. 가려진 입 앞의 물체가 보존되는지는 [가림 실험](../../../lipsync-bench/profile/occlusion/index.html)처럼 직접 대조한다. V2는 물체를 분리하지 않는다.

```powershell
docker compose cp base.mp4 dub:/tmp/base.mp4
docker compose exec dub python /app/pipeline/lipsync/viddub_job.py --job /data/jobs/JOB_ID --rendered /tmp/base.mp4 --protect-profile --out-dir /tmp/profile-run
docker compose cp dub:/tmp/profile-run ./profile-run
```

`base.mp4`는 원본과 같은 장면, 같은 프레임 시작점, 같은 해상도, 같은 더빙 음성을 사용한 단일 렌더여야 한다. 여러 결과를 나란히 붙인 비교 영상은 입력으로 사용할 수 없다. 이 경로에서는 TTS와 VidDub 생성을 반복하지 않는다.

## 완료된 더빙 작업부터 생성할 때

```powershell
docker compose exec dub python /app/pipeline/lipsync/viddub_job.py --job /data/jobs/JOB_ID --protect-profile --out-dir /tmp/profile-render
docker compose cp dub:/tmp/profile-render ./profile-render
```

`state.json`의 원본, 더빙 보컬과 최종 믹스를 사용한다. `--prepare-only`로 입력을 먼저 확인할 수 있다.

| 비교 조건 | 옵션 | 동작 |
|---|---|---|
| 기존 VidDub | `--rendered base.mp4` | 기존 영상을 그대로 사용해 최종 음성을 붙인다. |
| V1 | `--rendered base.mp4 --protect-jaw` | 원본의 얼굴 윤곽을 따라 턱 외부의 변화를 줄인다. |
| V2 | `--rendered base.mp4 --protect-profile` | 측면에서도 입술 주위는 별도로 생성 영상을 유지한다. |
| V3 재현 전용 | `--rendered base.mp4 --protect-chin` | 검증에서 동기 손실이 커 채택하지 않았다. |

세 보호 옵션 중 하나만 선택한다. `--keep-jaw`는 장면별 로컬 생성 경로의 옵션이다. 보호 모드와 기존 렌더 재사용 경로에는 함께 쓰지 않는다.

**V3는 실제 더빙에 권하지 않는다.** [비교 영상](../../../lipsync-bench/profile/pathology/index.html)에서 V3는 원본 턱선을 남기면서 한국어 발음에 맞춰 생성한 턱의 움직임도 줄였다. 한국어 TTS를 사용한 TED 59구간에서 Sync-C 유지율은 V2 93.73%, V3 81.00%였다. V2에서 겹친 턱선이 보이면 기존 렌더를 먼저 확인한다. TED 338.48~345.48초의 경우 기존 렌더를 사용해 턱선이 한 줄로 보였다. [사례와 점수](../../../lipsync-bench/profile/pathology/README.md)

다중 화자 실험에서는 [paste_chin](../../../VidDub/viddub/full_context/chin_composite.py)에 `speaker_box`를 전달해 화자 영역 안쪽의 경계를 처리했다. 단일 화자 명령은 이 영역을 지정하지 않는다.

## 실행 결과 확인

- `inputs.json`에서 원본과 음성의 경로, 파일 해시, 해상도 및 프레임 수를 확인한다. `--rendered`가 없으면 새로 만든 기준 영상도 `base.mp4`로 남긴다.
- `protected.mp4`는 합성 직후의 무음 영상이다. 실제 더빙 결과는 최종 믹스를 붙인 `result_ls.mp4`다. 원래 서버 작업의 영상과 상태 파일을 덮어쓰지 않는다.
- 원본과 렌더의 시간축이 다르면 먼저 정렬한다. 얼굴 추적이 끊기는 프레임에서는 원본 입 모양을 사용한다. 화자가 여럿인 EasyCom에서는 별도로 선택한 화자 트랙에만 합성했다.

[실제 TED 10초 작업 비교](../../../lipsync-bench/profile/ted10/compare4.mp4) · [전체 비교 화면](../../../lipsync-bench/profile/index.html) · [점수 및 한계](../../../lipsync-bench/profile/REPORT.md) · [데이터셋](../../../lipsync-bench/profile/DATASETS.md)
