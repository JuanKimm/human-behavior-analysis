# 입력 카메라 설정 — 1차 수정본

기준: JuanKimm/human-behavior-analysis, merge 브랜치 커밋 `64a2e6126ace4b3ab27a09032fea82472ff2d7e3`.

## 적용 및 실행

압축 안의 파일을 기존 프로젝트 폴더 `D:\openpose\merge`에 폴더 구조 그대로 복사하여 같은 이름의 파일을 교체합니다. 전체 저장소가 아니라 변경·추가 파일만 포함합니다. 적용 전 현재 작업을 커밋하거나 별도 보관하세요. 기존 가상환경, 모델 가중치, 나머지 소스 파일이 필요합니다.

프로젝트 폴더에서 다음 순서로 실행합니다.

```powershell
# 기본 설정: 실제 영상 1개, 바닥 보정 없음
python run_mtmct_fall.py --check-config
python run_mtmct_fall.py

# 두 카메라 예제 (영상 경로와 보정값을 먼저 확인)
python run_mtmct_fall.py --config config/cameras_pair.json --check-config
python run_mtmct_fall.py --config config/cameras_pair.json
```

`--check-config`는 설정, 보정 파일, 영상 열기 및 FPS·프레임 수·해상도를 검사합니다. 전체 프레임 디코딩, 가중치 존재, 추론 환경, 실제 모델 실행까지 검사하지는 않습니다.

## 설정 방법

앞으로는 Python 코드 대신 `config/cameras.json`을 수정합니다. 별도 설정 파일은 `--config`로 선택합니다.

- `cameras`: 카메라별 `camera_id`, `enabled`, `source`, `calibration` 목록.
- `enabled: true`인 항목 수로 카메라 수를 결정합니다. 별도 개수 변수가 없어 목록과 숫자가 어긋나지 않습니다.
- `camera_id`: 중복 없는 양의 정수. 활성화 여부나 배열 순서를 바꿔도 ID를 다시 매기지 않습니다. 출력 순서는 ID 오름차순입니다.
- `source`: 녹화 영상 파일 경로. 활성 카메라끼리 같은 파일 경로를 중복 지정할 수 없습니다.
- `calibration`: 카메라별 바닥 보정 JSON 경로. 단일 카메라는 `null` 허용, 두 카메라는 모두 필수입니다.
- `runtime.device`: 기본 `cpu`. CUDA 환경이 준비되면 `cuda:0`으로 바꿉니다.
- `runtime.imgsz`: YOLO 입력 크기, 기본 640.
- `runtime.write_video`: 결과 영상 저장 여부.
- `runtime.display_width`: 카메라 한 화면의 출력 너비, 기본 1280. 두 카메라의 합성 영상 너비는 2560입니다.
- `runtime.output_root`: 실행 결과 저장 폴더.
- `weights`: YOLO와 ReID 가중치 경로. VideoPose3D·TCN·ST-DS·DBN 설정은 기존 `config/module_config.json`을 사용합니다.

JSON 내부의 상대 경로는 **프로젝트 루트 기준**입니다. Windows 절대 경로는 `D:/data/video.mp4`처럼 `/`를 쓰면 편리합니다. JSON에는 주석을 넣지 마세요. 명령행의 `--config` 상대 경로는 현재 터미널 폴더 기준입니다.

예제 파일:

| 파일 | 내용 |
| --- | --- |
| `config/cameras.json` | 기본 단일 입력, `videos/test1.mp4` |
| `config/cameras_single.json` | 별도로 보관한 단일 입력 예제 |
| `config/cameras_pair.json` | `videos/color7-415.mp4`, `videos/color7-435.mp4` 두 입력 예제 |
| `config/calibration/camera1.json`, `camera2.json` | 기존 코드의 바닥 대응점을 외부 파일로 이동 |

`cameras_single.json`이나 `cameras_pair.json`을 바꿔도 기본 설정 파일에는 자동 반영되지 않습니다. 수정한 파일을 `--config`로 지정하세요.

## 동작 범위와 보정 조건

이번 버전은 **동기화된 녹화 영상 1개 또는 2개**를 지원합니다. 활성 카메라가 0개 또는 3개 이상이면 실행을 거부합니다. 실시간 장치·RTSP 입력, 자동 시간 동기화, 3대 이상 전역 매칭은 포함하지 않습니다.

단일 입력에서는 검은색 보조 영상이 필요 없습니다. YOLO 배치, 로컬 추적기, 프레임 버퍼, 포즈 수집, 결과 영상이 실제 카메라 수에 맞게 동작합니다. 결과 영상도 한 화면으로 저장합니다.

단일 입력에서 바닥 보정이 없으면 픽셀 좌표를 미터 좌표로 대체하지 않습니다. 로컬 추적기의 동일 `(camera_id, local_id, epoch)` 연결을 바탕으로 GID를 유지하며, 장기 공백·품질 제한은 계속 적용합니다. **로컬 ID가 새로 바뀐 사람을 이전 GID로 재연결하는 기능은 이 모드에서 제공하지 않습니다.** 로컬 추적기 자체의 영상·외형 기반 추적은 유지합니다. 단일 입력에 유효한 바닥 보정을 제공하면 바닥 좌표 기반 경로를 사용합니다.

두 입력은 동일 FPS·동일 프레임 수이고 실제 촬영 시점도 사전에 동기화되어 있어야 합니다. 메타데이터 일치만으로 촬영 시점까지 동기화되었다고 판단하지 않습니다. 프레임 건너뛰기·재사용·시간 보정은 하지 않습니다.

두 카메라의 바닥 보정은 같은 원점·축·미터 단위를 사용해야 합니다. `world_frame` 문자열이 같다는 것만으로 실제 보정이 맞는 것은 아닙니다. 동봉한 대응점은 기존 코드의 **1280×720 촬영 배치용 값**이며, 새 카메라나 바뀐 위치에 그대로 사용할 수 없습니다. 입력 영상 해상도와 보정 해상도가 다르면 실행을 거부합니다. 이번 수정에서는 기존 bbox 하단 중앙 앵커를 유지하며, 3D 외부 파라미터 보정 기능을 새로 추가하지 않습니다.

## 유지되는 처리

- 두 카메라의 기존 매칭 기준·임계값·지연 버퍼 정책.
- GID 확정 이전의 동일한 연속 로컬 트랙 포즈를 낙상 분석용으로 복원하는 정책.
- 공개 추적 로그는 확정된 관측을 유지하고, 초기 복원 포즈는 별도로 저장.
- `(GID, camera)`별 포즈·낙상 이력과 품질에 따른 카메라 결과 선택.
- 기존 YOLO·ReID·VideoPose3D·낙상 모델 및 환경 검증 요구사항.

수정 대상 실행 진입점은 `run_mtmct_fall.py`입니다. 공유 추적 코어가 들어 있는 `mtmct_delayed_realtime_v4-2-2.py`도 함께 교체해야 합니다. 해당 파일의 독립 실행용 CLI를 새 JSON 방식으로 전환한 것은 아닙니다.

각 실행 폴더에는 `camera_config.json`에 실제 적용된 카메라·경로·옵션을 기록합니다. 이 파일은 `mtmc-camera-run/1` 형식의 실행 기록이며, `--config`로 다시 읽는 입력 설정 파일은 아닙니다. 보정 결과는 `calibration.json`, 처리 결과는 기존 `summary.json` 등에 저장합니다.

## 변경 파일

교체: `run_mtmct_fall.py`, `mtmct_delayed_realtime_v4-2-2.py`, `src/mtmc_fall/{contracts,tracking,video,output,pipeline}.py`.

추가: `src/mtmc_fall/{camera_config,calibration}.py`, 설정 JSON 5개, `tests/test_camera_options.py`, 이 안내와 검증 결과 JSON.

## 검증 결과

- 신규 테스트 20개 통과. 설정 검증, 단일·두 카메라, 임의의 카메라 ID, 바닥 보정 유무, 초기 포즈 복원, 입력부터 결과 영상 저장까지 포함합니다.
- 기존 초기 포즈·통합 회귀 테스트 23개 통과. 실제 체크포인트가 필요한 테스트 1개는 제외했습니다.
- 기존 추적 코어 self-test: 총 77개 중 69개 통과, 실제 모델 의존 테스트 8개 건너뜀.
- 원본과 수정본에 동일한 두 카메라 합성 관측을 입력한 5개 시나리오·총 900프레임에서 GID·매칭 진단·이벤트·버퍼 출력이 동일했습니다.

검증 환경은 Python 3.12.14, NumPy, OpenCV-headless, LAP, pytest를 사용했습니다. 이 환경에서 Torch·Ultralytics와 실제 가중치를 통한 추론은 수행하지 않았습니다. 전체 연결 테스트는 AI 모델 출력을 대체하고 실제 영상 입출력과 추적·낙상 파이프라인 연결을 검사했습니다. 따라서 사용자 영상에서의 정확도·속도·Jetson 실행 여부는 별도 실측이 필요합니다. 설치 의존성 파일은 변경하지 않았습니다.

원래 merge 브랜치 테스트 파일이 함께 있는 프로젝트에서 재실행할 수 있습니다.

```powershell
python tests/test_camera_options.py
python -m pytest -q tests/test_initial_pose_history.py tests/test_mtmct_integration.py -k "not shared_models_reset"
python mtmct_delayed_realtime_v4-2-2.py --self-test
```
