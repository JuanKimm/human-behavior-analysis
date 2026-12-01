# Jetson Orin Nano / Orin NX 환경 확인

이 문서는 `JuanKimm/human-behavior-analysis`의 `merge` 코드에서 보드별 설치 환경을 확인하는 절차입니다. 패키지 설치나 모델 다운로드를 수행하지 않습니다.

## 기준 파일의 출처와 의미

다음 세 파일은 `jetson-orin-nano` 브랜치의 커밋 `2e9043ece9509a9729c4ed753cd62f13a013c654`에서 그대로 가져왔습니다. 파일명과 기록 버전을 유지하며 출처를 `environment/jetson_profiles.json`에 저장했습니다.

| 대상 | 패키지 목록 | 시스템 기록 |
| --- | --- | --- |
| Jetson Orin Nano | `requirements-jetson-nano.txt` | 원본에 별도 시스템 기록 없음 |
| Jetson Orin NX | `requirements-jetson-nx.txt` | `environment-jetson-nx.txt` |

여기서 Nano는 **Orin Nano**입니다. 구형 Jetson Nano용 환경으로 적용하지 마십시오. 파일명 NX와 GPU 이름 `Orin`만으로 실제 보드를 확정할 수 없으므로 현재 장치의 `/proc/device-tree/model`도 검사합니다. 장치명이 모듈을 구분하지 못하면 `hardware: unconfirmed`로 보고합니다.

두 패키지 목록에는 NumPy 1.26.4, PyTorch 2.8.0, torchvision 0.23.0, OpenCV 4.11.0.86, Ultralytics 8.4.70이 기록되어 있습니다. NX 시스템 기록은 Python 3.10.12, JetPack 6.2.1+b38, L4T 36.4.4, PyTorch CUDA 12.6입니다. **Nano의 시스템 버전이 NX와 같다고 가정하지 않습니다.**

## 보드에서 실행

해당 Jetson에서 평소 사용하던 프로젝트 가상환경을 활성화한 뒤 저장소 루트에서 실행합니다. Windows PC에서 실행하는 명령이 아닙니다.

Orin NX:

```bash
python3 tools/check_jetson_environment.py --profile orin-nx
```

Orin Nano:

```bash
python3 tools/check_jetson_environment.py --profile orin-nano
```

화면 출력과 함께 `outputs/environment_orin-nx_<UTC시각>.json` 또는 `outputs/environment_orin-nano_<UTC시각>.json`이 생성됩니다. 다른 위치에 저장하려면 `--output outputs/my_environment.json`을 지정합니다.

## 확인 항목

- 보드 모델·아키텍처, Python, 설치된 JetPack·L4T 버전
- 선택한 보드의 기록 패키지 버전과 실제 설치 버전의 차이
- torchreid의 실제 설치 Git 커밋
- 주요 패키지 import와 PyTorch CUDA 가용성·행렬 연산
- torchvision의 CUDA NMS 연산: 패키지가 있어도 GPU 연산이 누락된 경우 구분
- `python -m pip check`의 의존성 오류
- 현재 PC 전처리·통합 환경 계약과의 불일치

`--metadata-only`는 import·GPU 연산을 생략해 설치 기록만 조사하는 옵션입니다. 이 옵션은 GPU 실행을 통과 처리하지 않습니다.

## 결과 해석

`checks_passed`는 **선택한 보드의 기록 패키지·확인 가능한 시스템 버전·GPU 시험·의존성 검사 통과**입니다. Nano의 시스템 기준은 원본이 없어 `not_recorded`로 남습니다. 이 결과가 모델 정확도, 영상 처리 속도 또는 PC/Colab과의 결과 동등성을 입증하지 않습니다. `integrated_e2e_validated`는 이 도구에서 항상 `false`입니다.

`needs_review` 또는 종료 코드 1이면 JSON의 차이·오류를 확인합니다. 차이가 있다는 이유만으로 PC 버전으로 일괄 업그레이드하지 마십시오. NX 원본에 기록된 `torchreid 1.4.0 requires tb-nightly, which is not installed.`도 숨기지 않고 의존성 문제로 표시합니다. 이 경고가 있다는 사실과 실제 import·GPU 연산의 성공 여부를 구분해 기록합니다.

## 설치와 통합 실행의 주의점

`requirements-jetson-*.txt`는 원본 환경의 **패키지 동결 목록**입니다. JetPack·CUDA·보드 이미지나 CUDA 지원 wheel의 배포 URL을 포함하지 않으므로, 이 파일에 대한 `pip install -r`만으로 동일 환경이 재현된다고 보장하지 않습니다. PyTorch·torchvision은 해당 JetPack에 맞는 CUDA 지원 빌드를 유지하고 NVIDIA 설치 절차를 확인해야 합니다.

현재 `merge`의 PC 전처리 계약은 NumPy 2.2.6을 요구하고, 통합 환경 검사도 PyTorch 2.13.0/torchvision 0.28.0 등의 버전을 요구합니다. Jetson 기록과 충돌하면 각각 `pc_preprocessing_contract: mismatch`, `integration_environment_contract: mismatch`가 출력됩니다. **이번 변경은 이 기존 검사를 우회하거나 Jetson 프로필을 통합 실행의 검증 프로필로 승인하지 않습니다.** 보드에서의 기준 영상 실행·결과 비교 후에 별도 실행 프로필을 적용해야 합니다.

참고:

- [NVIDIA JetPack 6.2.1](https://developer.nvidia.com/embedded/jetpack-sdk-621)
- [NVIDIA PyTorch for Jetson 설치 및 확인](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/)
- [기존 PC/Colab 환경 계약](ENVIRONMENT_REPRODUCIBILITY.md)
