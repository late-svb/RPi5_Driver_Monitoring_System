# 졸음·부주의 운전 감지 시스템 (Driver Monitoring System on Raspberry Pi 5)

라즈베리파이 5와 USB 웹캠 한 대로 운전자의 **졸음 3종(눈 감김·하품·고개 떨굼)**과 **부주의 3종(핸들 이탈·휴대폰 사용·시선 이탈)**을 실시간으로 감지해 경고하고, **손 제스처 3종으로 음악을 제어**하는 On-Device AI 시스템입니다(4인 팀, 최종 프로젝트). 얼굴은 사전학습된 MediaPipe Face Landmarker로, 손·휴대폰·제스처·귀는 팀이 직접 촬영·라벨링한 679장으로 학습한 YOLOv8n 8클래스 모델로 판정하며, 파이 5 CPU만으로 **≈13 FPS, 검출 mAP50 0.989, 모델 11.6 MB, 경고 반응 1.0~2.0초**로 목표 5개를 모두 달성했습니다.

- **담당 (이도성):** 4인 공동 진행 — 기획, 학습 데이터 촬영·라벨링, YOLOv8n 학습, 판정 로직 구현, 시연까지 전 과정을 팀원과 함께 수행
- **팀원 (정성하, 조성준, 홍승지)**

> 📑 발표 자료: [DMS_presentation.pdf](docs/presentation/DMS_presentation.pdf) · 시연 영상: [demo.mp4](docs/presentation/demo.mp4)

[![Demo](docs/demo_scenarios.jpg)](docs/demo_scenarios.jpg)

## System Overview

[![System Architecture](docs/system_architecture.png)](docs/system_architecture.png)

### System Flow

1. **USB 웹캠** → 640×480 프레임을 한 번 읽어 두 갈래로 나눕니다.
2. **MediaPipe Face Landmarker** → 원본 프레임에서 얼굴 랜드마크 478점과 얼굴 회전 행렬을 얻어 EAR(눈), MAR(입), pitch(고개 각도)를 계산합니다. VIDEO 모드로 첫 프레임 이후에는 추적만 해 파이에서도 빠르게 동작합니다.
3. **YOLOv8n (ONNX + OpenCV DNN)** → 좌우반전 후 가상 핸들을 그린 프레임에서 2프레임마다 손·휴대폰·제스처·귀 8클래스를 검출합니다.
4. **판정 로직** → 3초 캘리브레이션 기준값, 지속시간 Timer, 히스테리시스, 다수결, 쿨다운으로 순간 오검출을 걸러 졸음·부주의·제스처를 판정합니다.
5. **파이 화면** → 빨간 테두리, 경고 문구, 상태 박스, 재생목록 패널을 표시합니다.
6. **PC 브라우저 (Flask :5000)** → 파이에는 스피커가 없으므로 같은 네트워크의 PC 브라우저가 경고음·경고 배너·mp3 재생을 맡습니다.

## 주요 기능

| 구분 | 판정 | 조건 | 유지 시간 | 화면 경고 |
| --- | --- | --- | --- | --- |
| 졸음 | 두 눈 감김 | 좌·우 EAR이 개인 임계값 미만 | 1.5초 | `DROWSY!` |
| 졸음 | 하품 | MAR > 0.40 | 1.5초 | `DROWSY!` |
| 졸음 | 고개 떨굼 | 기준 각도보다 15° 이상 숙임 | 1.0초 | `DROWSY!` |
| 부주의 | 핸들 이탈 | 핸들 위 손 0개 | 2.0초 | `HANDS OFF WHEEL!` |
| 부주의 | 휴대폰 사용 | 휴대폰 검출 | 1.0초 | `PHONE IN USE!` |
| 부주의 | 시선 이탈 | 귀가 1개만 보임 | 2.0초 | `EYES ON ROAD!` |
| 제스처 | 엄지 오른쪽 / 왼쪽 | 다음 곡 / 이전 곡 | 0.5초 | `NEXT TRACK` / `PREV TRACK` |
| 제스처 | V 사인 | 재생 / 일시정지 | 0.5초 | `PLAY` / `PAUSE` |
| 제스처 | 엄지 위 / 아래 | 볼륨 +10% / −10% | 0.5초 | `VOL` |

### 개발 목표 대비 결과

| 항목 | 목표 | 결과 | 근거 |
| --- | --- | --- | --- |
| 처리 속도 | ≥ 10 FPS | ≈13 FPS | 파이 5 CPU, 얼굴 + YOLO 동시 실행 (YOLO는 2프레임마다) |
| 모델 크기 | ≤ 15 MB | 11.6 MB | YOLOv8n, 파라미터 3.0M, ONNX |
| 검출 정확도 | mAP50 ≥ 0.90 | 0.989 | Precision 0.964, Recall 0.988 |
| 경고 반응 | ≤ 2초 | 1.0~2.0초 | 시속 100 km에서 2초 = 약 55.6 m |
| 판정 기능 | 9가지 | 9가지 | 졸음 3 · 부주의 3 · 제스처 3 |

### 입출력

| 구분 | 내용 |
| --- | --- |
| 입력 | USB 웹캠 640×480 (`/dev/video*` 자동 탐색) |
| 파이 화면 | 카메라 영상 + 가상 핸들 + 경고 문구 + 오른쪽 음악 패널 |
| PC 브라우저 | `http://<파이 IP>:5000` — 경고음, 경고 배너, mp3 재생 |
| 키보드 | `SPACE` 재생/일시정지, `N`/`P` 곡 이동, `+`/`-` 볼륨, `c` 재보정, `A`/`R` mp3 추가/새로고침, `q` 종료 |

## 동작 원리

### MediaPipe Face Landmarker — 졸음

[![MediaPipe Principle](docs/mediapipe_principle.png)](docs/mediapipe_principle.png)

- **EAR** = (|p2−p6| + |p3−p5|) / 2|p1−p4| — 눈마다 6점, 눈을 감으면 0에 가까워짐
- **MAR** = |top − bottom| / |left − right| — 입을 크게 벌릴수록 커짐
- **pitch** = atan2(R[2][1], R[2][2]) — 얼굴 회전 행렬에서 고개 숙임 각도를 구하고 시작 기준과의 차이로 판정

### YOLOv8n — 손·휴대폰·제스처·귀

[![YOLO Principle](docs/yolo_principle.png)](docs/yolo_principle.png)

- 입력 320을 8·16·32배로 줄인 40×40, 20×20, 10×10 격자(총 2,100칸)에서 예측합니다. 입력 640 대비 계산량이 약 1/4입니다.
- 칸마다 박스 4개 값 + 클래스 점수 8개 = 12개 값을 출력해 ONNX 출력은 `(1, 12, 2100)`입니다.
- 클래스별 신뢰도 임계값으로 거른 뒤 NMS로 겹친 후보 중 1등만 남깁니다.

## 구현 상세

### ① 개인별 EAR 캘리브레이션

눈 크기는 사람마다 달라 고정 임계값으로는 오탐이 생깁니다. 시작 후 3초 동안 정면을 보게 하고 좌·우 EAR의 중앙값을 기준값으로 잡은 뒤, 그 60%를 임계값으로 사용합니다. 극단적인 값은 0.12~0.22로 제한하고, `c` 키로 언제든 다시 잴 수 있습니다. 고개 각도도 같은 3초 동안의 중앙값을 기준 자세로 저장합니다.

```
th_l = clip(median(calib_l) * 0.6, 0.12, 0.22)
# 시연 실측: 기준 EAR 좌 0.365 · 우 0.335 → 임계값 좌 0.219 · 우 0.201
```

### ② 지속시간 Timer와 히스테리시스

모든 판정은 조건이 정해진 시간 이상 유지될 때만 동작해 깜빡임, 말하기, 순간 오검출을 무시합니다.

- `Timer` 클래스: 조건이 참이 된 시각을 기억해 유지 시간을 반환하고, 조건이 깨지면 초기화
- `EyeState`: 최근 3프레임 EAR 평균으로 노이즈를 줄이고, 한 번 감김으로 판정되면 임계값 × 1.1을 넘어야 다시 뜬 것으로 보는 히스테리시스 적용
- 한쪽 눈만 감김은 0.3초 이상일 때만 표시(양쪽 눈 깜빡임 시점 차이 무시), 경고 대상은 아님
- 고개를 숙이다 얼굴이 사라지면 고개 떨굼 타이머를 그대로 유지

[![Drowsy Timeline](docs/drowsy_timeline.png)](docs/drowsy_timeline.png)

| 두 눈 감김 | 하품 | 고개 떨굼 |
| --- | --- | --- |
| [![Eyes Closed](docs/drowsy_eyes_closed.jpg)](docs/drowsy_eyes_closed.jpg) | [![Yawn](docs/drowsy_yawn.jpg)](docs/drowsy_yawn.jpg) | [![Head Down](docs/drowsy_head_down.jpg)](docs/drowsy_head_down.jpg) |

### ③ 부주의 판정 — 박스 중심만 사용

세 판정 모두 박스의 경계가 아닌 **중심**만 사용하므로, 박스 정밀도(mAP50-95 0.686)가 상대적으로 낮아도 판정 품질에 영향이 작습니다.

- **핸들 이탈:** 손 박스 중심이 가상 핸들 반지름 × 1.5 안이면 `ON WHEEL`. 핸들 위 손이 0개인 상태가 2.0초 지속되면 경고하고, 한 손 운전은 경고하지 않음
- **휴대폰 사용:** 휴대폰이 1.0초 이상 보이면 경고 + 경고등 점멸. 사라진 뒤에도 1.0초 유지해 경고가 깜빡이지 않게 함
- **시선 이탈:** 정면은 귀 2개, 고개를 돌리면 1개만 보이는 점을 이용. 얼굴 박스 주변의 귀만 인정하고, 최근 6프레임 다수결로 2↔1 깜빡임을 거른 뒤 귀 1개가 2.0초 지속되면 경고. 귀 0개는 검출 실패로 처리

| 핸들 이탈 | 휴대폰 사용 | 시선 이탈 |
| --- | --- | --- |
| [![Hands Off](docs/distract_hands_off.jpg)](docs/distract_hands_off.jpg) | [![Phone](docs/distract_phone.jpg)](docs/distract_phone.jpg) | [![Eyes Off](docs/distract_eyes_off.jpg)](docs/distract_eyes_off.jpg) |

### ④ 제스처 음악 제어 — 한 번 유지 = 한 번 실행

[![Gesture](docs/gesture_next_track.jpg)](docs/gesture_next_track.jpg)

| 제스처 | 동작 | 유지 / 쿨다운 |
| --- | --- | --- |
| 엄지 오른쪽 / 왼쪽 | 다음 곡 / 이전 곡 | 0.5초 / 1.0초 |
| V 사인 | 재생 / 일시정지 | 0.5초 / 1.5초 |
| 엄지 위 / 아래 | 볼륨 +10% / −10% | 0.5초 / 1.5초 |

- 실행 플래그 + 쿨다운으로 제스처를 계속 들고 있어도 한 번만 실행되게 해 연속 곡 넘김을 방지
- 0.3초 유예 시간: 모델이 순간적으로 제스처를 놓쳐도 계속 든 것으로 간주
- 여러 제스처가 동시에 잡히면 신뢰도가 가장 높은 것만 채택

### ⑤ 파이에서 YOLO 실행 — ONNX + OpenCV DNN

Colab에서 학습한 모델을 ONNX(opset 12)로 내보내 파이에서는 PyTorch·Ultralytics 없이 `cv2.dnn.readNetFromONNX`만으로 추론합니다. Letterbox 전처리, 출력 `(12, 2100)` 해석, 클래스별 임계값(hand 0.35, phone 0.40, 제스처 0.45, ear 0.35), `cv2.dnn.NMSBoxes`를 직접 구현했고, 출력 클래스 수를 읽어 1~8클래스 모델 모두 같은 코드로 동작합니다.

### ⑥ PC 브라우저 출력 — Flask 웹 서버

파이 5에는 스피커가 없어 Flask 서버를 백그라운드 스레드로 띄우고 PC 브라우저를 출력 장치로 사용합니다. 브라우저는 `/status`를 주기적으로 읽어 경고 배너·경고음을 출력하고(경고 중에는 음악 볼륨을 30%로 낮춤) `/music/<i>`로 mp3를 스트리밍하며, 재생 위치는 `/report`로 파이에 다시 보고해 파이 화면의 재생목록 패널과 동기화합니다. 별도 앱 설치 없이 브라우저 접속만으로 동작합니다.

## 모델 학습

[![Training Pipeline](docs/training_pipeline.png)](docs/training_pipeline.png)

### 학습 조건 = 실행 조건

- **가상 핸들 포함:** `capture_hand.py`로 실행 화면과 똑같이 좌우반전 + 가상 핸들이 그려진 화면을 그대로 저장
- **핸들 색 고정:** 모든 클래스에서 같은 색을 써서 색이 정답 힌트가 되지 않도록 함
- **반전 증강 끔:** `fliplr = 0`, `flipud = 0` — 좌↔우, 위↔아래가 뒤집히면 엄지 방향 라벨이 틀어지므로 비활성화

### 학습 데이터 (팀원 직접 촬영 679장 · 박스 2,621개)

| 클래스 | 용도 | 학습 이미지 / 박스 | 검증 이미지 / 박스 |
| --- | --- | --- | --- |
| hand | 핸들 위 손 판정 | 519 / 867 | 128 / 219 |
| phone | 휴대폰 경고 | 208 / 208 | 52 / 52 |
| thumb_left | 이전 곡 | 24 / 24 | 5 / 5 |
| thumb_right | 다음 곡 | 19 / 19 | 4 / 4 |
| v_sign | 재생 / 일시정지 | 34 / 34 | 8 / 8 |
| thumb_up | 볼륨 + | 59 / 59 | 14 / 14 |
| thumb_down | 볼륨 − | 19 / 19 | 4 / 4 |
| ear | 시선 이탈 (귀 개수) | 529 / 870 | 129 / 215 |

이미지마다 가장 희소한 클래스 기준으로 묶어 80 : 20으로 분할해(학습 547장 · 검증 132장) 검증셋에 모든 클래스가 포함되도록 했습니다.

### 학습 설정 (전이학습)

| 항목 | 설정 |
| --- | --- |
| 시작 가중치 | `yolov8n.pt` (COCO 80클래스 사전학습) → Head를 8클래스로 교체해 미세조정 |
| 환경 | Google Colab · Tesla T4 · Ultralytics YOLOv8 |
| imgsz / batch | 320 (파이 추론과 동일) / 16 |
| epochs | 최대 100 · patience 20 → 63 epoch 조기 종료 (최고 43 epoch), 약 6분 |
| 증강 | mosaic · HSV 등 기본값, flip lr / ud = 0 |

### 학습 결과 — 검증 mAP50 0.989

| 클래스 | P | R | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| hand | 0.965 | 0.963 | 0.971 | 0.689 |
| phone | 0.981 | 1.000 | 0.995 | 0.656 |
| thumb_left | 1.000 | 0.987 | 0.995 | 0.528 |
| thumb_right | 0.934 | 1.000 | 0.995 | 0.721 |
| v_sign | 0.924 | 1.000 | 0.995 | 0.918 |
| thumb_up | 0.969 | 1.000 | 0.995 | 0.708 |
| thumb_down | 0.975 | 1.000 | 0.995 | 0.636 |
| ear | 0.964 | 0.953 | 0.975 | 0.630 |
| **all** | **0.964** | **0.988** | **0.989** | **0.686** |

검증 박스가 4~5개뿐인 제스처 클래스(thumb_left, thumb_right, thumb_down)의 수치는 참고용입니다. 추론 속도는 T4 기준 2.5 ms/장입니다.

| 학습 곡선 | 검증 이미지 예측 |
| --- | --- |
| [![Results](docs/train_results.png)](docs/train_results.png) | [![Val Pred](docs/val_batch0_pred.jpg)](docs/val_batch0_pred.jpg) |

## 트러블슈팅

### ① 손이 없는데 ON WHEEL로 검출됨

**현상:** 손을 내린 상태인데도 핸들 위치에서 `ON WHEEL`이 검출되어 `HANDS ON WHEEL 2`로 판정되었습니다.

**원인:** 라벨링 초기에 손을 `on_wheel` / `off_wheel` 두 클래스로 나눴다가 학습 시 둘 다 `hand`로 병합했는데, 일부 사진에서 손이 없는 옷 위에 `off_wheel` 박스가 그려져 있었습니다. 병합 후 이 박스가 "손"으로 학습되면서 같은 구도의 옷 무늬를 손으로 검출했습니다.

**해결:** 잘못 그린 박스가 있는 사진 4장을 삭제하고 재학습했습니다. 버그의 원인이 코드가 아니라 데이터에 있을 수 있다는 것을 확인한 사례입니다.

| 증상 | 원인 (잘못된 라벨) | 해결 후 |
| --- | --- | --- |
| [![Before](docs/ts_before.jpg)](docs/ts_before.jpg) | [![Cause](docs/ts_cause.jpg)](docs/ts_cause.jpg) | [![After](docs/ts_after.jpg)](docs/ts_after.jpg) |

| 구분 | Before | After |
| --- | --- | --- |
| 손 없이 핸들 위치 | `ON WHEEL` 오검출 → `HANDS ON WHEEL 2` | 박스 없음 → 2초 후 `HANDS OFF WHEEL!` 정상 경고 |
| 학습 데이터 | 옷 위 `off_wheel` 박스 포함 | 해당 사진 4장 삭제 후 재학습 |

## 하드웨어

### BOM

| 부품 | 모델 / 사양 | 수량 | 용도 / 인터페이스 |
| --- | --- | --- | --- |
| SBC | Raspberry Pi 5 (Raspberry Pi OS 64-bit) | 1 | 얼굴·YOLO 추론, 판정, Flask 서버 |
| 카메라 | USB 웹캠 640×480 | 1 | 운전자 영상 입력 (USB) |
| PC | 같은 네트워크의 PC | 1 | 브라우저로 경고음·음악 출력 (Wi-Fi/LAN, HTTP :5000) |

### 모델

| 모델 | 파일 | 입력 | 역할 |
| --- | --- | --- | --- |
| MediaPipe Face Landmarker | `face_landmarker.task` | RGB 원본 프레임 | 얼굴 478점 + 회전 행렬 (사전학습) |
| YOLOv8n 8클래스 | `hand_phone_yolo.onnx` (11.6 MB) | 320×320 Letterbox | 손·휴대폰·제스처·귀 검출 (직접 학습) |

## 소프트웨어 구조

```
RPi5_Driver_Monitoring_System/
├── requirements.txt            # 파이 venv 설치 목록
├── dms_raspberrypi5/
│   ├── view.py                 # 메인 실행 파일 (얼굴 + 손 판정, 화면 표시)
│   ├── test_face.py            # 카메라 자동 탐색, EAR · MAR 계산 (단독 실행 시 얼굴 · FPS 확인)
│   ├── music_gesture.py        # 음악 상태 · 재생목록 패널
│   ├── music_web.py            # Flask 웹 서버 (PC 브라우저 재생 · 경고음, 포트 5000)
│   ├── capture_hand.py         # 학습용 사진 촬영 도구 (가상 핸들 포함 저장)
│   ├── face_landmarker.task    # MediaPipe 얼굴 모델 (사전학습)
│   ├── hand_phone_yolo.onnx    # 직접 학습한 YOLOv8n 8클래스 모델 (입력 320)
│   ├── music/                  # mp3 넣는 폴더 (음원은 저작권 때문에 미포함)
│   └── train/hand_train.ipynb  # 모델 학습 노트북 (Google Colab, T4 GPU)
└── docs/                       # README 이미지, 발표 자료, 시연 영상
```

## 결론 및 고찰

- 카메라 한 대와 파이 5 CPU만으로 9가지 판정을 ≈13 FPS로 실시간 처리했습니다.
- **사전학습 + 직접 학습의 분업:** 얼굴은 검증된 MediaPipe를 쓰고, 기성 모델에 없는 "핸들 위 손", 엄지 방향, 귀는 직접 학습했습니다.
- **학습 조건과 실행 조건 일치:** 좌우반전 + 가상 핸들을 학습 사진과 실행 화면에 똑같이 적용하는 것이 모델 선택보다 중요했습니다.
- **임계값 대신 "기준값 + 지속시간":** 개인 캘리브레이션, Timer, 히스테리시스, 다수결로 오탐을 억제했습니다.
- 한계
  - 실습실에서 팀원 일부만 촬영해 사람·옷·조명 변화에 취약할 수 있음
  - 야간, 적외선, 실제 차량 환경은 미검증
- 개선 계획
  - 여러 사람·옷·조명으로 데이터 추가
  - 시나리오 반복 측정으로 판정 정확도 정량화
  - 야간·적외선·실제 차량 환경 데이터 추가

## 빌드 및 실행

1. 라즈베리파이 5에 USB 웹캠을 연결하고 시스템 패키지를 설치합니다.
   ```bash
   sudo apt update
   sudo apt install -y python3-venv python3-tk fonts-nanum
   ```
2. 가상환경을 만들고 Python 패키지를 설치합니다.
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
3. 실행합니다.
   ```bash
   cd dms_raspberrypi5
   python view.py
   ```
4. 화면에 `CALIBRATING`이 뜨는 3초 동안 정면을 보고 눈을 뜬 채로 있습니다.
5. 터미널에 출력된 `http://<파이 IP>:5000`을 PC 브라우저로 열고 `소리 켜기`를 한 번 누릅니다.
6. 음악을 쓰려면 `music/` 폴더에 mp3를 넣고 실행 중 `R`을 누릅니다.
7. (선택) 모델 재학습: `capture_hand.py`로 촬영 → 8클래스 라벨링(Pascal VOC XML) → `train/hand_train.ipynb`를 Colab에서 실행 → 생성된 `hand_phone_yolo.onnx`를 `dms_raspberrypi5/`에 덮어쓰기

## 개발 환경

Raspberry Pi 5 · Python · MediaPipe · OpenCV DNN · ONNX · Ultralytics YOLOv8 · Google Colab (Tesla T4) · Flask
