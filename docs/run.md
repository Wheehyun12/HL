# 인지 코드 실행 방법

Python 3.11 이상에서 저장소 루트를 기준으로 실행합니다. 기본 테스트는 임시 폴더에 합성 이미지와 라벨을 만들고, 5개 ZIP을 하나의 데이터셋으로 통합한 뒤 분할 결과와 출력 파일을 검사합니다. 모델과 차량 연결은 필요 없습니다.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
```

## 데이터 준비

[통합 데이터 준비 코드](../perception/prepare_integrated_yolo_dataset.py)는 원본 ZIP을 직접 읽고 클래스 이름과 상자 좌표를 검증합니다. 같은 프레임의 변형본은 한 분할에 배치하고 경계에 인접한 장면은 제외합니다. 출력 폴더가 이미 있으면 중단합니다.

```bash
python -m perception.prepare_integrated_yolo_dataset --traffic-zip traffic.zip --green-zip green.zip --s-obstacle-zip obstacle.zip --pedestrian-zip pedestrian.zip --end-point-zip endpoint.zip --output datasets/integrated
```

원본 형식은 루트의 data.yaml과 각 분할의 images, labels 폴더입니다. 다섯 입력별 클래스 이름은 default_specs, 촬영 순서와 원본 프레임 식별 규칙은 _source_metadata에서 확인할 수 있습니다. 데이터셋마다 클래스 이름과 파일 이름 규칙을 확인해야 합니다.

[종료지점 선별 코드](../perception/curate_endpoint.py)는 구조물 전체를 검출하는 통합 모델과 별도로 사용합니다. 초록 화살표는 0, 빨간 신호는 1입니다. train, valid, test 폴더별 images와 labels가 필요합니다.

```bash
python -m perception.curate_endpoint --source raw --prior-manifest prior.csv --review review.json --output datasets/signals
```

prior.csv는 source_family,split 두 열로 구성합니다. 예를 들어 frame1.rf.abc.jpg는 frame1을 원본 식별자로 사용합니다. split에는 train, valid, test 중 하나를 적습니다. endpoint_로 시작하는 추가 주행 이미지는 학습에만 사용합니다. review.json은 수동 검수에서 확인한 항목을 아래와 같이 지정합니다. 아래 이름은 형식 예시입니다.

```json
{
  "unreadable_arrow_families": ["frame1"],
  "unreadable_arrow_positive_families": ["frame2"],
  "wrong_color_label_images": ["frame3.rf.abc"]
}
```

## 통합 모델 보충학습과 평가

[학습 실행기](../perception/train.py)는 당시 YOLO CLI 명령의 설정을 Python으로 옮긴 파일입니다. --dry-run으로 가중치를 읽거나 훈련하지 않고 설정만 확인할 수 있습니다.

```bash
python -m perception.train --weights weights/base.pt --data datasets/integrated/data.yaml --dry-run
```

실제 학습과 평가는 직접 준비한 신뢰할 수 있는 가중치와 데이터가 필요합니다. 학습 예시의 입력은 통합 데이터 형식을 사용하며, 당시 보충학습 데이터 자체는 제공하지 않습니다. 평가 코드는 CUDA 0번 장치와 CPU를 사용합니다. --dataset은 --data가 가리키는 시험 이미지의 루트와 일치해야 합니다.

```bash
python -m pip install -r requirements-model.txt
python -m perception.train --weights weights/base.pt --data datasets/integrated/data.yaml --device 0
python -m perception.evaluate_integrated_yolo --weights runs/integrated_perception_v1_finetune/weights/best.pt --data datasets/integrated/data.yaml --dataset datasets/integrated --project runs --report runs/test.json
```

두 클래스 전용 데이터에는 이 7클래스 평가기를 사용하지 않습니다. 촬영 회차가 겹치는 데이터로 얻은 수치를 새 주행 환경에 그대로 적용하기 어렵습니다.
