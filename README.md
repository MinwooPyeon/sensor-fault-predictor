# Sensor Fault Predictor

NASA CMAPSS 제트 엔진 데이터셋을 활용한 **잔여 수명(RUL) 예측** 시스템.  
LSTM 기반 딥러닝 모델로 센서 시계열 데이터에서 엔진 고장 시점을 예측합니다.

---

## 아키텍처

```
[원시 센서 데이터] → [슬라이딩 윈도우 전처리] → [LSTM] → [RUL 예측값]
                                                      ↓
                                              [RMSE / NASA Score 평가]
```

| 모듈 | 역할 |
|------|------|
| `src/data_loader.py` | 데이터 로드 및 RUL 레이블 생성 |
| `src/preprocessor.py` | MinMaxScaler 정규화 + 슬라이딩 윈도우 |
| `src/model.py` | LSTM + FC 예측 모델 |
| `src/trainer.py` | 학습 루프, Early Stopping |
| `src/evaluator.py` | RMSE, NASA Score, 시각화 |
| `scripts/train.py` | 학습 실행 엔트리포인트 |

---

## 데이터셋

[NASA CMAPSS](https://data.nasa.gov/dataset/CMAPSS-Jet-Engine-Simulated-Data/ffht-j43i) — 제트 엔진 시뮬레이션 데이터

- 21개 센서 + 3개 운전 조건 → 분산이 0인 센서 6개 제거 후 사용
- FD001~FD004 총 4가지 운전 조건 시나리오
- RUL 최대값 125 클리핑 (Piece-wise linear RUL)

---

## 설치 및 실행

```bash
git clone https://github.com/MinwooPyeon/sensor-fault-predictor.git
cd sensor-fault-predictor

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 데이터 파일을 data/ 폴더에 배치
# train_FD001.txt ~ train_FD004.txt

python scripts/train.py --dataset FD001 --epochs 50 --window 30
```

---

## 주요 옵션

| 옵션 | 기본값 | 설명 |
|------|--------|------|
| `--dataset` | FD001 | 사용할 데이터셋 (FD001~FD004) |
| `--window` | 30 | 슬라이딩 윈도우 크기 (사이클 수) |
| `--max_rul` | 125 | RUL 최대 클리핑 값 |
| `--hidden` | 64 | LSTM 히든 유닛 수 |
| `--epochs` | 50 | 최대 학습 에포크 |
| `--patience` | 10 | Early Stopping 인내 에포크 |

---

## 평가 지표

- **RMSE**: 예측 오차의 제곱평균제곱근
- **NASA Score**: 늦은 예측(고장 후)에 더 큰 패널티를 부여하는 공식 평가 지표

```
S = Σ (e^(d/13) - 1)  if d < 0   (이른 예측)
    Σ (e^(d/10) - 1)  if d ≥ 0   (늦은 예측, 더 큰 패널티)
```

---

## 결과물

학습 완료 후 `results/` 폴더에 저장:
- `model_FD001.pt` — 학습된 모델 가중치
- `loss_FD001.png` — Train/Val Loss 곡선
- `pred_FD001.png` — 실제 vs 예측 RUL 비교 그래프
