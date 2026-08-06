# Teacher Model 학습 요약

**시작 시간**: 2025-10-13 02:11:19
**현재 상태**: 데이터 로딩 중 (682개 비디오 처리)

---

## ✅ 최종 설정

### 데이터셋
```
출처: real_deepfake_dataset/003.딥페이크/
위치: E:/capstone/preprocessed_data_real/

Train: 682 샘플 (70%)
  ├─ Fake: ~574 (84%)
  └─ Real: ~108 (16%)

Val: 146 샘플 (15%)
Test: 147 샘플 (15%)

Total: 975 비디오
```

### 학습 파라미터
```yaml
모델: MMMS-BA
파라미터: 3.04M

Epochs: 10 (30→10 축소)
Batch Size: 16
Learning Rate: 0.0005
Optimizer: Adam
Scheduler: Cosine (T_max=10)

Mixed Precision: True (FP16)
Gradient Clipping: 1.0
Early Stopping: patience=3
```

### 하드웨어
```
GPU: NVIDIA GeForce RTX 3060 Ti
CUDA: 11.8
Memory: ~1.1GB 사용 중
```

---

## ⏱️ 예상 타임라인

```
1. 데이터 로딩 (처음만): 10-15분
   └─ 682개 비디오 × ~1초/개

2. Epoch 1: 20-25분
   └─ 43 batches × ~30초/batch

3. Epoch 2-10: 각 20-25분
   └─ 캐싱으로 조금 더 빠를 수 있음

Total: 약 4시간
```

---

## 🎯 예상 성능

### 10 Epochs 목표
```
Accuracy: 75-80%
Precision: 75-82%
Recall: 70-75%
F1 Score: 72-78%
```

### 데이터 불균형 고려
```
⚠️ Fake:Real = 84:16 (불균형)

개선 방안:
1. Class weights 적용
2. Focal Loss 사용
3. Oversampling (Real 증강)
```

---

## 📈 다음 단계

학습 완료 후:
1. Best model 체크포인트 저장
2. Test set 평가
3. 혼동 행렬 (Confusion Matrix) 생성
4. 성능 분석 및 개선점 도출

---

**현재**: 데이터 로딩 중... (약 15분 소요 예상)
**다음**: Epoch 0 학습 시작







