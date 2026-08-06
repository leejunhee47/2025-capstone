# 학습 진행 상황

**날짜**: 2025-10-13
**프로젝트**: Mobile Deepfake Detection - Teacher Model Training
**기반**: MMMS-BA (Multi-Modal Multi-Sequence Bi-Modal Attention)

---

## ✅ Week 1 진행 상황

### Day 1-4: 완료 ✓

#### 1. 모델 아키텍처
- [x] Teacher 모델 (MMMS-BA) 구현 완료
  - Bi-GRU encoders (Audio, Visual, Lip)
  - Bi-modal Attention 메커니즘
  - Dense layers + Classification head
- [x] 모델 파라미터: 3.04M
- [x] 모델 테스트 성공 (GPU 메모리: 1.1GB)

#### 2. 데이터 전처리 파이프라인
- [x] 비디오 프레임 추출 (uniform sampling, 50 frames)
- [x] 오디오 MFCC 추출 (40 dims, 16kHz)
- [x] 입술 영역 검출 (Haar Cascade, 96x96)
- [x] 한국어 데이터셋 준비 (70 샘플)

#### 3. 학습 인프라
- [x] 데이터셋 로더 구현
- [x] Custom collate function (variable-length 처리)
- [x] 학습 스크립트 완성 (`train.py`)
  - Mixed Precision Training (AMP)
  - Gradient Clipping
  - Early Stopping
  - TensorBoard 로깅
- [x] 설정 파일 (`train_teacher_korean.yaml`)

### Day 5-7: 진행 예정 ⏭️

#### 1. 베이스라인 학습 (한국어 데이터셋)
- [ ] 초기 학습 (30 epochs)
  - Batch size: 8
  - Learning rate: 0.0005
  - Optimizer: Adam
  - Scheduler: Cosine Annealing
- [ ] 학습 곡선 모니터링
- [ ] 베이스라인 성능 측정
  - Target: 70%+ accuracy (작은 데이터셋)

---

## 📊 현재 데이터셋

### 한국어 딥페이크 데이터셋
- **Train**: 70 샘플
- **Test**: 20 샘플 (예상)
- **Label**: Real (0), Fake (1)
- **비디오 길이**: 10-90초 (평균 ~40초)
- **FPS**: 30
- **프레임 샘플**: 50개

### 데이터 분포
```
Real: ~35 샘플
Fake: ~35 샘플
(균형 잡힌 데이터셋)
```

---

## 🔧 현재 설정

### 모델 구조
```yaml
GRU:
  - Hidden: 300 (bidirectional: 600)
  - Layers: 1
  - Dropout: 0.5

Dense:
  - Hidden: 100
  - Dropout: 0.7

Attention:
  - Type: bi_modal
  - Heads: 12
```

### 학습 설정
```yaml
Epochs: 30
Batch Size: 8
Learning Rate: 0.0005
Optimizer: Adam
Scheduler: Cosine Annealing
Mixed Precision: True
```

---

## 🎯 다음 단계

### 즉시 실행 가능

```bash
# 1. 학습 시작
cd mobile_deepfake_detector
python scripts/train.py --config configs/train_teacher_korean.yaml

# 2. TensorBoard 모니터링 (별도 터미널)
tensorboard --logdir=logs/korean/tensorboard

# 3. 학습 로그 확인
tail -f logs/korean/train.log
```

### 예상 학습 시간
- **1 epoch**: ~10-15분 (70 샘플, batch_size=8)
- **30 epochs**: ~5-7시간
- **GPU**: RTX 3090 (또는 유사)

### 성능 목표
- **Lab 환경 (한국어 데이터셋)**:
  - Accuracy: 70-80%
  - F1 Score: 0.70+
  
- **이후 대규모 데이터셋 (AV-Deepfake1M)**:
  - Accuracy: 85-90%
  - AUC: 0.90+

---

## 📝 참고 사항

### 주의사항
1. **작은 데이터셋**: 70개 샘플로는 과적합 가능성 높음
   - Early stopping patience=5로 설정
   - Dropout 비율 높게 유지 (0.5, 0.7)
   
2. **데이터 처리 시간**: 각 비디오 처리에 ~13-15초 소요
   - Epoch당 약 15분 예상
   - num_workers=2로 설정 (Windows 안정성)

3. **메모리 사용**: 
   - 모델: ~1.1GB
   - 배치: ~0.5GB (batch_size=8)
   - 여유: ~1.5GB 필요

### 최적화 계획
1. **Week 2**: Teacher 모델 최적화
   - Hyperparameter tuning
   - Data augmentation 강화
   - 대규모 데이터셋 학습 (AV-Deepfake1M)
   
2. **Week 3-4**: 경량화
   - Pruning (57% sparsity)
   - Knowledge Distillation
   - Quantization (INT8)
   - Target: 45MB → 3MB

---

**상태**: ✅ 학습 준비 완료
**다음 액션**: 학습 시작



