# Teacher Model Training - Real Dataset

**시작 시간**: 2025-10-13
**데이터셋**: real_deepfake_dataset (975개 비디오)

## 데이터셋 상세

```
경로: E:/capstone/preprocessed_data_real/

분할:
├─ Train: 682 샘플 (70%)
│  ├─ Fake: ~477 샘플 (822*0.7)
│  └─ Real: ~107 샘플 (153*0.7)
│
├─ Val: 146 샘플 (15%)
└─ Test: 147 샘플 (15%)

Total: 975 샘플
```

## 학습 설정

```yaml
모델: MMMS-BA (3.04M parameters)
Epochs: 30
Batch Size: 16
Learning Rate: 0.0005
Optimizer: Adam
Scheduler: Cosine Annealing
Mixed Precision: True (FP16)
```

## 예상 학습 시간

```
1 배치 처리 시간: ~30-40초 (비디오 전처리 포함)
1 epoch: 
  - Batches: 682/16 ≈ 43 batches
  - 시간: 43 * 35초 ≈ 25분

30 epochs: 25분 * 30 = 12.5시간
```

## 명령어

```bash
cd mobile_deepfake_detector
python scripts/train.py --config configs/train_teacher_korean.yaml
```

## 모니터링

```bash
# TensorBoard
cd mobile_deepfake_detector
tensorboard --logdir=logs/korean/tensorboard --port=6006

# 로그 확인
tail -f logs/korean/train.log
```

---

**Status**: Ready to start







