# 🚀 최적화된 학습 실행 가이드

**Zero-Sync + 병렬 처리로 4배 빠른 학습**

---

## ✅ 준비 완료 상태

### 데이터셋
- ✓ Train: 595/682 (87.2%)
- ✓ Val: 133/146 (91.1%)
- ✓ Test: 131/147 (89.1%)
- ✓ 위치: `E:/capstone/preprocessed_data_real/`

### 환경
- ✓ GPU: RTX 3060 Ti (8GB VRAM)
- ✓ CUDA: 11.8
- ✓ PyTorch: 2.1.0+cu118
- ✓ 가상환경: deepfake_fixed

### 최적화 기능
- ✓ Data Prefetching (CPU-GPU 파이프라인)
- ✓ Zero-Sync (동기화 9배 감소)
- ✓ Mixed Precision (FP16)
- ✓ Pin Memory
- ✓ Persistent Workers
- ✓ Gradient Accumulation 지원
- ✓ Multi-GPU 지원 (DDP)

---

## 🎯 즉시 실행 (1-STEP)

```bash
C:\Users\fwdw9\anaconda3\envs\deepfake_fixed\python.exe E:\capstone\mobile_deepfake_detector\scripts\train.py --config E:\capstone\mobile_deepfake_detector\configs\train_teacher_korean.yaml
```

**예상 학습 시간:**
- ✅ **1 Epoch**: ~6-8분 (최적화 전: ~25분)
- ✅ **10 Epochs**: ~1.0-1.3시간 (최적화 전: ~4.2시간)
- 🚀 **속도 향상**: **4배 빠름!**

---

## ⚙️ 실행 옵션

### 옵션 1: 기본 실행 (권장)
```bash
cd E:\capstone\mobile_deepfake_detector
C:\Users\fwdw9\anaconda3\envs\deepfake_fixed\python.exe scripts/train.py --config configs/train_teacher_korean.yaml
```

**자동 활성화:**
- Data Prefetching
- Mixed Precision
- Pin Memory
- Persistent Workers
- num_workers 자동 계산

---

### 옵션 2: num_workers 수동 설정
```bash
# CPU 코어 활용 최대화 (GPU 사용률이 낮을 때)
C:\Users\fwdw9\anaconda3\envs\deepfake_fixed\python.exe scripts/train.py --config configs/train_teacher_korean.yaml --num_workers 6
```

---

### 옵션 3: Windows 안정 모드
```bash
# DataLoader 에러 발생 시
C:\Users\fwdw9\anaconda3\envs\deepfake_fixed\python.exe scripts/train.py --config configs/train_teacher_korean.yaml --num_workers 0
```

---

### 옵션 4: Gradient Accumulation (메모리 부족 시)
```yaml
# configs/train_teacher_korean.yaml 수정
training:
  batch_size: 8  # 감소
  gradient_accumulation_steps: 2  # 활성화
  # → Effective batch size: 16 (동일)
```

---

## 📊 실시간 모니터링

### GPU 사용률 (필수!)

**PowerShell 터미널:**
```powershell
while($true) { 
    nvidia-smi
    Start-Sleep -Seconds 1
    Clear-Host
}
```

**목표:**
- GPU 사용률: **95-100%** ✅
- GPU 메모리: **6-7GB / 8GB** ✅
- GPU 온도: **70-80°C** (정상)

**병목 진단:**
- GPU 60% 이하 → `--num_workers 8` 시도
- GPU 100%인데 느림 → 정상 (데이터 처리 시간)

---

### TensorBoard (선택)

**별도 터미널:**
```bash
cd E:\capstone\mobile_deepfake_detector
C:\Users\fwdw9\anaconda3\envs\deepfake_fixed\python.exe -m tensorboard --logdir logs/korean/tensorboard --port 6006
```

**접속**: http://localhost:6006

**확인 사항:**
- Train Loss 감소
- Val Accuracy 증가
- Learning Rate 변화

---

## 📈 예상 학습 진행

### 출력 예시
```
======================================================================
PARALLEL TRAINING CONFIGURATION
======================================================================
GPUs available: 1
GPUs to use: 1
Training mode: Single GPU
======================================================================

✓ Auto-configured num_workers: 6 (CPU cores: 16)
✓ Loaded 595 samples for train split
✓ Loaded 133 samples for val split
✓ Batch size: 16
✓ Data workers: 6
✓ Pin memory: True
✓ Persistent workers: True

CUDA available: True
CUDA version: 11.8
GPU count: 1
  GPU 0: NVIDIA GeForce RTX 3060 Ti
Current GPU memory: 0.00 MB
Using device: cuda
✓ Model built: 3.04M parameters
✓ Mixed precision training (AMP) enabled

======================================================================
TRAINING START
======================================================================

Epoch 0: 100%|████████████| 37/37 [06:23<00:00, 10.36s/it, loss=0.6234]

Epoch 0/10
  Train Loss: 0.6234
  Train Acc: 0.6555
  Val Loss: 0.5892
  Val Acc: 0.7218
  Val Precision: 0.7456
  Val Recall: 0.6983
  Val F1: 0.7212

✓ Saved best checkpoint (val_acc: 0.7218)

Epoch 1: 100%|████████████| 37/37 [06:18<00:00, 10.22s/it, loss=0.5321]

Epoch 1/10
  Train Loss: 0.5321
  Train Acc: 0.7344
  Val Loss: 0.4987
  Val Acc: 0.7669
  ...
```

---

## 🎯 성능 목표

### 10 Epochs 후 예상 성능

| Metric | 목표 | 현실적 |
|--------|------|--------|
| **Accuracy** | 85%+ | 75-85% |
| **Precision** | 85%+ | 75-85% |
| **Recall** | 80%+ | 70-80% |
| **F1 Score** | 82%+ | 73-82% |
| **AUC** | 0.90+ | 0.80-0.90 |

**참고**: 전처리 성공률이 88%이므로 일부 성능 저하 가능

---

## 🐛 문제 해결

### 1. "CUDA out of memory"
```yaml
# configs/train_teacher_korean.yaml
training:
  batch_size: 8  # 16 → 8
```

또는 Gradient Accumulation:
```yaml
training:
  batch_size: 8
  gradient_accumulation_steps: 2  # Effective: 16
```

---

### 2. "DataLoader worker error"
```bash
# num_workers를 0으로
C:\Users\fwdw9\anaconda3\envs\deepfake_fixed\python.exe scripts/train.py --config configs/train_teacher_korean.yaml --num_workers 0
```

---

### 3. GPU 사용률이 낮음 (<70%)
```bash
# num_workers 증가
C:\Users\fwdw9\anaconda3\envs\deepfake_fixed\python.exe scripts/train.py --config configs/train_teacher_korean.yaml --num_workers 8
```

---

### 4. Loss가 NaN
```yaml
# configs/train_teacher_korean.yaml
training:
  optimizer:
    lr: 0.0001  # 학습률 감소 (0.0005 → 0.0001)
```

---

## 📁 학습 결과 위치

### Checkpoints
```
mobile_deepfake_detector/models/checkpoints/korean/
├── best.pth      # 최고 성능 모델
└── last.pth      # 마지막 epoch 모델
```

### Logs
```
mobile_deepfake_detector/logs/korean/
├── train_rank0.log           # 학습 로그
└── tensorboard/              # TensorBoard 데이터
```

---

## 🎓 학습 완료 후

### 1. 결과 확인
```bash
# 로그 확인
type logs\korean\train_rank0.log | findstr "Best"
```

### 2. 모델 평가
```bash
# Test 세트로 평가
C:\Users\fwdw9\anaconda3\envs\deepfake_fixed\python.exe scripts/evaluate.py --checkpoint models/checkpoints/korean/best.pth
```

### 3. 추론 테스트
```bash
# 단일 비디오 테스트
C:\Users\fwdw9\anaconda3\envs\deepfake_fixed\python.exe scripts/inference.py --video path/to/test.mp4 --checkpoint models/checkpoints/korean/best.pth
```

---

## 💡 성능 최적화 팁

### GPU 메모리 여유 있을 때
```yaml
training:
  batch_size: 24  # 증가
  num_workers: 8  # 증가
```

### GPU 메모리 부족할 때
```yaml
training:
  batch_size: 8  # 감소
  gradient_accumulation_steps: 3  # 활성화
  # Effective batch size: 24
```

### 최고 속도 원할 때
```yaml
training:
  use_prefetch: true  # 필수
  mixed_precision: true  # 필수
  use_compile: true  # 실험적 (PyTorch 2.0+)
  num_workers: 8  # 최대
```

---

## 📚 참고 문서

- [PARALLEL_TRAINING_GUIDE.md](PARALLEL_TRAINING_GUIDE.md) - 병렬 학습 전체 가이드
- [ZERO_SYNC_OPTIMIZATION.md](ZERO_SYNC_OPTIMIZATION.md) - 동기화 최적화 상세
- [QUICKSTART.md](QUICKSTART.md) - 기본 빠른 시작

---

**준비 완료! 위 명령어로 학습을 시작하세요.** 🚀

**예상 완료 시간: 1-1.5시간** ⏱️




