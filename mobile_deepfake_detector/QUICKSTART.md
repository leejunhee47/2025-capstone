# 빠른 시작 가이드

**5분 안에 학습 시작하기** ⚡

---

## 🚀 즉시 실행

### 1단계: 환경 설정 (2분)

```bash
# Conda 환경 활성화
conda activate deepfake_fixed

# 프로젝트 디렉토리 이동
cd E:\capstone\mobile_deepfake_detector

# PyTorch with CUDA 설치 (CUDA 11.8)
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118

# 필수 패키지 설치
pip install opencv-python librosa soundfile scikit-learn tqdm PyYAML tensorboard
```

### 2단계: CUDA 확인 (30초)

```bash
python scripts/check_cuda.py
```

**예상 출력**:
```
✅ CUDA ENVIRONMENT CHECK PASSED
GPU 0: NVIDIA GeForce RTX 3090 (24.00 GB)
```

### 3단계: 데이터 준비 (1분)

```bash
# 한국어 데이터셋 연결
python scripts/download_datasets.py --dataset korean
```

### 4단계: 학습 시작! (즉시)

```bash
# 학습 실행
python scripts/train.py --config configs/train_teacher.yaml
```

---

## 📊 학습 모니터링

### 터미널 1: 학습
```bash
python scripts/train.py --config configs/train_teacher.yaml
```

### 터미널 2: GPU 모니터링
```bash
# Linux/WSL
watch -n 1 nvidia-smi

# Windows PowerShell
while($true) { nvidia-smi; sleep 1; cls }
```

### 브라우저: TensorBoard
```bash
# 터미널 3
tensorboard --logdir logs/tensorboard --port 6006
```

**접속**: http://localhost:6006

---

## ⚙️ 설정 조정

### GPU 메모리에 맞게 Batch Size 조정

**`configs/train_teacher.yaml` 파일 수정**:

```yaml
training:
  batch_size: 32  # 메모리 부족 시 16 또는 8로 변경
  mixed_precision: true  # 메모리 절약
```

| GPU | VRAM | 권장 Batch Size |
|-----|------|-----------------|
| RTX 3090/4090 | 24GB | 32-64 |
| RTX 3080 | 10GB | 24-32 |
| RTX 3070 | 8GB | 16-24 |
| RTX 3060 | 12GB | 16-24 |

---

## 🐛 문제 해결

### "CUDA out of memory"
```yaml
# configs/train_teacher.yaml
training:
  batch_size: 8  # 더 작게
```

### "DataLoader worker error" (Windows)
```yaml
# configs/train_teacher.yaml
training:
  num_workers: 0  # Windows는 0
```

### "No module named 'torch'"
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

---

## 📝 예상 출력

```
======================================================================
TRAINING START
======================================================================

[2025-10-12 15:30:00] Using device: cuda
[2025-10-12 15:30:00] GPU device: NVIDIA GeForce RTX 3090
[2025-10-12 15:30:00] ✓ Mixed precision training (AMP) enabled
[2025-10-12 15:30:01] Model built: 5.2M parameters
[2025-10-12 15:30:01] Loaded 800 samples for train split
[2025-10-12 15:30:01] Loaded 200 samples for val split

Epoch 0/50: 100%|████████| 25/25 [00:45<00:00, 1.82s/it, loss=0.6543]

Epoch 0/50
  Train Loss: 0.6543
  Train Acc: 0.6250
  Val Loss: 0.5892
  Val Acc: 0.6850
  Val Precision: 0.7120
  Val Recall: 0.6450
  Val F1: 0.6770

✓ Saved best checkpoint (val_acc: 0.6850)
```

---

## 🎯 다음 단계

학습이 시작되면:

1. **로그 확인**: `tail -f logs/train.log`
2. **TensorBoard 확인**: http://localhost:6006
3. **GPU 모니터링**: `watch -n 1 nvidia-smi`

학습 완료 후:

1. **Best 모델 확인**: `models/checkpoints/best.pth`
2. **평가 실행**: `python scripts/evaluate.py`
3. **추론 테스트**: `python scripts/inference.py --video test.mp4`

---

## 💡 팁

- **Mixed Precision ON**: 2-3배 빠름, 메모리 30% 절약
- **Batch Size 크게**: GPU 활용률 극대화
- **num_workers 조정**: CPU 코어 수에 맞게 (Windows는 0)
- **Early Stopping ON**: 과적합 방지

---

**전체 문서**: `CUDA_SETUP.md`, `IMPLEMENTATION_STATUS.md`
**문제 발생**: `scripts/check_cuda.py` 실행 → 로그 확인
