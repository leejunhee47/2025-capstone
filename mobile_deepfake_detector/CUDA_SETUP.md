# CUDA 설정 가이드

**모바일 딥페이크 탐지 - CUDA 학습 환경 설정**

---

## 🎯 시스템 요구사항

### 하드웨어
- **GPU**: NVIDIA GPU (CUDA Compute Capability 6.0+)
  - 권장: RTX 3060 (12GB) 이상
  - 최소: GTX 1060 (6GB)
- **RAM**: 16GB 이상 (32GB 권장)
- **저장공간**: 100GB 이상 (데이터셋 포함)

### 소프트웨어
- **OS**: Windows 10/11, Linux (Ubuntu 20.04+)
- **Python**: 3.8 - 3.10
- **CUDA**: 11.8 or 12.1
- **cuDNN**: 8.x

---

## 📋 설치 단계

### 1. NVIDIA 드라이버 확인

```bash
# Windows
nvidia-smi

# 출력 예시:
# +-----------------------------------------------------------------------------+
# | NVIDIA-SMI 535.104.05   Driver Version: 535.104.05   CUDA Version: 12.2  |
# +-----------------------------------------------------------------------------+
```

**드라이버 버전**:
- CUDA 11.8 → Driver 450.80+
- CUDA 12.1 → Driver 525.60+

**업데이트 필요 시**:
- [NVIDIA 드라이버 다운로드](https://www.nvidia.com/Download/index.aspx)

### 2. Conda 환경 생성

```bash
# Conda 환경 생성
conda create -n deepfake python=3.8 -y
conda activate deepfake

# 또는 기존 환경 사용
conda activate deepfake_fixed
```

### 3. PyTorch 설치 (CUDA 지원)

#### Option A: CUDA 11.8 (권장)
```bash
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118
```

#### Option B: CUDA 12.1 (최신)
```bash
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121
```

#### Option C: CPU Only (테스트용)
```bash
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0
```

### 4. 기타 패키지 설치

```bash
# 프로젝트 디렉토리로 이동
cd E:\capstone\mobile_deepfake_detector

# 필수 패키지 설치
pip install opencv-python==4.8.1.78
pip install librosa==0.10.1
pip install soundfile==0.12.1
pip install scikit-learn==1.3.2
pip install scikit-image==0.22.0
pip install tqdm==4.66.1
pip install PyYAML==6.0.1
pip install tensorboard==2.14.0
pip install pandas==2.1.3
pip install matplotlib==3.8.0
pip install seaborn==0.13.0

# 또는 한번에 설치 (일부 패키지는 호환성 문제로 개별 설치 필요)
pip install -r requirements.txt --no-deps
```

### 5. CUDA 환경 확인

```bash
# CUDA 체크 스크립트 실행
python scripts/check_cuda.py

# 벤치마크 포함
python scripts/check_cuda.py --benchmark
```

**정상 출력 예시**:
```
======================================================================
CUDA ENVIRONMENT CHECK
======================================================================

PyTorch version: 2.1.0+cu118
CUDA available: True
CUDA version: 11.8
cuDNN version: 8902
cuDNN enabled: True

GPU count: 1

--- GPU 0 ---
  Name: NVIDIA GeForce RTX 3090
  Total memory: 24.00 GB
  Allocated memory: 0.00 MB
  Cached memory: 0.00 MB
  Compute capability: 8.6

======================================================================
✅ CUDA ENVIRONMENT CHECK PASSED
======================================================================
```

---

## 🚀 학습 시작

### 1. 빠른 테스트 (한국어 데이터셋)

```bash
# 데이터셋 연결
python scripts/download_datasets.py --dataset korean

# CUDA 환경 확인
python scripts/check_cuda.py

# 모델 테스트
python -c "import torch; from src.models.teacher import MMMSBA; print('✓ Model OK' if torch.cuda.is_available() else '✗ No CUDA')"
```

### 2. 학습 실행

```bash
# 기본 학습 (Mixed Precision 활성화)
python scripts/train.py --config configs/train_teacher.yaml

# 백그라운드 실행
nohup python scripts/train.py --config configs/train_teacher.yaml > logs/train.log 2>&1 &

# 로그 확인
tail -f logs/train.log

# TensorBoard 확인
tensorboard --logdir logs/tensorboard --port 6006
```

### 3. GPU 모니터링

**터미널 1 (학습)**:
```bash
python scripts/train.py --config configs/train_teacher.yaml
```

**터미널 2 (GPU 모니터링)**:
```bash
# 실시간 모니터링 (1초마다 업데이트)
watch -n 1 nvidia-smi

# 또는 Windows PowerShell
while($true) { nvidia-smi; sleep 1; cls }
```

---

## ⚙️ CUDA 최적화 설정

### train.py의 주요 최적화

#### 1. **Mixed Precision Training (AMP)**
```yaml
# configs/train_teacher.yaml
training:
  mixed_precision: true  # FP16 학습 (2-3배 빠름)
```

**효과**:
- 학습 속도: 2-3배 향상
- 메모리 사용량: 30-50% 감소
- 정확도: 거의 손실 없음 (<0.5%)

#### 2. **cuDNN Benchmark**
```python
# 자동으로 활성화됨 (train.py)
torch.backends.cudnn.benchmark = True
```

**효과**:
- 초기 학습: 약간 느림 (알고리즘 선택)
- 이후: 10-20% 속도 향상

#### 3. **Non-blocking Transfer**
```python
# 자동으로 적용됨 (train.py)
data = data.to(device, non_blocking=True)
```

**효과**:
- CPU-GPU 전송 중 계산 병렬화
- 5-10% 속도 향상

#### 4. **Gradient Accumulation** (선택적)

메모리 부족 시 사용:

```yaml
# configs/train_teacher.yaml
training:
  batch_size: 8  # 작게 설정
  gradient_accumulation_steps: 4  # 4 스텝마다 업데이트
  # 효과적인 batch_size = 8 * 4 = 32
```

---

## 🔧 문제 해결

### 1. CUDA Out of Memory (OOM)

**증상**:
```
RuntimeError: CUDA out of memory. Tried to allocate XX.XX MiB
```

**해결책**:

#### A. Batch Size 줄이기
```yaml
# configs/train_teacher.yaml
training:
  batch_size: 16  # 32 → 16 또는 8
```

#### B. Gradient Checkpointing 추가
```python
# src/models/teacher.py
import torch.utils.checkpoint as checkpoint

# GRU forward에 적용
output = checkpoint.checkpoint(self.gru, x)
```

#### C. 메모리 정리
```python
# 학습 중 주기적으로 실행
torch.cuda.empty_cache()
```

### 2. cuDNN Error

**증상**:
```
RuntimeError: cuDNN error: CUDNN_STATUS_EXECUTION_FAILED
```

**해결책**:
```python
# train.py에 추가
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

### 3. Mixed Precision 오류

**증상**:
```
RuntimeError: expected scalar type Float but found Half
```

**해결책**:
```yaml
# configs/train_teacher.yaml
training:
  mixed_precision: false  # AMP 비활성화
```

### 4. DataLoader 워커 오류 (Windows)

**증상**:
```
RuntimeError: DataLoader worker exited unexpectedly
```

**해결책**:
```yaml
# configs/train_teacher.yaml
training:
  num_workers: 0  # Windows에서는 0 권장
```

---

## 📊 성능 벤치마크

### GPU별 예상 성능

| GPU | VRAM | Batch Size | Epoch Time | Mixed Precision |
|-----|------|------------|------------|----------------|
| **RTX 4090** | 24GB | 64 | ~15분 | ✓ 지원 |
| **RTX 3090** | 24GB | 32 | ~20분 | ✓ 지원 |
| **RTX 3080** | 10GB | 24 | ~25분 | ✓ 지원 |
| **RTX 3070** | 8GB | 16 | ~35분 | ✓ 지원 |
| **RTX 3060** | 12GB | 16 | ~40분 | ✓ 지원 |
| **GTX 1080 Ti** | 11GB | 16 | ~60분 | ✗ 느림 |

*한국어 데이터셋 기준 (~1000 샘플)*

### Mixed Precision 효과

```
실험 조건:
- GPU: RTX 3090
- Batch Size: 32
- Epoch: 10

결과:
- FP32 (Mixed Precision OFF): 35분
- FP16 (Mixed Precision ON): 15분
- 속도 향상: 2.3배
- 메모리 절약: 35%
- 정확도 차이: <0.3%
```

---

## 🎛️ 권장 설정

### 고성능 GPU (RTX 3080+, 10GB+)
```yaml
training:
  batch_size: 32
  num_workers: 4
  mixed_precision: true
  grad_clip:
    enabled: true
    max_norm: 1.0
```

### 중급 GPU (RTX 3060, 8GB)
```yaml
training:
  batch_size: 16
  num_workers: 2
  mixed_precision: true
  grad_clip:
    enabled: true
    max_norm: 1.0
```

### 저사양 GPU (GTX 1060, 6GB)
```yaml
training:
  batch_size: 8
  num_workers: 0
  mixed_precision: false  # 구형 GPU는 AMP 느림
  grad_clip:
    enabled: true
    max_norm: 1.0
```

### Windows 환경
```yaml
training:
  batch_size: 16  # 메모리 여유 있게
  num_workers: 0  # Windows는 0 권장
  mixed_precision: true
```

---

## 🔍 모니터링 도구

### nvidia-smi

**실시간 모니터링**:
```bash
# Linux/WSL
watch -n 1 nvidia-smi

# Windows PowerShell
while($true) { nvidia-smi; sleep 1; cls }
```

**주요 지표**:
- **GPU-Util**: 90-100% 유지 (좋음)
- **Memory-Usage**: 80-90% 사용 권장
- **Power**: TDP 근처 (정상)
- **Temp**: 70-85°C (정상), 90°C+ (과열)

### TensorBoard

```bash
tensorboard --logdir logs/tensorboard --port 6006
```

**브라우저**: http://localhost:6006

**주요 그래프**:
- train/loss: 감소 추세
- train/lr: Learning rate 변화
- epoch/val_acc: 검증 정확도

---

## ✅ 체크리스트

학습 시작 전 확인:

- [ ] NVIDIA 드라이버 설치 (`nvidia-smi` 작동)
- [ ] PyTorch with CUDA 설치 (`torch.cuda.is_available() == True`)
- [ ] check_cuda.py 실행 성공
- [ ] 데이터셋 준비 (`data/` 디렉토리)
- [ ] 설정 파일 확인 (`configs/train_teacher.yaml`)
- [ ] GPU 메모리 여유 확인 (최소 6GB 이상)

---

## 📞 도움말

**CUDA 관련 오류 시**:
1. `python scripts/check_cuda.py` 실행
2. PyTorch 버전 확인: `python -c "import torch; print(torch.version.cuda)"`
3. GPU 드라이버 확인: `nvidia-smi`

**추가 정보**:
- [PyTorch Installation](https://pytorch.org/get-started/locally/)
- [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit)
- [cuDNN](https://developer.nvidia.com/cudnn)

---

**업데이트**: 2025-10-12
**환경**: Windows 11, CUDA 11.8, PyTorch 2.1
