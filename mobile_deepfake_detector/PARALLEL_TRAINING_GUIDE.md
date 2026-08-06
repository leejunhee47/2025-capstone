# 병렬 학습 가이드 🚀

**최적화된 GPU-CPU 파이프라인으로 학습 속도 극대화**

---

## 🎯 성능 향상

### 적용된 최적화 기술

| 최적화 기술 | 설명 | 성능 향상 |
|------------|------|----------|
| **Data Prefetching** | GPU 학습 중 CPU에서 다음 배치 미리 로드 | ~20-30% |
| **Pin Memory** | CPU→GPU 메모리 전송 속도 향상 | ~10-15% |
| **Persistent Workers** | 데이터 로딩 워커 재사용 | ~5-10% |
| **Multi-GPU (DDP)** | 여러 GPU에서 병렬 학습 | ~1.8x per GPU |
| **Mixed Precision** | FP16 연산으로 메모리 절약 & 속도 향상 | ~2-3x |
| **CUDA 최적화** | cudnn benchmark, TF32 활성화 | ~10-15% |

**전체 예상 속도 향상: 3-5배** (단일 GPU 기준)

---

## 🚀 사용 방법

### 1. 단일 GPU (기본)

```bash
# deepfake_fixed 환경 활성화
conda activate deepfake_fixed

# mobile_deepfake_detector 디렉토리로 이동
cd E:\capstone\mobile_deepfake_detector

# 학습 시작 (모든 최적화 자동 적용)
python scripts/train.py --config configs/train_teacher_korean.yaml
```

**자동 최적화:**
- ✓ 데이터 프리페칭 활성화
- ✓ Pin Memory 활성화
- ✓ Persistent Workers 활성화
- ✓ num_workers 자동 계산 (CPU 코어 수 기반)
- ✓ Mixed Precision (AMP) 활성화

---

### 2. 멀티 GPU (DistributedDataParallel)

```bash
# 사용 가능한 모든 GPU 사용
python scripts/train.py --config configs/train_teacher_korean.yaml

# GPU 개수 지정 (예: 2개 GPU 사용)
python scripts/train.py --config configs/train_teacher_korean.yaml --num_gpus 2
```

**멀티 GPU 시 자동 처리:**
- 각 GPU에서 독립적인 프로세스 실행
- 데이터셋 자동 분할 (DistributedSampler)
- Gradient 자동 동기화
- 체크포인트는 rank 0에서만 저장

---

### 3. 고급 옵션

```bash
# num_workers 수동 설정 (기본: 자동 계산)
python scripts/train.py --config configs/train_teacher_korean.yaml --num_workers 4

# 2개 GPU + 8개 워커
python scripts/train.py --config configs/train_teacher_korean.yaml --num_gpus 2 --num_workers 8

# 체크포인트에서 재개
python scripts/train.py --config configs/train_teacher_korean.yaml --resume models/checkpoints/korean/last.pth
```

---

## ⚙️ 최적화 설정

### num_workers 설정 가이드

| CPU 코어 수 | GPU 개수 | 권장 num_workers |
|------------|---------|------------------|
| 8코어 | 1 GPU | 4-6 |
| 16코어 | 1 GPU | 6-8 |
| 16코어 | 2 GPU | 3-4 (per GPU) |
| 32코어 | 4 GPU | 3-4 (per GPU) |

**자동 계산 공식:**
```python
num_workers = max(2, min(8, cpu_cores // num_gpus - 1))
```

**Windows 사용자:**
- num_workers가 너무 높으면 "DataLoader worker error" 발생 가능
- 오류 발생 시 `num_workers: 0`으로 설정하거나 2-4로 낮춤

---

### Batch Size 튜닝

| GPU VRAM | 권장 Batch Size | num_workers |
|----------|-----------------|-------------|
| 8GB | 8-12 | 2-4 |
| 10GB | 12-16 | 4-6 |
| 12GB | 16-24 | 4-6 |
| 24GB | 32-64 | 6-8 |

**멀티 GPU:**
- Total batch size = batch_size × num_gpus
- 예: batch_size=16, 2 GPUs → 실제 배치 크기 32

---

## 🔧 GPU-CPU 파이프라인 동작 원리

### 기존 방식 (느림)
```
[CPU: 데이터 로드] → [GPU 대기] → [GPU: 학습] → [GPU 대기] → [CPU: 데이터 로드] → ...
```

### 최적화된 방식 (빠름)
```
[CPU: 배치 1 로드] → [GPU: 배치 1 학습] 
                      ↓
                   [CPU: 배치 2 로드 (병렬)]
                      ↓
                   [GPU: 배치 2 학습]
                      ↓
                   [CPU: 배치 3 로드 (병렬)]
                      ...
```

**핵심 기술:**
1. **Pin Memory**: CPU 메모리를 고정하여 GPU로 빠른 전송
2. **Non-blocking Transfer**: 데이터 전송 중 다른 작업 가능
3. **CUDA Streams**: 병렬 데이터 전송 및 연산
4. **Prefetching**: 다음 배치를 미리 GPU로 전송
5. **Persistent Workers**: 워커 프로세스 재사용으로 오버헤드 감소

---

## 📊 성능 모니터링

### GPU 사용률 확인

**Windows PowerShell:**
```powershell
# 실시간 GPU 모니터링 (1초마다 업데이트)
while($true) { 
    nvidia-smi
    Start-Sleep -Seconds 1
    Clear-Host
}
```

**목표 GPU 사용률:**
- ✅ **90-100%**: 최적! GPU가 계속 바쁨
- ⚠️ **60-80%**: 데이터 로딩 병목 가능성 → num_workers 증가
- ❌ **30-50%**: CPU 병목 → num_workers 대폭 증가 필요

### TensorBoard

```bash
# 별도 터미널에서 실행
cd E:\capstone\mobile_deepfake_detector
tensorboard --logdir logs/korean/tensorboard --port 6006
```

**접속**: http://localhost:6006

---

## 🐛 문제 해결

### "CUDA out of memory"
```yaml
# configs/train_teacher_korean.yaml
training:
  batch_size: 8  # 16 → 8로 감소
```

### "DataLoader worker error" (Windows)
```yaml
# configs/train_teacher_korean.yaml
training:
  num_workers: 0  # 또는 2-4로 낮춤
```

또는 명령줄에서:
```bash
python scripts/train.py --config configs/train_teacher_korean.yaml --num_workers 0
```

### "NCCL error" (멀티 GPU)
```bash
# Windows에서 NCCL 지원 안 될 수 있음
# 단일 GPU로 학습하거나 DataParallel 사용
python scripts/train.py --config configs/train_teacher_korean.yaml --num_gpus 1
```

### 느린 학습 속도
1. **GPU 사용률 확인**: `nvidia-smi` 실행
2. **num_workers 증가**: `--num_workers 6` 또는 `8`
3. **Batch size 증가**: VRAM이 남으면 batch_size 증가
4. **Prefetching 확인**: config의 `use_prefetch: true` 확인

---

## 📈 예상 학습 시간

### 단일 GPU (RTX 3060 Ti, 8GB)

| 설정 | 1 Epoch | 10 Epochs |
|------|---------|-----------|
| **기본** (최적화 전) | ~35분 | ~6시간 |
| **최적화** (prefetch + workers) | ~20분 | ~3.5시간 |
| **Mixed Precision** | ~15분 | ~2.5시간 |

### 멀티 GPU (2x RTX 3060 Ti)

| 설정 | 1 Epoch | 10 Epochs |
|------|---------|-----------|
| **DataParallel** | ~12분 | ~2시간 |
| **DDP** (권장) | ~8분 | ~1.5시간 |

---

## 💡 성능 튜닝 체크리스트

학습 시작 전:
- [ ] CUDA 버전 확인 (`python -c "import torch; print(torch.cuda.is_available())"`)
- [ ] GPU 메모리 확인 (`nvidia-smi`)
- [ ] num_workers 설정 (0=자동, 또는 2-8)
- [ ] Mixed Precision 활성화 (`mixed_precision: true`)
- [ ] Data Prefetching 활성화 (`use_prefetch: true`)

학습 중:
- [ ] GPU 사용률 90%+ 유지
- [ ] GPU 메모리 80-90% 사용
- [ ] DataLoader 병목 없는지 확인
- [ ] Loss가 정상적으로 감소하는지 확인

---

## 📝 기술 세부사항

### DataPrefetcher 클래스

```python
# GPU가 현재 배치를 학습하는 동안
# CPU에서 다음 배치를 비동기로 GPU 메모리에 전송
class DataPrefetcher:
    def __init__(self, loader, device):
        self.stream = torch.cuda.Stream()  # 비동기 스트림
        self.preload()  # 첫 배치 미리 로드
    
    def __next__(self):
        # 현재 배치 반환하고 다음 배치 로드 시작
        torch.cuda.current_stream().wait_stream(self.stream)
        batch = self.next_batch
        self.preload()  # 다음 배치를 백그라운드에서 로드
        return batch
```

### DistributedDataParallel (DDP)

```python
# 각 GPU가 데이터의 subset을 처리
# Gradient를 자동으로 평균화하여 동기화
model = DDP(
    model,
    device_ids=[rank],
    find_unused_parameters=False  # 성능 최적화
)
```

### CUDA 최적화

```python
# 최적의 알고리즘 자동 선택
torch.backends.cudnn.benchmark = True

# Ampere GPU (RTX 30xx)에서 TF32 활성화
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
```

---

## 🎓 참고 문서

- PyTorch DDP: https://pytorch.org/docs/stable/distributed.html
- DataLoader 최적화: https://pytorch.org/docs/stable/data.html
- Mixed Precision: https://pytorch.org/docs/stable/amp.html
- CUDA 최적화: https://pytorch.org/docs/stable/notes/cuda.html

---

**수정 날짜**: 2025-10-13  
**버전**: 1.0 - 병렬 학습 최적화 완료




