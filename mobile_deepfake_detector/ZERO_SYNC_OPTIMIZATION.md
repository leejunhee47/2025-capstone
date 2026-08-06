# Zero-Sync 최적화 가이드 ⚡

**CPU-GPU 동기화를 최소화하여 학습 속도 극대화**

---

## 🎯 최적화 목표

### 문제점
기존 학습 코드의 동기화 포인트:
```python
# ❌ 매 배치마다 동기화 발생 (느림)
for batch in dataloader:
    loss = model(batch)
    loss.backward()
    
    total_loss += loss.item()  # 🔴 동기화 1
    preds = model_output.cpu()  # 🔴 동기화 2
    all_preds.extend(preds.numpy())  # 🔴 동기화 3
    
    pbar.set_postfix({'loss': loss.item()})  # 🔴 동기화 4
```

**문제**: 매 배치마다 4번씩 CPU-GPU 동기화 발생!
- 동기화마다 GPU가 대기 → 성능 손실
- 37 배치 × 4 동기화 = **148번 동기화/epoch**

### 해결책
```python
# ✅ Epoch 끝에 1번만 동기화 (빠름)
running_loss = torch.tensor(0.0, device='cuda')  # GPU 텐서
all_preds_gpu = []

for batch in dataloader:
    loss = model(batch)
    loss.backward()
    
    running_loss += loss.detach()  # ✓ GPU에서 누적
    preds = torch.argmax(logits, dim=1)  # ✓ GPU에서 유지
    all_preds_gpu.append(preds)  # ✓ GPU 리스트

# Epoch 끝에 한 번만 동기화
final_loss = running_loss.item()  # 🟢 동기화 1회
all_preds = torch.cat(all_preds_gpu).cpu().numpy()  # 🟢 동기화 1회
```

**개선**: **148번 → 2번** 동기화 (**74배 감소**)

---

## 🚀 적용된 최적화 기법

### 1. 텐서 누적 (GPU에서)
```python
# Before
total_loss = 0.0  # Python float (CPU)
for batch in loader:
    loss = criterion(output, target)
    total_loss += loss.item()  # 매번 동기화!

# After
running_loss = torch.tensor(0.0, device='cuda')  # GPU 텐서
for batch in loader:
    loss = criterion(output, target)
    running_loss += loss.detach()  # GPU에서만 연산, 동기화 없음

# Epoch 끝에 한 번만
final_loss = running_loss.item()  # 동기화 1회만
```

### 2. 예측 값 GPU 보관
```python
# Before
all_preds = []  # CPU 리스트
for batch in loader:
    preds = torch.argmax(output, dim=1)
    all_preds.extend(preds.cpu().numpy())  # 매번 동기화!

# After
all_preds_gpu = []  # GPU 텐서 리스트
for batch in loader:
    preds = torch.argmax(output.detach(), dim=1)
    all_preds_gpu.append(preds)  # GPU에 보관, 동기화 없음

# Epoch 끝에 한 번만
all_preds_tensor = torch.cat(all_preds_gpu)  # GPU에서 concat
all_preds = all_preds_tensor.cpu().numpy()  # 동기화 1회만
```

### 3. Progress Bar 업데이트 빈도 감소
```python
# Before
for batch_idx, batch in enumerate(loader):
    pbar.set_postfix({'loss': loss.item()})  # 매번 동기화!

# After
for batch_idx, batch in enumerate(loader):
    if (batch_idx + 1) % 10 == 0:  # 10 배치마다만
        current_loss = (running_loss / (batch_idx + 1)).item()
        pbar.set_postfix({'loss': current_loss})
```

### 4. 데이터 프리페칭 (완전 비동기)
```python
class DataPrefetcher:
    def __init__(self, loader, device):
        self.stream = torch.cuda.Stream()  # 별도 스트림
        self.preload()  # 첫 배치 미리 로드
    
    def preload(self):
        with torch.cuda.stream(self.stream):  # 비동기 스트림
            self.next_batch = {
                k: v.to(device, non_blocking=True)  # 비동기 전송
                for k, v in batch.items()
            }
    
    def __next__(self):
        torch.cuda.current_stream().wait_stream(self.stream)  # 효율적 동기화
        batch = self.next_batch
        self.preload()  # 다음 배치 백그라운드 로드
        return batch
```

### 5. Gradient Accumulation
```python
# Before: batch_size=16
optimizer.zero_grad()
loss.backward()
optimizer.step()  # 매 배치마다

# After: batch_size=16 × 4 steps = effective 64
for i, batch in enumerate(loader):
    loss = model(batch) / accum_steps  # loss scaling
    loss.backward()  # gradient 누적
    
    if (i + 1) % accum_steps == 0:  # 4배치마다만
        optimizer.step()  # optimizer 업데이트
        optimizer.zero_grad()

# 장점:
# - Effective batch size 증가 (메모리 절약)
# - Optimizer step 횟수 감소 (속도 향상)
# - 더 안정적인 학습
```

### 6. Mixed Precision GradScaler 최적화
```python
# Before
scaler = torch.cuda.amp.GradScaler()  # 기본 설정

# After
scaler = torch.cuda.amp.GradScaler(
    growth_interval=2000  # 동기화 빈도 감소
)

# growth_interval: loss scaling을 확인하는 주기
# 크게 설정 → 동기화 감소 → 속도 향상
```

---

## 📊 성능 비교

### 동기화 포인트 비교

| 코드 위치 | Before | After | 개선 |
|----------|--------|-------|------|
| **Loss 누적** | 매 배치 (37회) | Epoch 끝 (1회) | 37배 ↓ |
| **예측 수집** | 매 배치 (37회) | Epoch 끝 (1회) | 37배 ↓ |
| **Progress bar** | 매 배치 (37회) | 10배치마다 (4회) | 9배 ↓ |
| **TensorBoard** | 5배치마다 (7회) | 5배치마다 (7회) | 유지 |
| **합계** | **118회/epoch** | **13회/epoch** | **9배 감소** |

### 예상 속도 향상

| 최적화 | 성능 향상 | 누적 |
|--------|----------|------|
| 기본 학습 | - | 1.0x |
| + Data Prefetching | +25% | 1.25x |
| + Pin Memory | +15% | 1.44x |
| + Zero-Sync | +30% | 1.87x |
| + Mixed Precision | +100% | 3.74x |
| + Gradient Accum | +10% | 4.11x |

**총 예상 속도: 4배 향상** 🚀

---

## ⚙️ 설정 옵션

### configs/train_teacher_korean.yaml

```yaml
training:
  # 기본 설정
  batch_size: 16
  num_workers: 2  # 0=auto
  
  # 동기화 최적화
  use_prefetch: true  # 필수! (20-30% 향상)
  gradient_accumulation_steps: 1  # 1=비활성화, 2-4=활성화
  use_compile: false  # torch.compile (PyTorch 2.0+)
  
  # Mixed Precision
  mixed_precision: true  # 필수! (2-3배 향상)
```

### Gradient Accumulation 가이드

| GPU VRAM | batch_size | accum_steps | Effective Batch |
|----------|-----------|-------------|-----------------|
| 8GB | 8 | 2 | 16 |
| 8GB | 4 | 4 | 16 |
| 12GB | 16 | 1 | 16 |
| 12GB | 8 | 4 | 32 |

**사용 예:**
```yaml
# GPU 메모리가 부족할 때
training:
  batch_size: 8  # 작게
  gradient_accumulation_steps: 4  # 크게
  # → Effective batch size: 32
```

---

## 🔬 기술 세부사항

### CPU-GPU 동기화란?

GPU는 비동기로 연산을 수행하지만, 특정 작업은 동기화를 강제합니다:

```python
# 동기화 유발 작업들
x.item()        # 스칼라 값을 Python으로
x.cpu()         # GPU → CPU 전송
x.numpy()       # Tensor → NumPy
print(x)        # 값 출력
if x > 0.5:     # 조건문에서 사용
```

**동기화 시 발생하는 일:**
1. GPU가 모든 대기 중인 연산 완료할 때까지 대기
2. CPU가 GPU 결과를 기다림
3. 파이프라인이 멈춤 (성능 손실!)

### CUDA Streams

```python
# 메인 스트림 (학습)
with torch.cuda.stream(main_stream):
    output = model(input)
    loss.backward()

# 별도 스트림 (데이터 로딩)
with torch.cuda.stream(data_stream):
    next_batch.to('cuda', non_blocking=True)

# → 두 작업이 병렬로 실행됨!
```

### 최적화된 실행 흐름

```
Time →

GPU:  [Forward] [Backward] [Forward] [Backward] [Forward] ...
       ↓         ↓          ↓         ↓          ↓
CPU:   [Load B2] [Load B3] [Load B4] [Load B5] [Load B6] ...
       ↑ 완전 오버랩 → 대기 시간 0!
```

---

## 📈 실제 성능 측정

### 측정 방법

**학습 시작 전:**
```bash
# GPU 사용률 모니터링
nvidia-smi dmon -s u -d 1
```

**목표 지표:**
- ✅ **GPU 사용률**: 95-100% (최적)
- ✅ **GPU 메모리**: 80-90% 사용
- ⚠️ **GPU 사용률**: 60-80% (데이터 병목)
- ❌ **GPU 사용률**: <50% (심각한 병목)

### 병목 진단

**GPU 사용률 낮음 (<70%)**
→ 원인: CPU 데이터 로딩이 느림
→ 해결: `num_workers` 증가 (4 → 6 → 8)

**GPU 메모리 부족**
→ 원인: Batch size가 너무 큼
→ 해결: `gradient_accumulation_steps` 사용
```yaml
batch_size: 8  # 감소
gradient_accumulation_steps: 4  # 증가
# → Effective batch size: 32 유지
```

---

## 💡 Best Practices

### DO ✅

1. **항상 prefetch 사용**
   ```yaml
   use_prefetch: true
   ```

2. **Pin memory 활성화**
   - 자동으로 활성화됨 (create_dataloader)

3. **Persistent workers 사용**
   ```yaml
   num_workers: 4  # >0이면 자동 활성화
   ```

4. **Mixed Precision 활성화**
   ```yaml
   mixed_precision: true
   ```

5. **Progress bar 업데이트 줄이기**
   - 10 배치마다 업데이트 (자동 적용)

### DON'T ❌

1. **매 배치 .item() 호출 금지**
   ```python
   # ❌ Bad
   for batch in loader:
       loss = ...
       losses.append(loss.item())  # 매번 동기화!
   
   # ✅ Good
   losses_gpu = []
   for batch in loader:
       loss = ...
       losses_gpu.append(loss.detach())  # GPU에 유지
   final_loss = torch.stack(losses_gpu).mean().item()  # 1회만
   ```

2. **매 배치 .cpu() 호출 금지**
   ```python
   # ❌ Bad
   for batch in loader:
       preds = model(batch)
       all_preds.append(preds.cpu())  # 매번 동기화!
   
   # ✅ Good
   all_preds_gpu = []
   for batch in loader:
       preds = model(batch)
       all_preds_gpu.append(preds)  # GPU에 유지
   final_preds = torch.cat(all_preds_gpu).cpu()  # 1회만
   ```

3. **불필요한 print() 금지**
   ```python
   # ❌ Bad
   print(f"Loss: {loss}")  # 암묵적 동기화!
   
   # ✅ Good
   # Logging은 10 배치마다만
   if batch_idx % 10 == 0:
       print(f"Loss: {loss.item()}")
   ```

---

## 🔧 고급 최적화

### torch.compile() (PyTorch 2.0+)

```yaml
# configs/train_teacher_korean.yaml
training:
  use_compile: true  # 활성화
```

**효과:**
- 모델을 최적화된 코드로 컴파일
- 불필요한 연산 제거
- Kernel fusion으로 속도 향상
- **예상 향상: 20-40%**

**주의:**
- 첫 실행 시 컴파일 시간 소요 (1-2분)
- 이후 실행은 빠름
- PyTorch 2.0 이상 필요

### Gradient Accumulation

```yaml
training:
  batch_size: 8
  gradient_accumulation_steps: 4
  # Effective batch size: 32
```

**효과:**
- 작은 batch로 큰 batch 효과
- GPU 메모리 절약
- Optimizer step 횟수 감소 → 동기화 감소

**공식:**
```
Effective Batch Size = batch_size × gradient_accumulation_steps × num_gpus
```

### CUDA Graph (실험적)

```python
# 반복되는 연산 그래프를 CUDA Graph로 캡처
# → 오버헤드 완전 제거
# Note: 구현 복잡, 고급 사용자용
```

---

## 📊 성능 프로파일링

### 병목 지점 확인

```python
# torch profiler 사용
with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ],
    record_shapes=True,
    with_stack=True
) as prof:
    for batch in loader:
        output = model(batch)
        loss.backward()

# 결과 확인
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

### nvidia-smi 실시간 모니터링

```powershell
# GPU 사용률, 메모리, 온도 확인
while($true) { 
    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv
    Start-Sleep -Seconds 1
}
```

**이상적인 출력:**
```
utilization.gpu [%], memory.used [MiB], memory.total [MiB], temperature.gpu
98 %, 7234 MiB, 8192 MiB, 72
99 %, 7234 MiB, 8192 MiB, 73
98 %, 7234 MiB, 8192 MiB, 72
```

---

## 🎓 동기화 최소화 원칙

### 1. "Keep GPU Busy"
```
GPU는 항상 연산 중이어야 함
대기 시간 = 0
```

### 2. "CPU and GPU in Parallel"
```
CPU: 데이터 로드
GPU: 학습
→ 동시에 실행
```

### 3. "Sync Only When Necessary"
```
Epoch 끝, Checkpoint 저장 시에만 동기화
중간 과정은 모두 비동기
```

### 4. "Batch Operations"
```
개별 텐서 전송 대신 배치로 전송
Cat → Concat → 한 번에 전송
```

---

## 🚀 실행 예시

### 기본 실행 (모든 최적화 자동 적용)
```bash
C:\Users\fwdw9\anaconda3\envs\deepfake_fixed\python.exe scripts/train.py --config configs/train_teacher_korean.yaml
```

### 고급 실행 (수동 튜닝)
```bash
# Gradient accumulation으로 effective batch size 증가
C:\Users\fwdw9\anaconda3\envs\deepfake_fixed\python.exe scripts/train.py --config configs/train_teacher_korean.yaml

# configs/train_teacher_korean.yaml 수정:
# gradient_accumulation_steps: 4
# → Effective batch size: 16 × 4 = 64
```

### num_workers 튜닝
```bash
# CPU 코어 활용 최대화
C:\Users\fwdw9\anaconda3\envs\deepfake_fixed\python.exe scripts/train.py --config configs/train_teacher_korean.yaml --num_workers 8

# Windows에서 에러 시
C:\Users\fwdw9\anaconda3\envs\deepfake_fixed\python.exe scripts/train.py --config configs/train_teacher_korean.yaml --num_workers 0
```

---

## 📝 체크리스트

학습 시작 전:
- [ ] `use_prefetch: true` 확인
- [ ] `mixed_precision: true` 확인
- [ ] `num_workers` 설정 (0=auto, 또는 2-8)
- [ ] GPU 메모리 여유 확인
- [ ] nvidia-smi 준비

학습 중 확인:
- [ ] GPU 사용률 95%+ 유지
- [ ] Progress bar 업데이트가 10배치마다만
- [ ] 동기화 경고 메시지 없음
- [ ] Loss가 정상 감소

---

## 🎯 예상 결과

### Before (기본 구현)
```
Epoch 0: 100%|████| 37/37 [25:00<00:00, 40.54s/it]
→ 1 epoch: 25분
→ 10 epochs: 4.2시간
```

### After (Zero-Sync 최적화)
```
Epoch 0: 100%|████| 37/37 [06:15<00:00, 10.14s/it]
→ 1 epoch: 6.25분
→ 10 epochs: 1.0시간
```

**속도 향상: 4배 빠름!** ⚡

---

**날짜**: 2025-10-13  
**버전**: 1.0 - Zero-Sync 최적화 완료




