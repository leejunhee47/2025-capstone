# 모바일 숏폼 딥페이크 탐지 - 데이터 전략 계획

**작성일**: 2025-10-14
**목표**: TikTok/Reels/Shorts 특화 딥페이크 탐지 모바일 앱

---

## 📊 현재 상황 분석

### 1. 현재 데이터셋 (Korean Deepfake Dataset)
- **규모**: 975개 (Train 595, Val 133, Test 147)
- **비율**: 84% Fake, 16% Real (심각한 불균형)
- **변조 타입**: 주로 face_swap
- **성능**: Val Acc 94.74%, F1 96.92%

### 2. 주요 문제점
| 문제 | 설명 | 영향 |
|------|------|------|
| **과적합** | Train 98% vs Val 94% (Gap 10%) | 실전 성능 저하 |
| **데이터 부족** | 595개 train samples | 일반화 어려움 |
| **다양성 부족** | 단일 변조 방법 (face_swap) | 다른 변조 탐지 불가 |
| **전처리 오류** ⚠️ | 9:16 영상 → 1:1 정사각형 강제 변환 | **얼굴 왜곡** |

### 3. 프로젝트 목표 vs 현실
| 항목 | 목표 | 현재 상황 | 상태 |
|------|------|-----------|------|
| 플랫폼 | TikTok/Reels/Shorts | 일반 한국어 영상 | ❌ |
| 해상도 | 9:16 세로 (1080×1920) | 224×224 정사각형 (왜곡) | ❌ |
| 변조 타입 | Face swap, Lip sync, Diffusion | Face swap만 | ❌ |
| 실제 압축 | TikTok/Instagram 압축 반영 | 미반영 | ❌ |
| 언어 | 다국어 | 한국어 특화 | ✅ (장점) |

---

## 🎯 권장 전략: 혼합 접근법 (Hybrid Approach)

**결론**: **기존 데이터셋 + 새 데이터셋 혼합 학습**

### 이유
#### 기존 한국어 데이터의 가치
- ✅ 한국어 특화 (한국 시장용 필수)
- ✅ 이미 94% 성능 달성
- ✅ 전처리 완료 (975개)

#### 새 데이터셋 추가의 필요성
- ✅ 과적합 해결 (데이터 다양성)
- ✅ **실제 숏폼 플랫폼 특성** 반영 (TikTok 압축)
- ✅ 다양한 변조 방법 학습
- ✅ 일반화 성능 향상

---

## 🛠️ 실행 계획

### Phase 1: 전처리 수정 (최우선) 🚨

**기간**: 1-2일
**우선순위**: 긴급 (현재 결과가 왜곡된 데이터 기반)

#### 1-1. Aspect Ratio 보존 전처리 구현

**현재 문제** (`preprocessing.py:107`):
```python
# 잘못된 방식: 왜곡 발생
frame = cv2.resize(frame, self.frame_size)  # (224, 224)
# 9:16 영상 (1080×1920) → 1:1 정사각형 → 얼굴이 가로로 찌그러짐
```

**수정 방법** (Center Crop):
```python
def resize_with_center_crop(frame, target_size=(224, 224)):
    """
    9:16 영상을 왜곡 없이 224×224로 변환

    Steps:
    1. 짧은 쪽(가로)을 224에 맞춤
    2. 긴 쪽(세로)은 비율 유지하며 리사이즈
    3. 중앙 224만 크롭

    예: 1080×1920 → 224×398 (리사이즈) → 224×224 (중앙 크롭)
    """
    h, w = frame.shape[:2]
    target_h, target_w = target_size

    # Aspect ratio 계산
    aspect = w / h
    target_aspect = target_w / target_h

    if aspect > target_aspect:
        # 가로가 더 긴 경우 (일반 영상)
        new_h = target_h
        new_w = int(target_h * aspect)
    else:
        # 세로가 더 긴 경우 (숏폼)
        new_w = target_w
        new_h = int(target_w / aspect)

    # 리사이즈
    resized = cv2.resize(frame, (new_w, new_h))

    # 중앙 크롭
    start_x = (new_w - target_w) // 2
    start_y = (new_h - target_h) // 2
    cropped = resized[start_y:start_y+target_h, start_x:start_x+target_w]

    return cropped
```

**수정 파일**:
- `mobile_deepfake_detector/src/data/preprocessing.py`
  - `VideoPreprocessor.extract_frames()` 메서드 수정 (줄 107)

#### 1-2. 전체 데이터셋 재전처리

```bash
# 1. 기존 전처리 데이터 백업
mv preprocessed_data_real preprocessed_data_real_old

# 2. 재전처리 (975개 전부)
python preprocess_parallel.py --split all --no-resume --workers 6

# 예상 시간: 1.5-3시간 (6 workers 기준)
```

#### 1-3. 재학습 및 성능 비교

```bash
# 재학습
cd mobile_deepfake_detector
python scripts/train.py --config configs/train_teacher_korean.yaml

# 성능 비교
# Before (왜곡 데이터): Val Acc 94.74%
# After (수정 데이터): Val Acc ??% (예상: +2-5%)
```

**예상 개선**:
- +2-5% 정확도 향상
- 얼굴 특징 왜곡 제거로 더 정확한 학습

---

### Phase 2: Data Augmentation 강화 (단기)

**기간**: 1일
**목표**: 과적합 완화, 일반화 성능 향상

#### 2-1. Config 수정

**파일**: `configs/train_teacher_korean.yaml`

```yaml
dataset:
  augmentation:
    enabled: true

    # Video augmentation (강화)
    video_aug:
      - type: "compression"
        params:
          codecs: ["h264", "h265"]
          crf: [20, 32]           # 더 넓은 범위 (기존: 23-28)
          prob: 0.5               # 확률 증가 (기존: 0.3)

      - type: "noise"
        params:
          std: [0.01, 0.05]       # 범위 확대 (기존: 0.01-0.03)
          prob: 0.3               # 확률 증가 (기존: 0.2)

      - type: "color_jitter"
        params:
          brightness: 0.2         # 증가 (기존: 0.1)
          contrast: 0.2           # 증가 (기존: 0.1)
          saturation: 0.2         # 증가 (기존: 0.1)
          hue: 0.1                # 증가 (기존: 0.05)
          prob: 0.5               # 확률 증가 (기존: 0.3)

      # 새로 추가
      - type: "rotation"
        params:
          angle: [-5, 5]          # 약간의 회전
          prob: 0.3

      - type: "flip"
        params:
          horizontal: true        # 좌우 반전
          prob: 0.5

      - type: "blur"
        params:
          kernel: [3, 5, 7]       # 블러 효과
          prob: 0.2

      # TikTok/Instagram 스타일 필터 (추가)
      - type: "tiktok_filter"
        params:
          styles: ["beauty", "vintage", "cool"]
          prob: 0.3

    # Audio augmentation (강화)
    audio_aug:
      - type: "noise"
        params:
          snr_db: [10, 30]        # 범위 확대 (기존: 15-25)
          prob: 0.3               # 확률 증가 (기존: 0.2)

      # 새로 추가
      - type: "time_stretch"
        params:
          rate: [0.9, 1.1]        # 속도 변화
          prob: 0.2

      - type: "pitch_shift"
        params:
          steps: [-2, 2]          # 음높이 변화
          prob: 0.2
```

#### 2-2. Augmentation 구현

**새 파일**: `mobile_deepfake_detector/src/data/augmentation.py`

주요 함수:
- `apply_rotation()`
- `apply_horizontal_flip()`
- `apply_gaussian_blur()`
- `apply_tiktok_filter()`
- `apply_time_stretch()`
- `apply_pitch_shift()`

#### 2-3. 재학습 및 검증

```bash
python scripts/train.py --config configs/train_teacher_korean.yaml

# 목표:
# - Train-Val gap 감소 (10% → 5% 이하)
# - Test 정확도 유지 또는 향상
```

**예상 효과**:
- Train-Val gap 감소 (과적합 완화)
- +1-3% 일반화 성능 향상

---

### Phase 3: 새 데이터셋 추가 (중기)

**기간**: 3-5일
**목표**: 데이터 다양성 확보, 실제 플랫폼 특성 반영

#### 3-1. 추천 데이터셋 (우선순위)

##### 1순위: Deepfake-Eval-2024 ⭐⭐⭐

**선정 이유**:
- TikTok/Instagram 실제 영상 포함
- 2024년 최신 데이터
- 실제 플랫폼 압축 반영

**데이터 정보**:
- **규모**: 44시간 비디오 (수천 개 영상 추정)
- **플랫폼**: TikTok, Instagram, YouTube, X (Twitter)
- **변조 타입**:
  - Face swapping
  - Lip syncing
  - Diffusion-generated content
  - Non-facial manipulations
  - Selective facial manipulations
- **다양성**: 52개 언어 (78.7% 영어)
- **URL**: https://arxiv.org/html/2503.02857v1

**다운로드 계획**:
```bash
# TikTok/Instagram 숏폼 영상만 필터링
# 기준:
# - 길이: 15-60초
# - 해상도: 9:16 세로
# - 플랫폼: TikTok, Instagram
# 예상: 500-1000개 영상
```

##### 2순위: FakingRecipe (TikTok 특화) ⭐⭐⭐

**선정 이유**:
- TikTok 전용 데이터셋
- TikTok 압축/필터 반영
- 실제 사용자 생성 콘텐츠

**특징**:
- TikTok 특유의 편집 효과
- 실제 사용자 업로드 패턴
- 다양한 필터 및 효과

##### 3순위: AV-Deepfake1M ⭐⭐

**선정 이유**:
- 대규모 (100만 개)
- 다양한 변조 방법

**단점**:
- 일반 영상 (숏폼 특화 아님)
- 다운로드 시간 오래 걸림

**용도**:
- 사전 학습 (Pre-training)용
- 기본 특징 학습

#### 3-2. 데이터셋 전처리

```bash
# Deepfake-Eval-2024 전처리
python preprocess_parallel.py \
    --input_dir data/deepfake_eval_2024/tiktok_filtered \
    --output_dir preprocessed_deepfake_eval_2024 \
    --split all \
    --workers 6

# 예상 시간: 2-4시간 (500-1000개 기준)
```

#### 3-3. 데이터셋 혼합 전략

**Config 수정**: `configs/train_teacher_korean_mixed.yaml`

```yaml
dataset:
  name: "Mixed_Deepfake"

  # 여러 데이터셋 혼합
  sources:
    - name: "Korean_Deepfake"
      root_dir: "E:/capstone/preprocessed_data_real"
      weight: 0.5              # 50% (한국어 특화 유지)
      enabled: true

    - name: "Deepfake_Eval_2024_TikTok"
      root_dir: "E:/capstone/preprocessed_deepfake_eval_2024"
      weight: 0.4              # 40% (TikTok/Instagram)
      enabled: true

    - name: "FakingRecipe"
      root_dir: "E:/capstone/preprocessed_faking_recipe"
      weight: 0.1              # 10% (TikTok 특화)
      enabled: false           # 선택적 사용

  # 총 예상 규모
  # Korean: 595 (50%)
  # Deepfake-Eval: 600 (40%)
  # Total: ~1200 train samples
```

#### 3-4. 혼합 학습

```bash
# 혼합 데이터로 학습
python scripts/train.py --config configs/train_teacher_korean_mixed.yaml

# 목표:
# - Train samples: 1200+
# - 과적합 해소
# - 일반화 성능 향상
```

**예상 효과**:
- +3-7% 정확도 향상
- 다양한 변조 방법 탐지 가능
- 실제 플랫폼 환경에서 성능 개선

---

### Phase 4: Transfer Learning (선택, 장기)

**기간**: 1주일
**조건**: 시간과 리소스 여유 시

#### 4-1. 3단계 학습 전략

**Stage 1: 대규모 사전 학습**
```yaml
# Config: train_teacher_pretrain.yaml
dataset:
  name: "AV_Deepfake1M"
  samples: 100000             # 10만 개

training:
  epochs: 10
  lr: 0.001
  batch_size: 32

  checkpoint:
    save_dir: "models/checkpoints/pretrain"
```

**Stage 2: 숏폼 파인튜닝**
```yaml
# Config: train_teacher_finetune_shorts.yaml
model:
  pretrained: "models/checkpoints/pretrain/best.pth"  # Stage 1 로드

dataset:
  sources:
    - "Korean_Deepfake"
    - "Deepfake_Eval_2024_TikTok"
    - "FakingRecipe"

training:
  epochs: 15
  lr: 0.0001              # 낮은 학습률 (파인튜닝)
  freeze_layers:
    - "gru.layers.0"      # 첫 번째 GRU 레이어 고정
```

**Stage 3: 한국어 특화 파인튜닝**
```yaml
# Config: train_teacher_finetune_korean.yaml
model:
  pretrained: "models/checkpoints/finetune_shorts/best.pth"

dataset:
  name: "Korean_Deepfake"   # 한국어만

training:
  epochs: 5
  lr: 0.00005             # 매우 낮은 학습률
  freeze_layers:
    - "gru"               # GRU 전체 고정
    # Dense와 Attention만 학습
```

#### 4-2. 실행 순서

```bash
# Stage 1: 사전 학습 (2-3일)
python scripts/train.py --config configs/train_teacher_pretrain.yaml

# Stage 2: 숏폼 파인튜닝 (1-2일)
python scripts/train.py --config configs/train_teacher_finetune_shorts.yaml

# Stage 3: 한국어 파인튜닝 (0.5일)
python scripts/train.py --config configs/train_teacher_finetune_korean.yaml

# 최종 평가
python scripts/evaluate.py --checkpoint models/checkpoints/finetune_korean/best.pth --split test
```

**예상 효과**:
- 최대 성능 달성 (97-99% 목표)
- 강력한 일반화 능력
- 다양한 환경에서 안정적 성능

---

## 📈 예상 성능 개선

| Phase | 작업 | 현재 | 예상 | 개선 |
|-------|------|------|------|------|
| **현재** | Korean only (왜곡 데이터) | 94.74% | - | - |
| **Phase 1** | 전처리 수정 | 94.74% | 96-97% | +2-3% |
| **Phase 2** | Augmentation 강화 | 96% | 97-98% | +1-2% |
| **Phase 3** | 새 데이터 추가 | 97% | 98-99% | +1-2% |
| **Phase 4** | Transfer Learning | 98% | 99-99.5% | +1-1.5% |

**최종 목표**: **Test Accuracy 97-99%**

---

## 🔧 구현 우선순위

### 즉시 실행 (Critical)
1. **Phase 1: 전처리 수정** 🚨
   - 현재 결과가 왜곡된 데이터 기반
   - 가장 큰 영향 예상 (+2-5%)
   - 시간: 1-2일

### 단기 실행 (High Priority)
2. **Phase 2: Augmentation**
   - 빠른 개선 가능
   - 코드 수정만으로 가능
   - 시간: 1일

### 중기 실행 (Medium Priority)
3. **Phase 3: 새 데이터셋**
   - 근본적 문제 해결
   - 다운로드 및 전처리 필요
   - 시간: 3-5일

### 장기 실행 (Optional)
4. **Phase 4: Transfer Learning**
   - 최고 성능 달성
   - 많은 시간/리소스 필요
   - 시간: 1주일

---

## 📝 체크리스트

### Phase 1: 전처리 수정
- [ ] `preprocessing.py` 수정 (Center Crop 구현)
- [ ] 기존 데이터 백업
- [ ] 전체 재전처리 (975개)
- [ ] 재학습 및 성능 비교
- [ ] 결과 문서화

### Phase 2: Augmentation
- [ ] Config 수정 (Augmentation 파라미터)
- [ ] `augmentation.py` 구현
- [ ] 재학습
- [ ] 과적합 개선 확인
- [ ] 결과 문서화

### Phase 3: 새 데이터셋
- [ ] Deepfake-Eval-2024 다운로드
- [ ] TikTok/Instagram 영상 필터링
- [ ] 전처리 (500-1000개)
- [ ] Mixed config 작성
- [ ] 혼합 학습
- [ ] Test 평가
- [ ] 결과 문서화

### Phase 4: Transfer Learning
- [ ] AV-Deepfake1M 다운로드 (선택)
- [ ] Stage 1: 사전 학습
- [ ] Stage 2: 숏폼 파인튜닝
- [ ] Stage 3: 한국어 파인튜닝
- [ ] 최종 평가
- [ ] 결과 문서화

---

## 🎯 성공 지표

### 정량적 지표
- **Test Accuracy**: 97% 이상
- **F1 Score**: 97% 이상
- **Precision**: 95% 이상
- **Recall**: 95% 이상
- **과적합 Gap**: 5% 이하 (Train-Val)

### 정성적 지표
- ✅ 다양한 변조 방법 탐지 (Face swap, Lip sync, Diffusion)
- ✅ 실제 플랫폼 압축 영상 탐지
- ✅ 9:16 세로 영상 올바른 처리
- ✅ 한국어 영상 특화 유지

---

## 💡 추가 고려사항

### 1. 모바일 배포 대비
- **모델 경량화**: Phase 3 완료 후 진행
  - Pruning: 256 → 128 hidden units
  - Quantization: FP32 → INT8
  - Knowledge Distillation
  - 목표: <3.2MB, <100ms inference

### 2. 실시간 처리 최적화
- **Inference 최적화**:
  - ONNX 변환
  - TensorRT 최적화 (Android)
  - CoreML 변환 (iOS)

### 3. XAI (설명 가능한 AI)
- Grad-CAM 시각화
- Attention 시각화
- 사용자에게 "왜 딥페이크인지" 설명

---

## 📞 다음 단계

1. **Phase 1 시작**: 전처리 수정 구현
2. **진행 상황 문서화**: 각 Phase 완료 후 결과 기록
3. **정기 평가**: Test 세트로 객관적 성능 측정
4. **피드백 반영**: 실제 사용 환경에서 테스트

---

**작성자**: Claude Code
**최종 수정**: 2025-10-14
