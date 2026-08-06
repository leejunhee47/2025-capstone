# CLAUDE.md

한국어 숏폼 딥페이크 탐지 프로젝트 가이드 (Claude Code용)

---

## 프로젝트 개요

**목표**: TikTok, Reels, YouTube Shorts 등 한국어 숏폼 비디오의 딥페이크 탐지

**핵심 구조**: Hybrid XAI Pipeline
- **Stage 1 (MMMS-BA)**: 전체 비디오 스캔 → 의심 구간 탐지
- **Stage 2 (PIA)**: 의심 구간 정밀 분석 → 음소-입술 동기화 검증
- **앙상블**: 두 모델 결과 통합 + 한국어 XAI 설명 생성

---

## 1. 파이프라인 아키텍처

### 전체 흐름 (`hybrid_pipeline.py`)

```
Raw Video (.mp4)
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ STEP 1: UnifiedFeatureExtractor (30fps 통합 추출)            │
│                                                              │
│   ├─ frames_30fps: (T, 224, 224, 3)     # RGB 프레임         │
│   ├─ audio: (T_audio, 40)               # MFCC 특성          │
│   ├─ phoneme_labels_30fps: (T,)         # WhisperX 음소      │
│   ├─ phoneme_intervals: List[dict]      # 정확한 타이밍      │
│   ├─ mar_30fps: (T, 1)                  # 입 움직임 (MAR)    │
│   ├─ arcface_30fps: (T, 512)            # 얼굴 임베딩        │
│   │                                                          │
│   └─ 10fps 다운샘플링 (MMMS-BA용):                           │
│       ├─ frames_10fps: (T/3, 224, 224, 3)                   │
│       └─ lip_10fps: (T/3, 112, 112, 3)                      │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ STEP 2: Stage1Scanner (MMMS-BA)                              │
│                                                              │
│   입력: frames_10fps, audio, lip_10fps                       │
│   출력: frame_probs, verdict, suspicious_intervals (5~10개)  │
│                                                              │
│   의심 구간 추출 로직:                                       │
│   - 동적 percentile threshold                                │
│   - 연속 프레임 grouping → 구간 병합                         │
│   - 최소 3초 보장, 0.5초 padding                             │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ STEP 3.5: 음소 커버리지 필터링                               │
│                                                              │
│   - 각 의심 구간에서 14개 핵심 음소 중 3개 이상 있는지 확인  │
│   - 커버리지 부족 구간 제외                                  │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ STEP 4: Stage2Analyzer (PIA)                                 │
│                                                              │
│   입력: frames_30fps, mar_30fps, arcface_30fps, phonemes     │
│   처리: 14×5 grid 리샘플링 (14개 음소 × 5 프레임)            │
│   출력: verdict, confidence, geometry_analysis, phoneme_attn │
│                                                              │
│   Fallback 전략:                                             │
│   - Tier 1: 침묵 포함 재시도                                 │
│   - Tier 2: 전체 비디오 분석                                 │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ STEP 5: ResultAggregator                                     │
│                                                              │
│   앙상블: MMMS-BA (0.4) + PIA (0.6)                          │
│   Strong signal 우선 (confidence > 0.9)                      │
│   한국어 요약 생성                                           │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ Visualizations                                               │
│                                                              │
│   - ThumbnailGenerator: Detection card (300×200)             │
│   - Stage1 Timeline: 프레임별 fake 확률 그래프               │
│   - PIAVisualizer: MAR 분석, 음소 어텐션, 브랜치 기여도      │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
Output: JSON + PNG 시각화
```

---

## 2. 데이터셋 구조

### 원본 데이터
```
real_deepfake_dataset/
└── 003.딥페이크/
    └── 1.Training/
        ├── 원천데이터/
        │   ├── 01.원본/           # Real 비디오
        │   └── 02.변조/           # Fake 비디오 (deepfake)
        └── 라벨링데이터/
            └── TL_*.json         # 메타데이터
```

### MMMS-BA 전처리 데이터
```
preprocessed_mmms-ba/
├── real/
│   ├── 00000.npz
│   └── ...
└── fake/
    ├── 00000.npz
    └── ...
```

### PIA 전처리 데이터
```
F:/preprocessed_data_pia_optimized/
├── train/
│   ├── 00000.npz
│   └── ...
├── val/
├── test/
├── train_checkpoint.json
├── val_checkpoint.json
└── test_checkpoint.json
```

---

## 3. 전처리 (Preprocessing)

### 3.1 MMMS-BA 전처리

**파일**: `preprocess_full_dataset.py`

**실행 명령어**:
```bash
python preprocess_full_dataset.py --workers 6 --checkpoint 50
```

**NPZ 저장 구조**:
```python
np.savez_compressed(
    output_path,
    frames=result['frames'],      # (50, 224, 224, 3) float32 [0,1]
    audio=result['audio'],        # (T, 40) MFCC
    lip=result['lip'],            # (50, 112, 112, 3) float32 [0,1]
    video_id='filename'
)
```

**설정값**:
| 항목 | 값 |
|------|-----|
| max_frames | 50 (균일 샘플링) |
| frame_size | 224×224 |
| lip_size | 112×112 |
| sample_rate | 16000 Hz |
| n_mfcc | 40 |
| hop_length | 512 |
| n_fft | 2048 |

**Preprocessor**: `ShortsPreprocessor` (mobile_deepfake_detector/src/data/preprocessing.py)

---

### 3.2 PIA 전처리

**파일**: `preprocess_parallel_optimized.py`

**실행 명령어**:
```bash
# 상태 확인
python preprocess_parallel_optimized.py --status

# 개별 split 처리
python preprocess_parallel_optimized.py --split train --workers 2
python preprocess_parallel_optimized.py --split val --workers 2
python preprocess_parallel_optimized.py --split test --workers 2

# 전체 처리
python preprocess_parallel_optimized.py --split all --workers 2
```

**NPZ 저장 구조**:
```python
np.savez_compressed(
    output_path,
    frames=processed_frames_224,   # (T, 224, 224, 3) float32 [0,1]
    audio=audio,                   # (T_audio, 40) MFCC
    lip=lip,                       # (T, 112, 112, 3) float32 [0,1]
    arcface=arcface,               # (T, 512) ArcFace 임베딩
    geometry=geometry,             # (T, 1) MAR (Mouth Aspect Ratio)
    phoneme_labels=phoneme_labels, # (T,) 음소 레이블 문자열
    timestamps=timestamps,         # (T,) 프레임별 시간
    label=0/1,                     # 0=Real, 1=Fake
    video_id='filename'
)
```

**설정값**:
| 항목 | 값 |
|------|-----|
| target_fps | 5 (5 FPS 샘플링) |
| max_frames | None (전체 프레임) |
| max_duration | 60초 |
| min_duration | 15초 |
| frame_size | 224×224 (학습용) |
| raw_frame_size | 384×384 (MAR/ArcFace용) |
| lip_size | 112×112 |
| sample_rate | 16000 Hz |
| n_mfcc | 40 |

**최적화 기법**:
1. **Frame Reuse**: 비디오 1회 디코딩 → 두 가지 해상도 생성 (50% 속도 향상)
2. **Audio Reuse**: WAV 1회 추출 → MFCC + Phoneme 모두 사용 (~8초 절약)
3. **병렬 실행**: MAR + Audio를 ThreadPool로 동시 처리
4. **GPU 격리**: ArcFace 단독 GPU 실행 (VRAM 충돌 방지)
5. **Whisper base 모델**: large-v3 대비 -1.5GB VRAM, 10배 빠름

**예상 속도**: 46~50초/비디오 (기존 128초 대비 64% 개선)

---

## 4. 모델 아키텍처

### 4.1 MMMS-BA (Multi-Modal Multi-Sequence Bi-modal Attention)

**파일**: `mobile_deepfake_detector/src/models/teacher.py`

**구조**:
```
입력
├─ Audio Branch
│   ├─ Input: (B, T_audio, 40)
│   ├─ ModalityEncoder: Bi-GRU(40 → 300×2) + Dropout(0.3)
│   ├─ Dense: (600 → 100, Tanh)
│   └─ Output: (B, T_audio, 100)
│
├─ Visual Branch
│   ├─ Input: (B, T_frames, 3, 224, 224)
│   ├─ FeatureExtractor: CNN (3 → 256)
│   ├─ ModalityEncoder: Bi-GRU(256 → 300×2) + Dropout(0.3)
│   ├─ Dense: (600 → 100, Tanh)
│   └─ Output: (B, T_frames, 100)
│
└─ Lip Branch
    ├─ Input: (B, T_lip, 3, 112, 112)
    ├─ FeatureExtractor: CNN (3 → 128)
    ├─ ModalityEncoder: Bi-GRU(128 → 300×2) + Dropout(0.3)
    ├─ Dense: (600 → 100, Tanh)
    └─ Output: (B, T_lip, 100)

Bi-modal Attention (3쌍)
├─ Visual-Lip Attention → (B, T, 200)
├─ Audio-Visual Attention → (B, T, 200)
└─ Lip-Audio Attention → (B, T, 200)

결합: [vl_att, av_att, la_att, a_dense, v_dense, l_dense] → (B, T, 900)

Classifier: (900 → 2)
├─ 비디오 레벨: (B, 2) - 평균 pooling
└─ 프레임 레벨: (B, T, 2) - TimeDistributed
```

**하이퍼파라미터**:
| 항목 | 값 |
|------|-----|
| gru_hidden_size | 300 (bi-directional → 600) |
| gru_num_layers | 1 |
| gru_dropout | 0.3 |
| dense_hidden_size | 100 |
| dense_dropout | 0.3 |
| num_classes | 2 |

---

### 4.2 PIA (Phoneme-Identity-Appearance)

**파일**: `mobile_deepfake_detector/src/models/pia_model.py`

**구조**:
```
입력 (14×5 grid: 14개 음소 × 5 프레임)
├─ geoms: (B, 14, 5, 1)       # MAR geometry
├─ imgs: (B, 14, 5, 3, H, W)  # Lip crop images
├─ arcs: (B, 14, 5, 512)      # ArcFace embeddings
└─ mask: (B, 14, 5)           # Valid data mask

├─ Visual Branch (3D CNN + EfficientNet-B0)
│   ├─ 3D CNN: (3, F, H, W) → temporal modeling
│   ├─ Mean pooling over F
│   ├─ EfficientNet backbone → (1280, h, w)
│   ├─ Projector: (1280) → 128
│   └─ Output: (B, 14, 128)
│
├─ Geometry Branch (MLP)
│   ├─ Mean pooling: (B, 14, 1)
│   ├─ Linear: (1 → 128, ReLU)
│   └─ Output: (B, 14, 128)
│
└─ Identity Branch (ArcFace)
    ├─ Linear: (512 → 128, ReLU)
    ├─ Mean pooling over F
    └─ Output: (B, 14, 128)

결합: Concatenate → (B, 14, 384)

Multi-Head Attention Pooling
├─ Learnable query: (num_heads, 1, 384)
├─ Attention scores: (B, num_heads, 1, 14)
└─ Weighted aggregation → (B, 384)

Classifier: (384 → 128, ReLU) → (128 → 2)
Output: (B, 2)
```

**14개 핵심 음소** (KEEP_PHONEMES_KOREAN):
```python
{'A', 'E', 'I', 'O', 'U', 'EU', 'EO', 'WI', 'WE', 'iA', 'iEO', 'iO', 'uA', 'uEO'}
```

---

## 5. 학습 (Training)

### 5.1 학습 설정

**Config 파일**: `mobile_deepfake_detector/configs/train_teacher_korean.yaml`

**주요 설정**:
```yaml
model:
  gru:
    hidden_size: 300
    num_layers: 1
    dropout: 0.3
  dense:
    hidden_size: 100
    dropout: 0.3

training:
  epochs: 15
  batch_size: 16
  lr: 0.0005
  optimizer: adam
  scheduler: cosine (T_max=15)
  mixed_precision: true
  grad_clip: 1.0

  # 클래스 불균형 처리 (논문 기반)
  use_weighted_sampler: false  # 자연스러운 샘플링
  use_weighted_loss: false     # 표준 Cross Entropy
  class_weights: [1.0, 1.0]

  early_stopping:
    patience: 5
    monitor: val_loss

dataset:
  video:
    max_frames: 50
    frame_size: [224, 224]
  lip:
    size: [112, 112]  # ⚠️ 정확한 값
  audio:
    sample_rate: 16000
    n_mfcc: 40
```

### 5.2 학습 명령어

```bash
cd mobile_deepfake_detector

# CUDA 확인
python scripts/check_cuda.py

# 학습 시작
python scripts/train.py --config configs/train_teacher_korean.yaml

# TensorBoard 모니터링
tensorboard --logdir logs/tensorboard --port 6006
```

### 5.3 학습 출력

```
mobile_deepfake_detector/
├── models/checkpoints/
│   ├── mmms-ba_best.pth       # Best validation accuracy
│   ├── mmms-ba_last.pth       # Latest checkpoint
│   └── mmms-ba_epoch_*.pth    # Per-epoch checkpoints
├── logs/
│   ├── mmms-ba_train.log      # Training logs
│   └── tensorboard/           # TensorBoard logs
└── outputs/korean/
    └── evaluation/            # Test results
```

---

## 6. 추론 (Inference)

### 6.1 Hybrid Pipeline 실행

```bash
cd mobile_deepfake_detector

# 단일 비디오 분석
python -m src.xai.hybrid_pipeline \
    --video path/to/video.mp4 \
    --mmms-model models/checkpoints/mmms-ba_fulldata_best.pth \
    --pia-model F:/preprocessed_data_pia_optimized/checkpoints/best.pth \
    --output-dir outputs/hybrid_xai \
    --device cuda
```

### 6.2 출력 구조

```
outputs/hybrid_xai/{video_id}/
├── result.json              # 전체 분석 결과 (JSON)
├── thumbnail.png            # Detection card (300×200)
├── {video_id}_stage1_timeline.png  # MMMS-BA 시간축 분석
└── {video_id}_pia_xai.png   # PIA XAI 시각화 (2×2 패널)
```

### 6.3 결과 JSON 구조

```json
{
  "metadata": {
    "video_id": "fake_1250",
    "video_path": "...",
    "processing_time_ms": 15234
  },
  "detection": {
    "verdict": "fake",
    "confidence": 0.8732,
    "prediction_label": "FAKE"
  },
  "summary": {
    "korean": {
      "primary_reason": "음소 'ㅣ', 'ㅎ', 'ㅏ'에서 입 모양 불일치 탐지",
      "detailed_explanation": "의심 구간 [2.3s - 5.1s]에서 13개 음소 분석..."
    }
  },
  "stage1_result": {
    "verdict": "fake",
    "confidence": 0.75,
    "frame_probs": [...]
  },
  "pia_result": {
    "verdict": "fake",
    "confidence": 0.87,
    "matched_phonemes": [...],
    "all_phonemes": [...],
    "geometry_analysis": {...}
  }
}
```

---

## 7. Import 모듈 트리

### hybrid_pipeline.py 의존성

```
hybrid_pipeline.py
│
├── unified_feature_extractor.py (UnifiedFeatureExtractor)
│   ├── HybridPhonemeAligner (WhisperX + Wav2Vec2 음소 정렬)
│   │   └── whisper_model="base", compute_type="float16"
│   ├── EnhancedMARExtractor (MediaPipe 입 움직임)
│   │   └── MAR_vertical, MAR_horizontal, Aspect_ratio, Lip_roundness
│   ├── ArcFaceExtractor (InsightFace 얼굴 임베딩)
│   │   └── model_name="buffalo_l", det_size=(320, 320)
│   ├── AudioPreprocessor (MFCC 추출)
│   │   └── sample_rate=16000, n_mfcc=40, hop_length=512
│   └── VideoPreprocessor (프레임/립 추출)
│       └── target_fps=30, frame_size=(224, 224), lip_size=(112, 112)
│
├── stage1_scanner.py (Stage1Scanner)
│   └── MMMSBA 모델 (teacher.py)
│       └── ModalityEncoder, BiModalAttention, Classifier
│
├── stage2_analyzer.py (Stage2Analyzer)
│   ├── PIAModel (pia_model.py)
│   │   └── VisualBranch, GeometryBranch, IdentityBranch, AttentionPooling
│   ├── PIAExplainer (XAI 분석)
│   └── hybrid_utils (resample_frames_to_pia_format, resample_features_to_grid)
│
├── result_aggregator.py (ResultAggregator)
│   └── ensemble(), generate_korean_summary(), build_final_result()
│
├── pia_visualizer.py (PIAVisualizer)
│   └── plot_geometry_analysis(), plot_phoneme_attention(), plot_branch_contributions()
│
├── thumbnail_generator.py (generate_detection_card)
│   └── 비디오 프레임 + 판정 배지 오버레이
│
├── feature_cache.py (FeatureCache)
│   └── 추출된 특징 캐싱 (선택적)
│
└── jamo_to_mfa.py (mfa_to_korean)
    └── MFA 음소 → 한글 자모 변환
```

### 유틸리티 모듈

```
mobile_deepfake_detector/src/utils/
│
├── hybrid_phoneme_aligner_v2.py
│   └── HybridPhonemeAligner
│       ├── transcribe_only(): WhisperX 전사
│       ├── align_from_transcription(): Wav2Vec2 강제 정렬
│       └── align_video(): 통합 음소 정렬
│
├── enhanced_mar_extractor.py
│   └── EnhancedMARExtractor
│       ├── extract_from_frames(): 프레임에서 MAR 추출
│       └── _calculate_mar(): MediaPipe 랜드마크 → MAR 계산
│
├── arcface_extractor.py
│   └── ArcFaceExtractor
│       └── extract_from_frames(): 512-dim 얼굴 임베딩 추출
│
├── korean_phoneme_config.py
│   └── KEEP_PHONEMES_KOREAN: 14개 핵심 음소 세트
│
└── jamo_to_mfa.py
    ├── MFA_TO_JAMO: MFA → 한글 자모 매핑 (200+ 엔트리)
    └── mfa_to_korean(): 음소 리스트 → 한글 문자열
```

---

## 8. Python 환경

### Conda 환경 활성화

```bash
# MMMS-BA 학습/전처리
conda activate deepfake_fixed

# PIA 전처리 (WhisperX 포함)
conda activate pia_test
```

### 주요 패키지

```
torch==2.0.1+cu118
whisperx==3.1.1
insightface==0.7.3
mediapipe==0.10.0
librosa==0.10.0
opencv-python==4.8.0
matplotlib==3.7.1
numpy==1.24.3
```

---

## 9. 트러블슈팅

### 전처리 문제

**Problem**: `ModuleNotFoundError: No module named 'numpy'`
- **Solution**: `conda activate deepfake_fixed` 또는 `conda activate pia_test`

**Problem**: 전처리가 느림
- **Solution**: `--workers 2` 권장 (GPU 병목), CPU 작업은 `--workers 6`

**Problem**: 메모리 부족
- **Solution**: `--workers 1`로 줄이기, batch 크기 감소

**Problem**: 전처리 중단 후 재시작
- **Solution**: 자동 체크포인트 복구 (checkpoint.json)

**Problem**: 새로 시작하고 싶음
- **Solution**: `--no-resume` 플래그 추가

### 학습 문제

**Problem**: `CUDA out of memory`
- **Solution**: `batch_size: 8` 또는 `4`로 감소

**Problem**: `DataLoader worker error` (Windows)
- **Solution**: `num_workers: 0` 설정

**Problem**: 학습이 느림
- **Solution**: `mixed_precision: true` 활성화

**Problem**: 모델이 개선되지 않음
- **Solution**:
  - 데이터 밸런스 확인
  - learning rate 조정 (0.0001~0.001)
  - dropout 조정

### 추론 문제

**Problem**: WhisperX 모델 로딩 실패
- **Solution**: `conda activate pia_test`, CUDA 버전 확인

**Problem**: 음소 정렬 실패
- **Solution**: 오디오 품질 확인, 최소 15초 이상 비디오 필요

**Problem**: ArcFace 얼굴 감지 실패
- **Solution**: 정면 얼굴이 포함된 프레임 필요

---

## 10. 성능 지표

### 데이터셋 크기

| Split | 샘플 수 | Real | Fake | 비율 |
|-------|---------|------|------|------|
| Train | ~871 | ~139 | ~732 | 16:84 |
| Val | ~179 | ~29 | ~150 | 16:84 |
| Test | ~181 | ~29 | ~152 | 16:84 |

### 학습 시간 (RTX 3060 Ti 기준)

| 항목 | 시간 |
|------|------|
| 1 epoch | ~20-25분 |
| 15 epochs | ~5-6시간 |
| 전처리 (전체) | ~16시간 |

### 목표 성능

| 지표 | 목표 |
|------|------|
| Accuracy | 85%+ |
| Precision | 80%+ |
| Recall | 80%+ |
| F1 Score | 80%+ |

---

## 11. 파일 체크리스트

### 핵심 파일

| 파일 | 역할 |
|------|------|
| `preprocess_full_dataset.py` | MMMS-BA 전처리 |
| `preprocess_parallel_optimized.py` | PIA 전처리 |
| `mobile_deepfake_detector/scripts/train.py` | 학습 스크립트 |
| `mobile_deepfake_detector/scripts/evaluate.py` | 평가 스크립트 |
| `mobile_deepfake_detector/src/xai/hybrid_pipeline.py` | 추론 파이프라인 |
| `mobile_deepfake_detector/configs/train_teacher_korean.yaml` | 학습 설정 |

### 모델 체크포인트

| 파일 | 위치 |
|------|------|
| MMMS-BA | `models/checkpoints/mmms-ba_fulldata_best.pth` |
| PIA | `F:/preprocessed_data_pia_optimized/checkpoints/best.pth` |

---

## References

- **MMMS-BA 논문**: "Contextual Cross-Modal Attention for Audio-Visual Deepfake Detection and Localization"
- **PIA 논문**: "Phoneme-aware and Identity-preserving Deepfake Detection"
- **데이터셋**: Korean Deepfake Dataset (003.딥페이크)
