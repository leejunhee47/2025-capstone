# XAI (Explainable AI) Implementation Plan

## Goal

Attention 기반 의심 구간 탐지 + Baseline 기반 정량적 음성학적 설명 시스템 구축

## Architecture Overview

```
Test Video
  ↓
[1] MMMSBA Teacher Model (Attention 추출)
  ↓
[2] Attention-based Localizer (의심 구간 탐지)
  ↓
[3] Phoneme Alignment (Wav2Vec2 Korean)
  ↓
[4] BlendShape Extraction (MediaPipe)
  ↓
[5] Phoneme Explainer (Baseline 비교)
  ↓
"'ㅏ' 발음 시 jawOpen=0.11, baseline(0.42)보다 낮음. 입을 크게 벌리지 않음"
```

---

## Phase 1: Modify Teacher Model for Attention Extraction

**Goal**: MMMSBA.forward()에서 attention weights 반환 기능 추가

### Files to Modify:

1. **`mobile_deepfake_detector/src/models/teacher.py`**
   - `MMMSBA.forward()` 메서드 수정
   - `return_attention=False` 파라미터 추가
   - Attention 딕셔너리 구조:
     ```python
     {
       'audio_visual': (T, H, W),  # Audio-Visual attention
       'audio_lip': (T, H, W),     # Audio-Lip attention
       'visual_lip': (T, H, W)     # Visual-Lip attention
     }
     ```
   - 기존 classification head는 유지

### Expected Output:

```python
# Before
outputs = model(frames, audio, lip)  # (batch, 2)

# After
outputs, attention = model(frames, audio, lip, return_attention=True)
# outputs: (batch, 2), attention: dict with 3 keys
```

---

## Phase 2: Create Attention-based Localizer

**Goal**: Attention weights로 suspicious 구간 탐지

### Files to Create:

1. **`mobile_deepfake_detector/src/xai/attention_localizer.py`**
   - `AttentionBasedLocalizer` 클래스
   - Methods:
     - `extract_attention_weights(video_features)`: 모델에서 attention 추출
     - `find_suspicious_segments(attention, threshold=0.7)`: 높은 attention 구간 탐지
     - `aggregate_attention(attn_dict)`: 3개 attention 평균/최대값 계산

### Core Logic:

```python
# Aggregate 3 attention streams
combined = (attn_av + attn_al + attn_vl) / 3  # (T,)

# Find frames above threshold
suspicious_frames = np.where(combined > 0.7)[0]

# Group consecutive frames
segments = group_consecutive(suspicious_frames, min_duration=0.5s)
# Output: [(start, end, avg_attention), ...]
```

---

## Phase 3: Create Phoneme-BlendShape Explainer

**Goal**: Baseline과 비교하여 정량적 설명 생성

### Files to Create:

1. **`mobile_deepfake_detector/src/xai/phoneme_explainer.py`**
   - `PhonemeBlendShapeExplainer` 클래스
   - Methods:
     - `__init__(baseline_path)`: 기존 baseline JSON 로드
     - `explain_segment(segment, phonemes, blendshapes)`: 단일 구간 설명
     - `generate_report(video_path, segments, phonemes, blendshapes)`: 전체 리포트

### Core Logic:

```python
# 1. Suspicious 구간의 음소 찾기
phonemes_in_segment = filter_phonemes(segment['start'], segment['end'])

# 2. 각 음소의 BlendShape 값 추출
for phoneme in phonemes_in_segment:
    jawOpen = extract_jawOpen(blendshapes, phoneme['start'], phoneme['end'])

    # 3. Baseline과 비교
    baseline = self.baseline[phoneme['text']]['jawOpen']
    if jawOpen < baseline['p5']:
        # 설명 생성
        explanation = f"'{phoneme}' 발음 시 jawOpen={jawOpen:.2f}로 baseline({baseline['median']:.2f})보다 낮습니다. 입을 크게 벌리지 않았습니다."
```

### Input:

- **Baseline**: `results/blendshape_baseline_train/real_phoneme_blendshape_baseline.json` (이미 존재)
- **Phoneme segments**: Wav2Vec2KoreanPhonemeAligner 결과
- **BlendShape values**: BlendShapeExtractor 결과

### Output Example:

```json
{
  "suspicious_segments": [
    {
      "time_range": "12.34s ~ 12.67s",
      "attention_score": 0.852,
      "phonetic_anomalies": [
        {
          "phoneme": "ㅏ",
          "time": "12.40s ~ 12.55s",
          "jawOpen": 0.11,
          "baseline": 0.42,
          "range": "[0.35, 0.78]",
          "description": "'ㅏ' 발음 시 jawOpen이 0.11로 baseline(0.42)보다 낮습니다. 입을 크게 벌리지 않았습니다."
        }
      ]
    }
  ]
}
```

---

## Phase 4: Create End-to-End Test Script

**Goal**: 전체 파이프라인 통합 및 테스트

### Files to Create:

1. **`mobile_deepfake_detector/scripts/test_xai_localization.py`**
   - 단일 비디오 입력
   - Attention 추출 → 구간 탐지 → 음소 정렬 → BlendShape 추출 → 설명 생성
   - 콘솔 출력 + JSON 저장

### Expected Usage:

```bash
python scripts/test_xai_localization.py \
    --video preprocessed_data_real/test/TL_123_fake.npz \
    --checkpoint models/checkpoints/best.pth \
    --baseline results/blendshape_baseline_train/real_phoneme_blendshape_baseline.json \
    --output xai_reports/TL_123_report.json
```

### Expected Console Output:

```
============================================================
XAI Deepfake Detection Report
============================================================

📍 구간: 12.34s ~ 12.67s
🎯 Attention Score: 0.852

  ❌ 'ㅏ' 발음 시 jawOpen이 0.11로 baseline(0.42)보다 낮습니다. 입을 크게 벌리지 않았습니다.
     - 측정값: 0.110
     - Baseline: 0.420
     - 정상 범위: [0.35, 0.78]

📍 구간: 18.90s ~ 19.15s
🎯 Attention Score: 0.783

  ❌ 'ㅁ' 발음 시 jawOpen이 0.28로 baseline(0.05)보다 높습니다. 입을 과도하게 벌렸습니다.
     - 측정값: 0.280
     - Baseline: 0.050
     - 정상 범위: [0.01, 0.12]
```

---

## Phase 5 (Optional): Visualization

**Goal**: 시각화 도구 추가

### Files to Create:

1. **`mobile_deepfake_detector/src/xai/visualizer.py`**
   - Attention heatmap overlay on video frames
   - BlendShape time-series plot with baseline bands
   - Phoneme-aligned timeline

---

## Implementation Order (Recommended)

### Week 1: Core Functionality

1. **Day 1-2**: Phase 1 - Modify teacher.py for attention extraction
2. **Day 3**: Phase 2 - Create AttentionBasedLocalizer
3. **Day 4-5**: Phase 3 - Create PhonemeBlendShapeExplainer

### Week 2: Integration & Testing

4. **Day 1-2**: Phase 4 - Create test_xai_localization.py
5. **Day 3-4**: Test on multiple videos, debug edge cases
6. **Day 5**: Phase 5 (Optional) - Visualization

---

## Key Dependencies (Already Installed)

✅ PyTorch, MediaPipe, transformers, librosa, soundfile, ffmpeg
✅ Baseline data already collected
✅ BlendShapeExtractor already implemented
✅ Wav2Vec2KoreanPhonemeAligner already implemented
✅ BiModalAttention already supports `return_attention=True`

---

## Success Criteria

- [ ] MMMSBA returns attention weights without errors
- [ ] AttentionBasedLocalizer identifies 2-5 suspicious segments per fake video
- [ ] PhonemeExplainer generates Korean explanations matching template
- [ ] Test script runs end-to-end on test split videos
- [ ] JSON report follows specified format
- [ ] Console output is user-friendly with emojis and formatting
