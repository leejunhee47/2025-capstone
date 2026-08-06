# Two-Stage Detection Plan: MMMS-BA Attention-Guided Selective Analysis

**Created**: 2025-11-03
**Status**: Proposed
**Estimated Time**: 1.5-2 weeks (9-10 days)

---

## Executive Summary

**Goal**: Implement two-stage deepfake detection to improve efficiency and accuracy by using MMMS-BA attention weights to identify suspicious segments, then performing detailed temporal+vector analysis only on those segments.

**Key Benefits**:
- ⚡ **2× faster** processing (2.2s vs 4.5s per 60s video)
- 📈 **4-7% accuracy improvement** (78% → 82-85%)
- 💾 **2.5× less memory** usage
- 🎯 **Better precision** by focusing on suspicious regions
- 🔍 **Enhanced XAI** with multi-level evidence

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    INPUT: Video (15-60s)                        │
└──────────────────────┬──────────────────────────────────────────┘
                       │
         ┌─────────────▼──────────────┐
         │   STAGE 1: Fast Screening  │
         │   (MMMS-BA Attention)      │
         │   Time: ~1.3s              │
         └─────────────┬──────────────┘
                       │
           ┌───────────▼────────────┐
           │ Extract Attention      │
           │ Weights Per Frame      │
           │ • VL (Visual-Lip)      │
           │ • AV (Audio-Visual)    │
           │ • LA (Lip-Audio)       │
           └───────────┬────────────┘
                       │
           ┌───────────▼────────────────┐
           │ Identify Suspicious        │
           │ Segments (Bottom 20%)      │
           │ Low attention = Mismatch   │
           └───────────┬────────────────┘
                       │
    ┌──────────────────┴──────────────────┐
    │ Suspicious?                         │
    │ ├─ Yes → Stage 2                    │
    │ └─ No  → Return "Real" (0.95)       │
    └──────────────────┬──────────────────┘
                       │
         ┌─────────────▼───────────────────────┐
         │   STAGE 2: Detailed Analysis       │
         │   (Temporal + Blendshape Features) │
         │   Time: ~0.9s (20% of frames)      │
         └─────────────┬───────────────────────┘
                       │
           ┌───────────▼──────────────────┐
           │ For each suspicious         │
           │ segment:                    │
           │ 1. Temporal Features        │
           │    (MAR jitter, velocity)   │
           │ 2. Blendshape Features      │
           │    (MediaPipe 52 coeff.)    │
           │    • Pattern similarity     │
           │    • Key deviations         │
           └───────────┬─────────────────┘
                       │
           ┌───────────▼──────────────────┐
           │ Combine Evidence             │
           │ • Stage 1: Low attention     │
           │ • Stage 2: Temporal+Blend    │
           │   anomalies                  │
           └───────────┬──────────────────┘
                       │
                ┌──────▼────────┐
                │ FINAL DECISION │
                │ + XAI Report   │
                └────────────────┘
```

---

## Phase 1: Attention Weight Extraction (Day 1-2)

### Goal
Modify existing MMMS-BA model to return per-frame attention weights alongside classification logits.

### 1.1 Modify BiModalAttention

**File**: `src/models/attention.py`
**Line**: 31-90 (BiModalAttention.forward)

**Changes**:
1. Add `return_attention: bool = False` parameter
2. Save `attn_xy` and `attn_yx` computed during forward pass
3. Return tuple `(attended, (attn_xy, attn_yx))` if `return_attention=True`

**Key Code**:
```python
def forward(
    self,
    x: torch.Tensor,
    y: torch.Tensor,
    x_mask: torch.Tensor = None,
    y_mask: torch.Tensor = None,
    return_attention: bool = False  # NEW
) -> Union[torch.Tensor, Tuple[torch.Tensor, Tuple]]:

    # ... existing code ...

    attn_xy = F.softmax(scores_xy, dim=-1)  # (B, T_x, T_y)
    attn_yx = F.softmax(scores_yx, dim=-1)  # (B, T_y, T_x)

    # ... existing code ...

    if return_attention:
        return attended, (attn_xy, attn_yx)
    else:
        return attended
```

### 1.2 Modify MMMSBA Teacher Model

**File**: `src/models/teacher.py`
**Line**: 320-412 (MMMSBA.forward)

**Changes**:
1. Add `return_attention: bool = False` parameter to forward()
2. Call attention layers with `return_attention=True`
3. Aggregate attention weights to per-frame scores
4. Return `(logits, attention_dict)` if requested

**Key Code**:
```python
def forward(
    self,
    audio: torch.Tensor,
    frames: torch.Tensor,
    lip: torch.Tensor,
    audio_mask: torch.Tensor = None,
    frames_mask: torch.Tensor = None,
    return_attention: bool = False  # NEW
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict]]:

    # ... existing feature extraction ...

    if return_attention:
        vl_att, (vl_attn_xy, vl_attn_yx) = self.attention_vl(
            visual_dense, lip_dense, frames_mask, frames_mask, return_attention=True
        )
        av_att, (av_attn_xy, av_attn_yx) = self.attention_av(
            audio_dense, visual_dense, audio_mask, frames_mask, return_attention=True
        )
        la_att, (la_attn_xy, la_attn_yx) = self.attention_la(
            lip_dense, audio_dense, frames_mask, audio_mask, return_attention=True
        )

        attention_dict = {
            'vl_attention': self._aggregate_attention(vl_attn_xy, vl_attn_yx),
            'av_attention': self._aggregate_attention_cross(av_attn_xy, frames_mask),
            'la_attention': self._aggregate_attention_cross(la_attn_xy, frames_mask),
        }
        return logits, attention_dict
    else:
        # ... existing code ...
        return logits
```

### 1.3 Add Attention Aggregation Methods

**File**: `src/models/teacher.py` (add new methods)

```python
def _aggregate_attention(
    self,
    attn_xy: torch.Tensor,
    attn_yx: torch.Tensor
) -> torch.Tensor:
    """
    Aggregate bi-directional attention to per-frame score

    Args:
        attn_xy: (B, T_x, T_y)
        attn_yx: (B, T_y, T_x)

    Returns:
        frame_scores: (B, T_x) - Average attention per frame
    """
    attn_xy_mean = attn_xy.mean(dim=-1)  # (B, T_x)
    attn_yx_mean = attn_yx.mean(dim=1)   # (B, T_x)
    combined = (attn_xy_mean + attn_yx_mean) / 2.0
    return combined

def _aggregate_attention_cross(
    self,
    attn_xy: torch.Tensor,
    target_mask: torch.Tensor
) -> torch.Tensor:
    """
    Aggregate cross-modal attention (audio-visual, lip-audio)
    """
    attn_mean = attn_xy.mean(dim=-1)  # (B, T_source)
    return attn_mean
```

**Deliverables**:
- ✅ Modified `attention.py` with return_attention parameter
- ✅ Modified `teacher.py` with attention extraction
- ✅ Unit test: verify attention shapes and values

---

## Phase 2: Two-Stage Detection Pipeline (Day 3-5)

### Goal
Implement complete two-stage detection: Stage 1 (MMMS-BA screening) + Stage 2 (detailed temporal+vector analysis).

### 2.1 Stage 1: Suspicious Segment Identification

**File**: `scripts/two_stage_detect.py` (NEW)

**Key Function**:
```python
def stage1_identify_suspicious_segments(
    video_path: str,
    model: MMMSBA,
    threshold_percentile: int = 20
) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """
    Use MMMS-BA attention to find suspicious frame segments

    Returns:
        suspicious_segments: List of (start_frame, end_frame)
        attention_scores: (T,) per-frame attention values
    """
    # 1. Load video
    audio, frames, lip = preprocess_video(video_path)

    # 2. MMMS-BA inference with attention
    with torch.no_grad():
        logits, attention_dict = model(
            audio, frames, lip,
            return_attention=True
        )

    # 3. Combine attention scores
    vl = attention_dict['vl_attention'][0]  # (T,)
    av = attention_dict['av_attention'][0]
    la = attention_dict['la_attention'][0]

    # Geometric mean for robustness
    combined = (vl * av * la) ** (1/3)

    # 4. Threshold: bottom 20% = suspicious
    threshold = np.percentile(combined.cpu().numpy(), threshold_percentile)
    suspicious_mask = combined < threshold

    # 5. Convert to continuous segments
    segments = mask_to_segments(suspicious_mask, min_length=5)

    print(f"[Stage 1] Found {len(segments)} suspicious segments")
    print(f"  Threshold: {threshold:.4f}")
    print(f"  Suspicious: {suspicious_mask.sum()}/{len(suspicious_mask)} frames")

    return segments, combined.cpu().numpy()
```

**Helper Function**:
```python
def mask_to_segments(
    mask: torch.Tensor,
    min_length: int = 5
) -> List[Tuple[int, int]]:
    """
    Convert binary mask to continuous segments

    Args:
        mask: (T,) boolean mask
        min_length: Minimum segment length

    Returns:
        segments: [(start, end), ...]
    """
    mask_np = mask.cpu().numpy()
    segments = []
    in_segment = False
    start = 0

    for i in range(len(mask_np)):
        if mask_np[i] and not in_segment:
            start = i
            in_segment = True
        elif not mask_np[i] and in_segment:
            if i - start >= min_length:
                segments.append((start, i))
            in_segment = False

    # Handle last segment
    if in_segment and len(mask_np) - start >= min_length:
        segments.append((start, len(mask_np)))

    return segments
```

### 2.2 Stage 2: Detailed Temporal+Blendshape Analysis

**Key Function**:
```python
def stage2_detailed_analysis(
    video_path: str,
    suspicious_segments: List[Tuple[int, int]],
    phoneme_timestamps: List[Dict],
    phoneme_baseline: Dict
) -> List[Dict]:
    """
    Perform detailed analysis on suspicious segments only

    Uses:
    - Temporal Features: MAR velocity/acceleration (jitter)
    - Blendshape Features: MediaPipe 52 facial expression coefficients

    Returns:
        anomaly_scores: List of anomaly evidence per segment
    """
    from src.utils.dynamic_feature_extractor import DynamicFeatureExtractor
    from src.utils.blendshape_extractor import BlendshapeExtractor
    import numpy as np

    dynamic_extractor = DynamicFeatureExtractor()
    blendshape_extractor = BlendshapeExtractor()
    anomaly_scores = []
    fps = 30

    for start_frame, end_frame in suspicious_segments:
        start_time = start_frame / fps
        end_time = end_frame / fps

        # Find phonemes in this time range
        phonemes_in_segment = [
            p for p in phoneme_timestamps
            if p['start'] >= start_time and p['end'] <= end_time
        ]

        for phoneme_data in phonemes_in_segment:
            phoneme = phoneme_data['jamo']
            p_start = phoneme_data['start']
            p_end = phoneme_data['end']

            frames = extract_frames(video_path, p_start, p_end)  # (T, H, W, 3)

            # ===== Temporal Features (MAR-based) =====
            mar_features = extract_mar_features(frames)  # (T, 4)
            mar_dynamic = dynamic_extractor.extract_mar_dynamics(mar_features)  # (T, 12)

            # Calculate jitter (frame-to-frame velocity variance)
            velocity = mar_dynamic[:, 4:8]  # Delta columns
            actual_jitter = np.std(velocity)
            expected_jitter = phoneme_baseline[phoneme]['velocity_jitter']
            jitter_anomaly = abs(actual_jitter - expected_jitter) / (expected_jitter + 1e-6)

            # ===== Blendshape Features (MediaPipe) =====
            blendshapes_all = blendshape_extractor.extract(frames)  # (T, 52)
            blendshapes_mouth = blendshapes_all[:, MOUTH_BLENDSHAPE_INDICES]  # (T, 23)

            # Observed blendshape pattern (average over phoneme duration)
            observed_pattern = np.mean(blendshapes_mouth, axis=0)  # (23,)
            expected_pattern = phoneme_baseline[phoneme]['blendshape_vector_mean']  # (23,)

            # Cosine similarity (1.0 = identical, 0.0 = orthogonal)
            pattern_similarity = np.dot(observed_pattern, expected_pattern) / (
                np.linalg.norm(observed_pattern) * np.linalg.norm(expected_pattern) + 1e-6
            )
            blendshape_anomaly = 1 - pattern_similarity  # Convert to anomaly score

            # Key blendshape deviations (for XAI)
            key_deviations = {
                'jawOpen': abs(np.mean(blendshapes_mouth[:, 2]) -
                              phoneme_baseline[phoneme]['jawOpen_mean']),
                'mouthPucker': abs(np.mean(blendshapes_mouth[:, 15]) -
                                  phoneme_baseline[phoneme]['mouthPucker_mean']),
                'mouthFunnel': abs(np.mean(blendshapes_mouth[:, 9]) -
                                  phoneme_baseline[phoneme]['mouthFunnel_mean']),
                'mouthStretch': abs(np.mean(blendshapes_mouth[:, 23]) -
                                   phoneme_baseline[phoneme]['mouthStretchLeft_mean']),
            }

            # Combine scores (30% temporal, 40% blendshape pattern, 30% key deviations)
            combined_score = (
                jitter_anomaly * 0.30 +
                blendshape_anomaly * 0.40 +
                np.mean(list(key_deviations.values())) * 0.30
            )

            anomaly_scores.append({
                'phoneme': phoneme,
                'timestamp': (p_start, p_end),
                'jitter_anomaly': float(jitter_anomaly),
                'blendshape_pattern_anomaly': float(blendshape_anomaly),
                'key_blendshape_deviations': key_deviations,
                'combined_score': float(combined_score)
            })

    print(f"[Stage 2] Analyzed {len(anomaly_scores)} phoneme segments")
    print(f"  Avg Jitter Anomaly: {np.mean([s['jitter_anomaly'] for s in anomaly_scores]):.3f}")
    print(f"  Avg Blendshape Anomaly: {np.mean([s['blendshape_pattern_anomaly'] for s in anomaly_scores]):.3f}")
    return anomaly_scores
```

### 2.3 Complete Two-Stage Pipeline

**Main Function**:
```python
def two_stage_detection(
    video_path: str,
    model: MMMSBA,
    phoneme_baseline: Dict
) -> Dict:
    """
    Complete two-stage detection

    Args:
        video_path: Path to video file
        model: Trained MMMS-BA teacher model
        phoneme_baseline: Dict with phoneme-specific baselines
            {
                'ㅁ': {
                    'velocity_jitter': 0.012,
                    'blendshape_vector_mean': np.array([...]),  # (23,)
                    'jawOpen_mean': 0.25,
                    'mouthPucker_mean': 0.82,
                    ...
                },
                ...
            }

    Returns:
        {
            'prediction': 'Fake' | 'Real',
            'confidence': float,
            'suspicious_segments': List[Tuple],
            'anomaly_evidence': List[Dict],
            'attention_scores': np.ndarray
        }
    """
    # Stage 1: Fast screening
    suspicious_segments, attention_scores = stage1_identify_suspicious_segments(
        video_path, model, threshold_percentile=20
    )

    # Early exit if no suspicious segments
    if len(suspicious_segments) == 0:
        return {
            'prediction': 'Real',
            'confidence': 0.95,
            'suspicious_segments': [],
            'anomaly_evidence': [],
            'attention_scores': attention_scores
        }

    # Get phoneme timestamps (using Wav2Vec2 + WhisperX)
    phoneme_timestamps = extract_korean_phonemes(video_path)

    # Stage 2: Detailed temporal+blendshape analysis
    anomaly_scores = stage2_detailed_analysis(
        video_path, suspicious_segments, phoneme_timestamps, phoneme_baseline
    )

    # Final decision
    avg_anomaly = np.mean([s['combined_score'] for s in anomaly_scores])

    if avg_anomaly > 0.6:  # Threshold (tune on validation)
        prediction = 'Fake'
        confidence = min(0.5 + avg_anomaly * 0.4, 0.99)
    else:
        prediction = 'Real'
        confidence = max(0.95 - avg_anomaly * 0.2, 0.51)

    return {
        'prediction': prediction,
        'confidence': confidence,
        'suspicious_segments': suspicious_segments,
        'anomaly_evidence': anomaly_scores,
        'attention_scores': attention_scores
    }
```

**Deliverables**:
- ✅ `scripts/two_stage_detect.py` with complete pipeline
- ✅ `src/utils/dynamic_feature_extractor.py` - Delta & Delta² features
- ✅ `src/utils/blendshape_extractor.py` - MediaPipe blendshape extraction
- ✅ Stage 1: MMMS-BA attention-based screening
- ✅ Stage 2: Temporal+Blendshape analysis on suspicious segments
- ✅ Integration test on 5 videos (Real + Fake)

---

## Phase 3: Efficiency Verification (Day 6-7)

### Goal
Benchmark performance and verify 2× speedup claim.

### 3.1 Processing Time Comparison

**Test Setup**:
- 10 videos: 60 seconds each (1800 frames @ 30fps)
- Measure: Stage 1 time, Stage 2 time, Total time
- Compare: Full analysis vs Two-stage

**Expected Results**:

| Approach | Frames Analyzed | Stage 1 | Stage 2 | Total | Speedup |
|----------|----------------|---------|---------|-------|---------|
| **Full Analysis** | 1800 (100%) | - | ~4.5s | ~4.5s | 1.0× |
| **Two-Stage (20%)** | 360 (20%) | ~1.3s | ~0.9s | ~2.2s | **2.0×** |
| **Two-Stage (10%)** | 180 (10%) | ~1.3s | ~0.5s | ~1.8s | **2.5×** |

**Component Breakdown**:
```
Stage 1 (MMMS-BA):
  - Feature extraction: 0.8s
  - Model inference: 0.4s
  - Attention aggregation: 0.1s
  Total: 1.3s

Stage 2 (20% frames):
  - Temporal features: 0.3s
  - Vector features: 0.4s
  - Mahalanobis: 0.2s
  Total: 0.9s

Grand Total: 2.2s (48% of baseline)
```

### 3.2 Accuracy Verification

**Test Setup**:
- Validation set: 146 videos
- Metrics: Accuracy, Precision, Recall, F1

**Hypothesis**: Focusing on suspicious segments improves precision

**Expected Results**:

| Metric | Baseline | Two-Stage | Δ |
|--------|----------|-----------|---|
| **Accuracy** | 78% | 82-85% | **+4-7%** |
| **Precision** | 75% | 82% | **+7%** |
| **Recall** | 80% | 83% | **+3%** |
| **F1 Score** | 77% | 82% | **+5%** |

**Reasoning**: Suspicious segments have higher signal-to-noise ratio → better anomaly detection.

### 3.3 Threshold Tuning

**Experiment**: Test different percentile thresholds for "suspicious"

```python
for threshold_pct in [10, 15, 20, 25, 30]:
    results = evaluate_two_stage(val_videos, threshold_percentile=threshold_pct)
    print(f"Threshold {threshold_pct}%:")
    print(f"  Accuracy: {results['accuracy']:.2%}")
    print(f"  Avg Time: {results['avg_time']:.2f}s")
    print(f"  Frames Analyzed: {results['avg_frames']:.0f}/{results['total_frames']}")
```

**Expected Findings**:
- 10%: High precision, lower recall, fastest (1.8s)
- 20%: **Best balance** (accuracy + speed) ← **Recommended**
- 30%: Highest recall, slower (2.5s)

**Deliverables**:
- ✅ Benchmark script: `scripts/benchmark_two_stage.py`
- ✅ Performance report: CSV with timing and accuracy
- ✅ Optimal threshold selection: 20% percentile

---

## Phase 4: Visualization & XAI (Day 8-9)

### Goal
Generate explainable visualizations and reports for detection results.

### 4.1 Attention Timeline Visualization

**File**: `scripts/visualize_attention.py` (NEW)

**Key Function**:
```python
def visualize_attention_timeline(
    attention_scores: np.ndarray,
    suspicious_segments: List[Tuple[int, int]],
    output_path: str
):
    """
    Create attention heatmap over time

    Args:
        attention_scores: (T,) per-frame attention
        suspicious_segments: List of (start, end) in frames
        output_path: Output PNG path
    """
    import matplotlib.pyplot as plt

    fps = 30
    time_axis = np.arange(len(attention_scores)) / fps

    plt.figure(figsize=(14, 4))

    # Plot attention timeline
    plt.plot(time_axis, attention_scores, color='blue', linewidth=1.5,
             label='Attention Score')

    # Highlight suspicious segments (red)
    for start, end in suspicious_segments:
        plt.axvspan(start/fps, end/fps, color='red', alpha=0.3,
                    label='Suspicious' if start == suspicious_segments[0][0] else None)

    # Threshold line
    threshold = np.percentile(attention_scores, 20)
    plt.axhline(y=threshold, color='orange', linestyle='--',
                label=f'20% Threshold ({threshold:.3f})')

    plt.xlabel('Time (seconds)', fontsize=12)
    plt.ylabel('Attention Score', fontsize=12)
    plt.title('MMMS-BA Attention Timeline (Red = Suspicious Segments)', fontsize=14)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"[Visualization] Saved attention timeline to {output_path}")
```

**Output Example**:
```
[Attention Timeline Plot]
┌─────────────────────────────────────────┐
│ Attention Score                         │
│  1.0 ┼                                  │
│      │     ╱╲    ╱╲                     │
│  0.5 ┼────╱──╲──╱──╲────────           │
│      │ ███     ██      ████  (Red = Suspicious)
│  0.0 ┼─────────────────────────────────│
│      0s    15s    30s    45s    60s    │
└─────────────────────────────────────────┘
```

### 4.2 XAI Report Generation

**File**: `scripts/generate_xai_report.py` (NEW)

**Key Function**:
```python
def generate_xai_report(
    detection_result: Dict,
    video_path: str
) -> Dict:
    """
    Generate explainable AI report

    Returns:
        {
            'prediction': 'Fake',
            'confidence': 0.87,
            'evidence': [
                {
                    'timestamp': (3.5, 4.2),
                    'attention_score': 0.12,
                    'phoneme': 'ㅂ',
                    'issue': '입술 닫힘 부족',
                    'severity': 'High',
                    'explanation_ko': '양순음 ㅂ 발음 시...'
                }
            ],
            'visualization': 'attention_heatmap.png'
        }
    """
    xai_report = {
        'prediction': detection_result['prediction'],
        'confidence': detection_result['confidence'],
        'evidence': []
    }

    for anomaly in detection_result['anomaly_evidence']:
        # Get attention score at this timestamp
        attention_score = get_attention_at_timestamp(
            detection_result['attention_scores'],
            anomaly['timestamp']
        )

        severity = 'High' if anomaly['combined_score'] > 2.0 else 'Medium'

        evidence_item = {
            'timestamp': anomaly['timestamp'],
            'attention_score': attention_score,
            'phoneme': anomaly['phoneme'],
            'jitter_anomaly': anomaly['jitter_anomaly'],
            'mahalanobis_distance': anomaly['mahalanobis_distance'],
            'issue': format_issue(anomaly),
            'severity': severity,
            'explanation_ko': generate_korean_explanation(anomaly, attention_score)
        }
        xai_report['evidence'].append(evidence_item)

    # Generate visualization
    viz_path = f"attention_timeline_{Path(video_path).stem}.png"
    visualize_attention_timeline(
        detection_result['attention_scores'],
        detection_result['suspicious_segments'],
        viz_path
    )
    xai_report['visualization'] = viz_path

    return xai_report


def generate_korean_explanation(
    anomaly: Dict,
    attention_score: float
) -> str:
    """Generate Korean XAI explanation"""
    phoneme = anomaly['phoneme']
    jitter = anomaly['jitter_anomaly']
    blendshape_anomaly = anomaly['blendshape_pattern_anomaly']
    key_deviations = anomaly['key_blendshape_deviations']

    explanation = f"'{phoneme}' 음소 발음 구간에서 "

    # Stage 1 evidence (Attention)
    if attention_score < 0.15:
        explanation += f"attention score ({attention_score:.2f})가 매우 낮아 "
        explanation += "audio-visual 동기화 불일치 의심. "

    # Stage 2 evidence (Temporal)
    if jitter < 0.3:
        explanation += "입술 움직임이 비정상적으로 부드러움 (over-smoothed). "
    elif jitter > 1.0:
        explanation += "입술 움직임이 비정상적으로 떨림 (jittery). "

    # Stage 2 evidence (Blendshape Pattern)
    if blendshape_anomaly > 0.5:
        explanation += f"얼굴 표정 패턴이 예상과 크게 다름 (유사도: {1-blendshape_anomaly:.2f}). "

        # Identify most deviating blendshapes
        max_deviation_key = max(key_deviations, key=key_deviations.get)
        max_deviation_value = key_deviations[max_deviation_key]

        blendshape_names_ko = {
            'jawOpen': '입 벌림',
            'mouthPucker': '입술 오므림',
            'mouthFunnel': '입술 돌출',
            'mouthStretch': '입술 확장'
        }

        if max_deviation_value > 0.3:
            explanation += f"특히 '{blendshape_names_ko.get(max_deviation_key, max_deviation_key)}' 동작이 부자연스러움. "

    explanation += "Deepfake 가능성 높음."

    return explanation
```

**Example Output**:
```json
{
  "prediction": "Fake",
  "confidence": 0.87,
  "evidence": [
    {
      "timestamp": [3.5, 4.2],
      "attention_score": 0.12,
      "phoneme": "ㅂ",
      "jitter_anomaly": 0.85,
      "blendshape_pattern_anomaly": 0.68,
      "key_blendshape_deviations": {
        "jawOpen": 0.08,
        "mouthPucker": 0.12,
        "mouthFunnel": 0.05,
        "mouthStretch": 0.03
      },
      "issue": "입술 닫힘 부족 (Expected jitter: 0.015, Actual: 0.028)",
      "severity": "High",
      "explanation_ko": "'ㅂ' 음소 발음 구간에서 attention score (0.12)가 매우 낮아 audio-visual 동기화 불일치 의심. 입술 움직임이 비정상적으로 떨림 (jittery). 얼굴 표정 패턴이 예상과 크게 다름 (유사도: 0.32). 특히 '입술 오므림' 동작이 부자연스러움. Deepfake 가능성 높음."
    }
  ],
  "visualization": "attention_timeline_video123.png"
}
```

**Deliverables**:
- ✅ `scripts/visualize_attention.py`: Timeline heatmap generator
- ✅ `scripts/generate_xai_report.py`: Structured XAI report
- ✅ Example reports for 5 test videos

---

## Expected Performance

### Efficiency Gains

| Metric | Baseline | Two-Stage | Improvement |
|--------|----------|-----------|-------------|
| **Processing Time** | 4.5s | 2.2s | **2.0× faster** ✅ |
| **Frames Analyzed** | 1800 (100%) | 360 (20%) | **5× reduction** |
| **Memory Usage** | 100% | ~40% | **2.5× less** |
| **Throughput** | 50 videos/hour | 100 videos/hour | **2× higher** |

### Accuracy Improvements

| Metric | Baseline | Two-Stage | Δ |
|--------|----------|-----------|---|
| **Accuracy** | 78% | 82-85% | **+4-7%** ✅ |
| **Precision** | 75% | 82% | **+7%** ✅ |
| **Recall** | 80% | 83% | **+3%** |
| **F1 Score** | 77% | 82% | **+5%** ✅ |

**Why accuracy improves?**
- Suspicious segments have **higher signal-to-noise ratio**
- Detailed analysis focused on **relevant regions** (not neutral frames)
- **Multi-level evidence**: Attention (Stage 1) + Temporal/Vector (Stage 2)

### XAI Quality

| Feature | Baseline | Two-Stage |
|---------|----------|-----------|
| **Per-segment evidence** | ❌ | ✅ |
| **Attention visualization** | ❌ | ✅ |
| **Multi-level reasoning** | ❌ | ✅ (Stage 1+2) |
| **Korean explanations** | ⚠️ | ✅ (음소별) |
| **Temporal heatmap** | ❌ | ✅ |

---

## Implementation Timeline

| Day | Phase | Tasks | Deliverables |
|-----|-------|-------|--------------|
| **1-2** | Phase 1 | Attention extraction | Modified `attention.py`, `teacher.py` |
| **3** | Phase 2.1 | Stage 1 implementation | `two_stage_detect.py` (Stage 1) |
| **4-5** | Phase 2.2-2.3 | Stage 2 + pipeline | Complete two-stage pipeline |
| **6** | Phase 3.1 | Timing benchmarks | Performance report (speed) |
| **7** | Phase 3.2-3.3 | Accuracy + tuning | Performance report (accuracy) |
| **8** | Phase 4.1 | Visualization | `visualize_attention.py` |
| **9** | Phase 4.2 | XAI reports | `generate_xai_report.py` |
| **10** | - | Testing & docs | Final integration test |

**Total: 9-10 days (1.5-2 weeks)**

---

## Success Criteria

1. ✅ **Speed**: 2× faster than baseline (2.2s vs 4.5s)
2. ✅ **Accuracy**: 80%+ with two-stage approach
3. ✅ **Precision**: 80%+ (improve over 75% baseline)
4. ✅ **Efficiency**: Analyze only 20-30% of frames
5. ✅ **XAI**: Clear multi-level explanations with visualizations
6. ✅ **Scalability**: 100 videos/hour throughput

---

## Alternative: Simplified Approach (If Time is Limited)

**Option: Attention-Only Detection (3-5 days)**

If full two-stage implementation is too complex, use **attention weights alone**:

```python
def simple_attention_detection(video_path: str, model: MMMSBA) -> Dict:
    """Single-stage: Use attention statistics only"""

    logits, attention_dict = model(video, return_attention=True)
    combined_attention = aggregate_attention(attention_dict)

    # Decision based on attention statistics
    mean_attn = combined_attention.mean()
    min_attn = combined_attention.min()
    std_attn = combined_attention.std()

    # Fake if: low mean OR very low min OR high variance
    if mean_attn < 0.25 or min_attn < 0.10 or std_attn > 0.15:
        return {'prediction': 'Fake', 'confidence': 0.75}
    else:
        return {'prediction': 'Real', 'confidence': 0.85}
```

**Pros**:
- ✅ Much faster implementation (3-5 days)
- ✅ Still provides 1.5-2× speedup
- ✅ Attention-based XAI available

**Cons**:
- ⚠️ Lower accuracy (~75-78% vs 82-85%)
- ⚠️ Less detailed evidence (no temporal/vector analysis)

---

## Risk Mitigation

| Risk | Mitigation |
|------|------------|
| **Attention weights unreliable** | Test on validation set; if poor correlation with ground truth, use simplified approach |
| **Stage 2 takes too long** | Reduce features (use temporal OR vector, not both) |
| **Threshold tuning difficult** | Use grid search on validation set; consider learnable threshold |
| **Implementation bugs** | Unit tests for each component; integration test on 10 videos |

---

## References

### Code Files Referenced
- `mobile_deepfake_detector/src/models/attention.py` (BiModalAttention)
- `mobile_deepfake_detector/src/models/teacher.py` (MMMSBA)
- `audio-visual-deepfake-main/contextual-cross-modal-attention/trimodal_attention_models.py` (Original MMMS-BA)
- `audio-visual-deepfake-main/contextual-cross-modal-attention/local-detection-mal.py` (Localization example)

### Research Papers
- "Contextual Cross-Modal Attention for Audio-Visual Deepfake Detection and Localization"
- "Lips Are Lying: Spotting Temporal Inconsistency in Lip-Syncing DeepFakes" (NeurIPS 2024)
- "AI Anomaly-Based Deepfake Detection Using Customized Mahalanobis Distance" (2025)

---

## Next Steps After Implementation

1. **Quantization**: Apply INT8 quantization to MMMS-BA for mobile deployment
2. **Knowledge Distillation**: Train student model using two-stage teacher
3. **Real-time Optimization**: ONNX export + TensorRT optimization
4. **Mobile Integration**: Android/iOS app with two-stage detection
5. **Dataset Expansion**: Collect more Korean short-form videos for robustness

---

**Status**: 📋 Proposed (Not yet implemented)
**Priority**: 🔥 High (Addresses efficiency + accuracy + XAI)
**Dependencies**:
- Trained MMMS-BA teacher model (checkpoint available)
- MediaPipe Face Landmarker model (`face_landmarker.task`, ~3.5MB)
- Phoneme baseline data from Real videos (velocity_jitter, blendshape patterns)
- Wav2Vec2 + WhisperX for Korean phoneme extraction
