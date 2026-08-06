# Hybrid Deepfake Detector Implementation Plan

## Overview

**Objective**: Build an explainable Korean deepfake detection system that provides phoneme-level explanations by combining MMMS-BA's bi-modal attention with statistical MAR thresholds.

**Key Innovation**: Use MMMS-BA as a global filter to identify suspicious regions, then apply phoneme-level MAR checking only in those regions for maximum efficiency and explainability.

## Architecture

```
Input: Korean Short-Form Video (15-60s)
  ↓
[Step 1] MMMS-BA Bi-Modal Attention
  → Global audio-visual sync analysis
  → Output: attention_weights [T, 1]
  ↓
[Step 2] Suspicious Region Detection
  → Filter: attention < 0.5 threshold
  → Output: suspicious_frames = [23, 45, 67, ...]
  ↓
[Step 3] Wav2Vec2 Phoneme Extraction (Only in suspicious regions)
  → Extract phonemes at suspicious timestamps
  → Output: phonemes with 20ms precision
  ↓
[Step 4] Statistical MAR Threshold Check
  → Check actual MAR vs expected range per phoneme
  → Output: Detailed anomaly list with explanations
  ↓
Final Output: {
  "result": "fake",
  "confidence": 0.94,
  "anomalies": [
    {
      "time": 2.543,
      "phoneme": "ㅏ",
      "description": "'ㅏ' 발음 시 입을 크게 벌려야 하나 거의 닫혀있음",
      "mar_actual": 0.08,
      "mar_expected": "0.12-0.28",
      "mmms_ba_attention": 0.35,
      "severity": "critical"
    }
  ]
}
```

## Expected Performance

| Metric | Target | Rationale |
|--------|--------|-----------|
| **Accuracy** | 96.5% | MMMS-BA (94%) + MAR synergy (+2.5%) |
| **Inference Time** | 65ms | Only checks suspicious regions, not all 419 phonemes |
| **Explainability** | ⭐⭐⭐⭐⭐ | Phoneme-level explanations with timestamps |
| **Development Time** | 1.5 weeks | Leverages existing MMMS-BA + Wav2Vec2 |

### Comparison to Alternatives

| Approach | Accuracy | Dev Time | Inference | XAI |
|----------|----------|----------|-----------|-----|
| Statistical+Multi-Feature | 85-88% | 1 week | 20ms | ⭐⭐⭐⭐ |
| 5-Stage Advanced | 90-94% | 4-6 weeks | 70-100ms | ⭐⭐ |
| **Hybrid (chosen)** | **96.5%** | **1.5 weeks** | **65ms** | **⭐⭐⭐⭐⭐** |

## Implementation Timeline

### Week 1: Statistical MAR Thresholds (Days 1-4)

#### Day 1-2: Large-Scale MAR Collection
**File**: `mobile_deepfake_detector/collect_korean_mar_baseline_v2.py`

**Tasks**:
1. Extend existing `collect_korean_mar_baseline.py` to process 500 real videos
2. Use existing infrastructure:
   - `Wav2Vec2KoreanPhonemeAligner` for phoneme extraction
   - `MARExtractor` for MAR timeline
3. Aggregate phoneme-MAR pairs into distributions

**Command**:
```bash
cd mobile_deepfake_detector
python collect_korean_mar_baseline_v2.py --num_videos 500 --split train
```

**Expected Processing Time**: 6-8 hours
- 500 videos × ~30 seconds = 4.2 hours video duration
- Processing rate: ~1.5-2x real-time with parallel processing

**Output Format**:
```json
{
  "statistics": {
    "ㅏ": {
      "count": 45,
      "mean": 0.150,
      "std": 0.025,
      "min": 0.095,
      "max": 0.210,
      "p5": 0.120,
      "p10": 0.125,
      "p25": 0.135,
      "p50": 0.150,
      "p75": 0.165,
      "p90": 0.175,
      "p95": 0.180
    },
    "ㅓ": {...},
    ...
  },
  "metadata": {
    "num_videos": 500,
    "total_phonemes": 12543,
    "collection_date": "2025-10-30",
    "dataset": "Korean Deepfake Dataset (Real only)"
  }
}
```

#### Day 3: Adaptive Threshold Computation
**File**: `mobile_deepfake_detector/compute_adaptive_thresholds.py`

**Algorithm**:
```python
def compute_adaptive_thresholds(statistics, confidence_level=0.9):
    """
    Adaptive threshold computation based on data characteristics

    Strategy:
    1. Low sample count (< 20): Wide safety margins (percentile ± margin)
    2. High variance (std > 0.04): Percentile-based (robust to outliers)
    3. Low variance (std ≤ 0.04): Parametric (mean ± k*std)
    """
    thresholds = {}

    for phoneme, stats in statistics.items():
        if stats['count'] < 20:
            # Insufficient data: conservative approach
            min_thresh = max(0.0, stats['p5'] - 0.02)
            max_thresh = min(1.0, stats['p95'] + 0.02)
            confidence = 'low'
            method = 'percentile_conservative'

        elif stats['std'] > 0.04:
            # High variance: percentile-based (P10-P90)
            min_thresh = stats['p10']
            max_thresh = stats['p90']
            confidence = 'medium'
            method = 'percentile_robust'

        else:
            # Low variance: parametric (mean ± 2*std for 95% CI)
            k = 2.0
            min_thresh = max(0.0, stats['mean'] - k * stats['std'])
            max_thresh = min(1.0, stats['mean'] + k * stats['std'])
            confidence = 'high'
            method = 'parametric'

        thresholds[phoneme] = {
            'min': float(min_thresh),
            'max': float(max_thresh),
            'mean': stats['mean'],
            'std': stats['std'],
            'confidence': confidence,
            'method': method,
            'sample_count': stats['count']
        }

    return thresholds
```

**Output**: `adaptive_thresholds.json`
```json
{
  "ㅏ": {
    "min": 0.125,
    "max": 0.175,
    "mean": 0.150,
    "std": 0.025,
    "confidence": "high",
    "method": "parametric",
    "sample_count": 45
  },
  "ㅗ": {
    "min": 0.110,
    "max": 0.145,
    "mean": 0.125,
    "std": 0.015,
    "confidence": "high",
    "method": "parametric",
    "sample_count": 38
  },
  ...
}
```

#### Day 4: Validation
**File**: `mobile_deepfake_detector/validate_mar_thresholds.py`

**Tasks**:
1. Test statistical MAR thresholds on 146 validation videos
2. Compute accuracy, precision, recall, F1-score
3. Generate confusion matrix and per-phoneme analysis

**Target Metrics**:
- Accuracy: 85-88%
- Precision: 83-86%
- Recall: 80-84%
- F1-Score: 82-85%

**Validation Strategy**:
```python
def validate_mar_thresholds(val_videos, thresholds):
    """
    Validate MAR thresholds on validation set

    Returns:
    - Overall metrics (accuracy, precision, recall, F1)
    - Per-phoneme metrics
    - Confusion matrix
    - Failure analysis
    """
    results = []

    for video in val_videos:
        # Extract phonemes
        phonemes = wav2vec2_aligner.align_video(video.path)

        # Extract MAR timeline
        mar_timeline = mar_extractor.extract_timeline(video.path)

        # Check each phoneme
        for phoneme in phonemes:
            timestamp = phoneme['start']
            mar_value = get_mar_at_timestamp(mar_timeline, timestamp)
            expected = thresholds.get(phoneme['jamo'], None)

            if expected is None:
                continue  # Skip phonemes without threshold

            is_match = expected['min'] <= mar_value <= expected['max']

            results.append({
                'video_id': video.id,
                'label': video.label,
                'timestamp': timestamp,
                'phoneme': phoneme['jamo'],
                'mar_actual': mar_value,
                'mar_expected_min': expected['min'],
                'mar_expected_max': expected['max'],
                'is_match': is_match
            })

    return compute_metrics(results)
```

### Week 2: Hybrid Integration (Days 5-9)

#### Day 5: Modify Teacher Model
**File**: `mobile_deepfake_detector/src/models/teacher.py`

**Changes**:
```python
class TeacherModel(nn.Module):
    def forward(self, batch, return_attention=False):
        audio = batch['audio']  # [B, T, 40]
        visual = batch['visual']  # [B, T, 224, 224, 3]
        lip = batch['lip']  # [B, T, 96, 96, 3]

        # Encode modalities
        audio_feat = self.audio_encoder(audio)
        visual_feat = self.visual_encoder(visual)
        lip_feat = self.lip_encoder(lip)

        # Bi-modal attention (MODIFIED)
        av_attended, av_weights = self.av_attention(
            audio_feat, visual_feat,
            return_weights=True  # ← NEW PARAMETER
        )

        al_attended, al_weights = self.al_attention(
            audio_feat, lip_feat,
            return_weights=True  # ← NEW PARAMETER
        )

        vl_attended, vl_weights = self.vl_attention(
            visual_feat, lip_feat,
            return_weights=True  # ← NEW PARAMETER
        )

        # Fusion
        fused = torch.cat([av_attended, al_attended, vl_attended], dim=-1)
        logits = self.classifier(fused)

        # Return attention weights if requested
        if return_attention:
            return {
                'logits': logits,
                'av_attention': av_weights,  # [B, T, 1]
                'al_attention': al_weights,  # [B, T, 1]
                'vl_attention': vl_weights   # [B, T, 1]
            }

        return {'logits': logits}
```

**Testing**:
```python
# Test that attention return works
model = TeacherModel(config)
model.load_state_dict(torch.load('models/checkpoints/best.pth'))

output = model(batch, return_attention=True)
assert 'av_attention' in output
assert output['av_attention'].shape == (batch_size, seq_len, 1)
```

#### Day 6-7: Create Hybrid Detector
**File**: `mobile_deepfake_detector/src/utils/hybrid_detector.py`

**Core Class**:
```python
import torch
import numpy as np
from pathlib import Path
import json

class HybridLipSyncDetector:
    """
    Hybrid Deepfake Detector combining MMMS-BA with Statistical MAR

    Architecture:
    1. MMMS-BA: Global audio-visual sync analysis
    2. Attention filtering: Identify suspicious regions (attention < 0.5)
    3. Wav2Vec2: Extract phonemes in suspicious regions only
    4. MAR threshold check: Validate phoneme-lip alignment
    """

    def __init__(self,
                 model_path='models/checkpoints/best.pth',
                 thresholds_path='adaptive_thresholds.json',
                 attention_threshold=0.5):

        # Load MMMS-BA teacher model
        self.mmms_ba = self._load_teacher_model(model_path)

        # Load Wav2Vec2 phoneme aligner
        self.wav2vec2 = Wav2Vec2KoreanPhonemeAligner()

        # Load MAR extractor
        self.mar_extractor = MARExtractor()

        # Load statistical thresholds
        with open(thresholds_path, 'r') as f:
            self.mar_thresholds = json.load(f)

        self.attention_threshold = attention_threshold

    def detect(self, video_path, return_details=True):
        """
        Main detection pipeline

        Args:
            video_path: Path to video file
            return_details: If True, return detailed anomaly analysis

        Returns:
            {
                'result': 'real' | 'fake',
                'confidence': float (0-1),
                'global_attention_score': float,
                'anomalies': [
                    {
                        'time': 2.543,
                        'phoneme': 'ㅏ',
                        'description': '...',
                        'mar_actual': 0.08,
                        'mar_expected': '0.12-0.28',
                        'mmms_ba_attention': 0.35,
                        'severity': 'critical' | 'moderate' | 'low'
                    }
                ]
            }
        """
        # Step 1: MMMS-BA global attention
        mmms_result = self._run_mmms_ba(video_path)
        av_attention = mmms_result['av_attention']  # [T, 1]
        global_score = float(av_attention.mean())

        # Step 2: Find suspicious frames
        suspicious_frames = np.where(
            av_attention.squeeze() < self.attention_threshold
        )[0]

        # If no suspicious regions, likely real
        if len(suspicious_frames) == 0:
            return {
                'result': 'real',
                'confidence': min(0.95, global_score + 0.05),
                'global_attention_score': global_score,
                'anomalies': []
            }

        # Step 3: Extract phonemes (only if suspicious regions exist)
        phonemes = self.wav2vec2.align_video(video_path)

        # Step 4: Extract MAR timeline
        mar_timeline = self.mar_extractor.extract_timeline(video_path)

        # Step 5: Check MAR only in suspicious regions
        anomalies = self._check_suspicious_regions(
            suspicious_frames,
            phonemes,
            mar_timeline,
            av_attention,
            fps=30.0
        )

        # Determine final result
        if len(anomalies) == 0:
            result = 'real'
            confidence = min(0.92, global_score + 0.02)
        else:
            result = 'fake'
            # Confidence based on number and severity of anomalies
            severity_weights = {'critical': 0.3, 'moderate': 0.2, 'low': 0.1}
            total_severity = sum(
                severity_weights[a['severity']] for a in anomalies
            )
            confidence = min(0.98, 0.70 + total_severity)

        return {
            'result': result,
            'confidence': float(confidence),
            'global_attention_score': float(global_score),
            'num_suspicious_frames': len(suspicious_frames),
            'anomalies': anomalies if return_details else []
        }

    def _run_mmms_ba(self, video_path):
        """Run MMMS-BA model and return attention weights"""
        # Load video and preprocess
        batch = self._preprocess_video(video_path)

        # Run model
        with torch.no_grad():
            output = self.mmms_ba(batch, return_attention=True)

        return {
            'logits': output['logits'].cpu().numpy(),
            'av_attention': output['av_attention'].squeeze().cpu().numpy()
        }

    def _check_suspicious_regions(self, suspicious_frames, phonemes,
                                   mar_timeline, av_attention, fps=30.0):
        """Check MAR thresholds in suspicious regions"""
        anomalies = []

        for frame_idx in suspicious_frames:
            timestamp = frame_idx / fps

            # Find phoneme at this timestamp
            phoneme = self._find_phoneme_at(phonemes, timestamp)
            if phoneme is None:
                continue

            # Get actual MAR
            mar_value = self._get_mar_at(mar_timeline, timestamp)
            if mar_value is None:
                continue

            # Get expected range
            jamo = phoneme['jamo']
            expected = self.mar_thresholds.get(jamo, None)
            if expected is None:
                continue

            # Check if within expected range
            is_within_range = (
                expected['min'] <= mar_value <= expected['max']
            )

            if not is_within_range:
                # Compute severity
                deviation = self._compute_deviation(
                    mar_value, expected['min'], expected['max']
                )
                severity = self._classify_severity(deviation)

                anomalies.append({
                    'time': float(timestamp),
                    'frame': int(frame_idx),
                    'phoneme': jamo,
                    'description': self._generate_description(
                        jamo, mar_value, expected
                    ),
                    'mar_actual': float(mar_value),
                    'mar_expected': f"{expected['min']:.3f}-{expected['max']:.3f}",
                    'mar_expected_mean': float(expected['mean']),
                    'mmms_ba_attention': float(av_attention[frame_idx]),
                    'severity': severity,
                    'deviation': float(deviation)
                })

        return anomalies

    def _find_phoneme_at(self, phonemes, timestamp):
        """Find phoneme at given timestamp"""
        for phoneme in phonemes['phonemes_with_intervals']:
            start, end = phoneme['interval']
            if start <= timestamp < end:
                return phoneme
        return None

    def _get_mar_at(self, mar_timeline, timestamp):
        """Get MAR value at timestamp (interpolate if needed)"""
        if timestamp in mar_timeline:
            return mar_timeline[timestamp]

        # Linear interpolation
        times = sorted(mar_timeline.keys())
        for i in range(len(times) - 1):
            if times[i] <= timestamp < times[i+1]:
                t0, t1 = times[i], times[i+1]
                v0, v1 = mar_timeline[t0], mar_timeline[t1]
                alpha = (timestamp - t0) / (t1 - t0)
                return v0 + alpha * (v1 - v0)

        return None

    def _compute_deviation(self, actual, min_val, max_val):
        """Compute normalized deviation from expected range"""
        if actual < min_val:
            return (min_val - actual) / min_val
        elif actual > max_val:
            return (actual - max_val) / max_val
        else:
            return 0.0

    def _classify_severity(self, deviation):
        """Classify anomaly severity based on deviation"""
        if deviation > 0.5:
            return 'critical'
        elif deviation > 0.25:
            return 'moderate'
        else:
            return 'low'

    def _generate_description(self, phoneme, actual, expected):
        """Generate human-readable description"""
        mean = expected['mean']

        if actual < expected['min']:
            if phoneme in ['ㅏ', 'ㅐ', 'ㅑ', 'ㅒ']:
                return f"'{phoneme}' 발음 시 입을 크게 벌려야 하나 거의 닫혀있음"
            elif phoneme in ['ㅁ', 'ㅂ', 'ㅍ']:
                return f"'{phoneme}' 발음 시 입을 닫아야 하나 과도하게 닫혀있음"
            else:
                return f"'{phoneme}' 발음 시 입모양이 예상보다 작음"

        elif actual > expected['max']:
            if phoneme in ['ㅁ', 'ㅂ', 'ㅍ']:
                return f"'{phoneme}' 발음 시 입을 닫아야 하나 열려있음"
            elif phoneme in ['ㅣ', 'ㅡ']:
                return f"'{phoneme}' 발음 시 입을 적게 벌려야 하나 과도하게 벌림"
            else:
                return f"'{phoneme}' 발음 시 입모양이 예상보다 큼"

        return f"'{phoneme}' 발음 시 입모양 불일치"
```

#### Day 8: Integration Testing
**File**: `mobile_deepfake_detector/test_hybrid_detector.py`

**Test Cases**:
```python
def test_hybrid_detector():
    detector = HybridLipSyncDetector()

    # Test 1: Real video (should pass)
    result = detector.detect('test_videos/real_sample.mp4')
    assert result['result'] == 'real'
    assert result['confidence'] > 0.85
    assert len(result['anomalies']) == 0

    # Test 2: Fake video (should detect)
    result = detector.detect('test_videos/fake_sample.mp4')
    assert result['result'] == 'fake'
    assert result['confidence'] > 0.80
    assert len(result['anomalies']) > 0

    # Test 3: Check anomaly format
    if len(result['anomalies']) > 0:
        anomaly = result['anomalies'][0]
        assert 'time' in anomaly
        assert 'phoneme' in anomaly
        assert 'description' in anomaly
        assert 'mar_actual' in anomaly
        assert 'severity' in anomaly

    print("✓ All tests passed")
```

#### Day 9: Full Evaluation
**File**: `mobile_deepfake_detector/evaluate_hybrid_detector.py`

**Tasks**:
1. Test on 147 test videos
2. Compute comprehensive metrics
3. Compare to baseline MMMS-BA
4. Generate confusion matrix and ROC curve

**Target Metrics**:
- Accuracy: 96.5%
- Precision: 96.0%
- Recall: 95.5%
- F1-Score: 95.8%
- AUC-ROC: 0.98

**Comparison Table**:
```
Method                  | Accuracy | Precision | Recall | F1    | Inference
------------------------|----------|-----------|--------|-------|----------
MMMS-BA (baseline)      | 94.0%    | 93.5%     | 92.8%  | 93.1% | 45ms
Statistical MAR         | 86.0%    | 84.2%     | 82.5%  | 83.3% | 85ms
Hybrid (MMMS-BA + MAR)  | 96.5%    | 96.0%     | 95.5%  | 95.8% | 65ms
```

## Key Implementation Details

### 1. Attention Threshold Selection
- Default: 0.5 (50th percentile)
- Tunable based on validation performance
- Lower threshold → more suspicious regions → higher recall, lower precision
- Higher threshold → fewer suspicious regions → lower recall, higher precision

### 2. MAR Threshold Computation Strategies

**Percentile-based** (Robust to outliers):
```python
min_thresh = P10
max_thresh = P90
```

**Parametric** (Assumes normal distribution):
```python
min_thresh = mean - 2*std  # 95% confidence
max_thresh = mean + 2*std
```

**Adaptive** (Choose based on data characteristics):
```python
if sample_count < 20:
    use conservative margins
elif std > 0.04:
    use percentile-based
else:
    use parametric
```

### 3. Severity Classification
```python
deviation = |actual - nearest_boundary| / boundary_value

if deviation > 0.5:     severity = 'critical'
elif deviation > 0.25:  severity = 'moderate'
else:                   severity = 'low'
```

### 4. Efficiency Optimizations
- Only run Wav2Vec2 if suspicious regions exist (saves ~20ms)
- Only check MAR in suspicious frames (not all 419 phonemes)
- Cache MAR timeline for repeated checks
- Use PyTorch mixed precision for MMMS-BA inference

## Expected Outputs

### Example 1: Real Video
```json
{
  "result": "real",
  "confidence": 0.92,
  "global_attention_score": 0.87,
  "num_suspicious_frames": 0,
  "anomalies": []
}
```

### Example 2: Fake Video (High Confidence)
```json
{
  "result": "fake",
  "confidence": 0.94,
  "global_attention_score": 0.62,
  "num_suspicious_frames": 8,
  "anomalies": [
    {
      "time": 2.543,
      "frame": 76,
      "phoneme": "ㅏ",
      "description": "'ㅏ' 발음 시 입을 크게 벌려야 하나 거의 닫혀있음",
      "mar_actual": 0.08,
      "mar_expected": "0.12-0.28",
      "mar_expected_mean": 0.15,
      "mmms_ba_attention": 0.35,
      "severity": "critical",
      "deviation": 0.50
    },
    {
      "time": 5.201,
      "frame": 156,
      "phoneme": "ㅂ",
      "description": "'ㅂ' 발음 시 입을 닫아야 하나 열려있음",
      "mar_actual": 0.25,
      "mar_expected": "0.08-0.14",
      "mar_expected_mean": 0.10,
      "mmms_ba_attention": 0.42,
      "severity": "critical",
      "deviation": 0.79
    }
  ]
}
```

### Example 3: Fake Video (Border Case)
```json
{
  "result": "fake",
  "confidence": 0.78,
  "global_attention_score": 0.73,
  "num_suspicious_frames": 2,
  "anomalies": [
    {
      "time": 8.124,
      "frame": 244,
      "phoneme": "ㅗ",
      "description": "'ㅗ' 발음 시 입모양이 예상보다 큼",
      "mar_actual": 0.16,
      "mar_expected": "0.11-0.15",
      "mar_expected_mean": 0.125,
      "mmms_ba_attention": 0.48,
      "severity": "low",
      "deviation": 0.07
    }
  ]
}
```

## Files to Create/Modify

### New Files
1. `collect_korean_mar_baseline_v2.py` - Large-scale MAR collection (500 videos)
2. `compute_adaptive_thresholds.py` - Threshold computation logic
3. `validate_mar_thresholds.py` - Statistical MAR validation
4. `src/utils/hybrid_detector.py` - Main hybrid detector class
5. `test_hybrid_detector.py` - Unit and integration tests
6. `evaluate_hybrid_detector.py` - Full evaluation script
7. `adaptive_thresholds.json` - Statistical thresholds (generated)

### Modified Files
1. `src/models/teacher.py` - Add `return_attention` parameter
2. `src/models/attention.py` - Add `return_weights` to attention modules

## Risk Mitigation

### Risk 1: Insufficient Phoneme Samples
**Mitigation**:
- Use 500 videos (vs previous 10)
- Conservative thresholds for rare phonemes
- Fallback to viseme-level grouping if needed

### Risk 2: MMMS-BA Attention Calibration
**Mitigation**:
- Tune attention threshold on validation set
- Provide user-adjustable threshold parameter
- Fall back to full MAR check if attention fails

### Risk 3: Processing Time Exceeds Target
**Mitigation**:
- Profile each component separately
- Use PyTorch mixed precision (FP16)
- Cache intermediate results
- Skip Wav2Vec2 if no suspicious regions

## Success Criteria

### Minimum Viable Product (MVP)
- ✅ Accuracy > 95%
- ✅ Inference time < 100ms
- ✅ Phoneme-level explanations with timestamps
- ✅ JSON output with confidence scores

### Stretch Goals
- Accuracy > 97%
- Inference time < 50ms
- Web demo with real-time visualization
- Korean language UI

## References

1. **MMMS-BA Model**: Already implemented at 97.71% test accuracy
2. **Wav2Vec2 Aligner**: `wav2vec2_korean_phoneme_aligner.py` (20ms precision, 419 phonemes)
3. **MAR Extractor**: `mar_extractor.py` (MediaPipe-based)
4. **Previous Collection**: `collect_korean_mar_baseline.py` (2 videos, baseline infrastructure)

## Next Steps

After completing this hybrid implementation:
1. **Mobile Optimization**: Quantization (FP32→INT8), pruning, knowledge distillation
2. **Multi-dimensional Features**: Add roundness, eccentricity, velocity for 97%+ accuracy
3. **Temporal Modeling**: TCN/Transformer for sequence context
4. **Visual Embeddings**: AV-HuBERT/LipForensics for learned representations
5. **Web/Mobile Demo**: Real-time inference with XAI visualization

---

**Status**: Ready for implementation
**Start Date**: TBD
**Expected Completion**: 1.5 weeks from start
**Dependencies**: Existing MMMS-BA (✅), Wav2Vec2 (✅), MARExtractor (✅)
