# Hybrid MMMS-BA + PIA XAI Pipeline

**작성일**: 2025-11-16
**목적**: 전체 영상 타임라인 분석(MMMS-BA) + 의심 구간 심층 분석(PIA XAI)을 결합한 하이브리드 딥페이크 설명 파이프라인

---

## 📋 Executive Summary

### 문제 정의

**기존 XAI 구현의 한계**:
1. **PIA 모델**: 14×5 음소-프레임 압축으로 인해 ~2.3초만 커버 (전체 영상 분석 불가)
2. **MMMS-BA Temporal Viz**: 전체 타임라인 표시 가능하나 음소/MAR 설명 부재

### 해결 방안: 2단계 하이브리드 파이프라인

```
┌──────────────────────────────────────────────────────────────┐
│ Stage 1: MMMS-BA Full Timeline Scanner                       │
│ - 전체 프레임 (900~1500 frames) 스캔                         │
│ - 각 프레임별 fake 확률 계산 (frame_level=True)              │
│ - 의심 프레임 필터링 (threshold: 60%)                        │
└──────────────────────────────────────────────────────────────┘
                            ↓
┌──────────────────────────────────────────────────────────────┐
│ Stage 2: PIA XAI Deep Analyzer (의심 구간만)                 │
│ - 브랜치 기여도 분석 (Visual/Geometry/Identity)              │
│ - 음소별 어텐션 분석 (14 phonemes)                           │
│ - 시간대별 fake 확률 (temporal heatmap)                      │
│ - MAR 이상치 분석 (geometry branch)                          │
│ - 한국어 설명 생성                                            │
└──────────────────────────────────────────────────────────────┘
```

### 기대 효과

| 항목 | 기존 (PIA Only) | 하이브리드 |
|------|----------------|----------|
| 타임라인 커버리지 | ~2.3초 | **전체 영상 (30초+)** |
| 상세 XAI 분석 | 모든 프레임 | **의심 프레임만** (효율적) |
| 처리 속도 | 느림 (모든 프레임) | **빠름** (필터링 후 분석) |
| 설명 정확도 | 높음 | **높음** (동일) |

---

## 🏗 System Architecture

### Stage 1: MMMS-BA Full Timeline Scanner

**목적**: 전체 영상에서 의심스러운 구간을 빠르게 식별

#### 입력
```python
# 전체 프레임 데이터 (variable length)
frames: (1, T, 3, 224, 224)  # T = 900~1500 frames for 30s video
audio: (1, T', 40)            # MFCC features
lip: (1, T, 3, 96, 96)        # Lip regions
```

#### 처리 로직
```python
def run_stage1_mmms_ba(frames, audio, lip, model, threshold=0.6):
    """
    MMMS-BA 전체 프레임 스캔

    Returns:
        suspicious_intervals: List[Dict]
            - start_frame: int
            - end_frame: int
            - start_time: float (seconds)
            - end_time: float (seconds)
            - mean_fake_prob: float
            - frame_indices: List[int]
    """
    # 1. Frame-level prediction
    with torch.no_grad():
        logits = model(
            audio=audio,
            frames=frames,
            lip=lip,
            frame_level=True  # (1, T, 2)
        )

    # 2. Get fake probabilities
    probs = torch.softmax(logits, dim=-1)
    fake_probs = probs[0, :, 1].cpu().numpy()  # (T,)

    # 3. Filter suspicious frames
    suspicious_mask = fake_probs > threshold
    suspicious_frames = np.where(suspicious_mask)[0]

    # 4. Group into intervals (연속된 프레임들을 하나의 구간으로)
    intervals = group_consecutive_frames(
        suspicious_frames,
        min_interval_length=14,  # PIA needs at least 14 frames
        fps=video_fps
    )

    return intervals, fake_probs
```

#### 출력
```python
suspicious_intervals = [
    {
        'start_frame': 245,
        'end_frame': 312,
        'start_time': 8.2,
        'end_time': 10.4,
        'mean_fake_prob': 0.73,
        'frame_indices': [245, 246, ..., 312]  # 68 frames
    },
    {
        'start_frame': 678,
        'end_frame': 723,
        'start_time': 22.6,
        'end_time': 24.1,
        'mean_fake_prob': 0.81,
        'frame_indices': [678, 679, ..., 723]  # 46 frames
    }
]
```

### Stage 2: PIA XAI Deep Analyzer

**목적**: 의심 구간에 대해 상세한 XAI 분석 수행

#### 입력 변환 (Resampling)

**핵심 과제**: 가변 길이 의심 프레임을 PIA의 14×5 포맷으로 변환

```python
def resample_to_pia_format(
    frames: np.ndarray,        # (N, 224, 224, 3) - suspicious frames
    timestamps: np.ndarray,    # (N,) - frame timestamps
    phonemes: List[Dict],      # WhisperX alignment results
    target_phonemes: int = 14  # PIA expects 14 phonemes
) -> Tuple[np.ndarray, List[str]]:
    """
    의심 프레임을 PIA 14×5 포맷으로 리샘플링

    Strategy:
    1. 타임스탬프 기반 음소 매칭
    2. 각 음소당 5개 프레임 샘플링
    3. 부족한 경우 보간, 많은 경우 균등 샘플링

    Returns:
        resampled_frames: (14, 5, 224, 224, 3)
        matched_phonemes: List[str] (length 14)
    """
    # 1. 의심 구간의 타임스탬프 범위
    start_time = timestamps[0]
    end_time = timestamps[-1]

    # 2. 해당 범위의 음소 추출
    interval_phonemes = [
        p for p in phonemes
        if p['start'] >= start_time and p['end'] <= end_time
    ]

    # 3. 음소를 14개로 조정
    if len(interval_phonemes) < 14:
        # 부족: 반복 또는 묵음 추가
        interval_phonemes = pad_phonemes(interval_phonemes, target=14)
    elif len(interval_phonemes) > 14:
        # 많음: 균등 샘플링
        interval_phonemes = sample_phonemes(interval_phonemes, target=14)

    # 4. 각 음소당 5개 프레임 샘플링
    resampled = []
    for phoneme in interval_phonemes:
        # 해당 음소 시간대의 프레임 찾기
        phoneme_frames_idx = [
            i for i, t in enumerate(timestamps)
            if phoneme['start'] <= t <= phoneme['end']
        ]

        # 5개로 샘플링
        if len(phoneme_frames_idx) == 0:
            # 가장 가까운 프레임 5개
            closest_idx = find_closest_frames(timestamps, phoneme['start'], k=5)
            sampled_frames = frames[closest_idx]
        elif len(phoneme_frames_idx) < 5:
            # 보간 또는 반복
            sampled_frames = interpolate_frames(frames[phoneme_frames_idx], target=5)
        else:
            # 균등 샘플링
            selected_idx = np.linspace(0, len(phoneme_frames_idx)-1, 5, dtype=int)
            sampled_frames = frames[phoneme_frames_idx[selected_idx]]

        resampled.append(sampled_frames)

    return np.array(resampled), [p['phoneme'] for p in interval_phonemes]
```

#### PIA XAI 분석 수행

```python
def run_stage2_pia_xai(
    interval: Dict,
    full_frames: np.ndarray,
    full_timestamps: np.ndarray,
    phonemes: List[Dict],
    pia_model: PIAModel,
    pia_explainer: PIAExplainer
):
    """
    의심 구간에 대한 PIA XAI 분석

    Returns:
        xai_result: Dict
            - branch_contributions: Dict[str, float]
            - phoneme_attention: List[Dict]
            - temporal_heatmap: np.ndarray
            - mar_analysis: Dict
            - korean_explanation: str
    """
    # 1. 의심 프레임 추출
    suspicious_frames = full_frames[interval['frame_indices']]
    suspicious_timestamps = full_timestamps[interval['frame_indices']]

    # 2. PIA 포맷으로 리샘플링
    resampled_frames, matched_phonemes = resample_to_pia_format(
        suspicious_frames,
        suspicious_timestamps,
        phonemes
    )  # (14, 5, 224, 224, 3)

    # 3. Feature extraction
    geoms = extract_geometry_features(resampled_frames)    # (1, 14, 5, 106)
    imgs = extract_visual_features(resampled_frames)       # (1, 14, 5, 512)
    arcs = extract_identity_features(resampled_frames)     # (1, 14, 5, 512)
    mask = create_padding_mask(matched_phonemes)           # (1, 14, 5)

    # 4. PIA XAI 분석
    xai_result = pia_explainer.explain(
        geoms=geoms,
        imgs=imgs,
        arcs=arcs,
        mask=mask,
        model=pia_model,
        phonemes=matched_phonemes,
        video_id=f"interval_{interval['start_time']:.1f}s-{interval['end_time']:.1f}s",
        label=1  # Assume fake since suspicious
    )

    # 5. 구간 정보 추가
    xai_result['interval_info'] = {
        'start_time': interval['start_time'],
        'end_time': interval['end_time'],
        'duration': interval['end_time'] - interval['start_time'],
        'mean_fake_prob': interval['mean_fake_prob'],
        'num_frames': len(interval['frame_indices'])
    }

    return xai_result
```

---

## 🔧 Technical Specifications

### Data Flow

```
1. Input Video (30s, 30fps = 900 frames)
   ↓
2. Load Full Frames via MMSBAdapter
   frames: (900, 224, 224, 3)
   audio: (T', 40)
   lip: (900, 96, 96, 3)
   timestamps: (900,)
   ↓
3. MMMS-BA Frame-Level Scan
   frame_probs: (900,)  # fake probability per frame
   ↓
4. Filter Suspicious (threshold=0.6)
   suspicious_mask: (900,) boolean
   suspicious_intervals: [Interval1, Interval2, ...]
   ↓
5. For each interval:
   a. Extract interval frames
   b. Resample to 14×5 format
   c. Extract features (geom, visual, identity)
   d. Run PIA XAI analysis
   e. Generate visualizations
   ↓
6. Aggregate Results
   - Full timeline with suspicious regions highlighted
   - Detailed XAI for each suspicious interval
   - Combined Korean explanation
```

### File Structure

```
mobile_deepfake_detector/
├── src/
│   └── xai/
│       ├── pia_explainer.py              # (기존) PIA XAI core
│       ├── pia_visualizer.py             # (기존) PIA visualizations
│       ├── hybrid_mmms_pia_explainer.py  # (신규) Hybrid pipeline
│       └── hybrid_visualizer.py          # (신규) Combined viz
├── scripts/
│   └── explain_video_hybrid.py           # (신규) CLI script
└── outputs/
    └── xai/
        └── hybrid/
            ├── {video_id}/
            │   ├── stage1_timeline.png           # MMMS-BA full scan
            │   ├── stage2_interval_1_xai.png     # PIA XAI for interval 1
            │   ├── stage2_interval_2_xai.png     # PIA XAI for interval 2
            │   └── combined_explanation.json     # Full analysis
            └── ...
```

### Configuration

```yaml
# hybrid_xai_config.yaml
hybrid_xai:
  # Stage 1: MMMS-BA Scanner
  mmms_ba:
    checkpoint: "models/checkpoints/mmms-ba_best.pth"
    config: "configs/train_teacher_korean.yaml"
    threshold: 0.6  # Fake probability threshold for suspicious frames
    min_interval_length: 14  # Minimum frames to form an interval

  # Stage 2: PIA XAI Analyzer
  pia:
    checkpoint: "models/checkpoints/pia_best.pth"
    config: "configs/train_pia.yaml"
    target_phonemes: 14
    frames_per_phoneme: 5

  # Resampling
  resampling:
    strategy: "uniform"  # uniform | interpolate | nearest
    padding_strategy: "repeat_last"  # repeat_last | silence | interpolate

  # Output
  output:
    save_timeline: true
    save_interval_xai: true
    save_combined_json: true
    visualization_dpi: 150
```

---

## 📊 Implementation Plan

### Phase 1: Core Pipeline (Week 1)

#### Task 1.1: Hybrid Explainer Class
**파일**: `src/xai/hybrid_mmms_pia_explainer.py`

```python
class HybridMMSBAPIA:
    """
    MMMS-BA + PIA 하이브리드 XAI 분석기
    """
    def __init__(
        self,
        mmms_ba_checkpoint: str,
        pia_checkpoint: str,
        config: dict
    ):
        # Load models
        self.mmms_ba = load_mmms_ba_model(mmms_ba_checkpoint)
        self.pia_model = load_pia_model(pia_checkpoint)
        self.pia_explainer = PIAExplainer()

    def explain(
        self,
        video_path: str,
        npz_path: str,
        output_dir: str
    ) -> Dict:
        """
        전체 파이프라인 실행
        """
        # Stage 1: MMMS-BA scan
        intervals, timeline_probs = self._run_stage1_mmms_ba(...)

        # Stage 2: PIA XAI for each interval
        interval_xai_results = []
        for interval in intervals:
            xai_result = self._run_stage2_pia_xai(interval, ...)
            interval_xai_results.append(xai_result)

        # Combine results
        combined_result = self._combine_results(
            timeline_probs,
            intervals,
            interval_xai_results
        )

        return combined_result
```

**Subtasks**:
- [ ] `_run_stage1_mmms_ba()`: MMMS-BA 전체 스캔
- [ ] `filter_suspicious_frames()`: 의심 프레임 필터링
- [ ] `group_consecutive_frames()`: 연속 프레임 그룹화
- [ ] `_run_stage2_pia_xai()`: PIA XAI 분석
- [ ] `resample_to_pia_format()`: 14×5 리샘플링
- [ ] `_combine_results()`: 결과 통합

#### Task 1.2: Resampling Utilities
**파일**: `src/xai/resampling_utils.py`

```python
def resample_to_pia_format(...): ...
def pad_phonemes(...): ...
def sample_phonemes(...): ...
def interpolate_frames(...): ...
def find_closest_frames(...): ...
```

#### Task 1.3: Timestamp Matching
**파일**: `src/xai/timestamp_matcher.py`

```python
def match_frames_to_phonemes(
    timestamps: np.ndarray,
    phonemes: List[Dict]
) -> Dict[str, List[int]]:
    """
    프레임을 음소에 매칭

    Returns:
        phoneme_frame_map: {
            'ㄱ': [12, 13, 14, 15, 16],
            'ㅏ': [17, 18, 19, 20, 21],
            ...
        }
    """
```

### Phase 2: Visualization (Week 1-2)

#### Task 2.1: Hybrid Visualizer
**파일**: `src/xai/hybrid_visualizer.py`

```python
class HybridVisualizer:
    """
    하이브리드 XAI 시각화
    """
    def create_timeline_visualization(
        self,
        fake_probs: np.ndarray,
        timestamps: np.ndarray,
        intervals: List[Dict],
        output_path: str
    ):
        """
        Stage 1 결과: 전체 타임라인 + 의심 구간 하이라이트

        Layout:
        ┌────────────────────────────────────────┐
        │ Frame-Level Fake Probability Timeline │
        │ [━━━━━━━▓▓▓━━━━━━━━━━▓▓▓▓━━━━━━━━━] │
        │          ↑ Suspicious ↑ Suspicious    │
        └────────────────────────────────────────┘
        """

    def create_interval_xai_visualization(
        self,
        interval: Dict,
        xai_result: Dict,
        output_path: str
    ):
        """
        Stage 2 결과: 구간별 상세 XAI

        Layout (4-panel):
        ┌──────────────────┬──────────────────┐
        │ Branch           │ Phoneme          │
        │ Contributions    │ Attention        │
        ├──────────────────┴──────────────────┤
        │ Temporal Heatmap (14×5)             │
        ├─────────────────────────────────────┤
        │ MAR Analysis + Korean Explanation   │
        └─────────────────────────────────────┘
        """

    def create_combined_summary(
        self,
        timeline_path: str,
        interval_paths: List[str],
        output_path: str
    ):
        """
        최종 요약: 타임라인 + 모든 구간 XAI
        """
```

**Subtasks**:
- [ ] Timeline visualization with highlighted suspicious regions
- [ ] Interval XAI visualization (reuse PIAVisualizer components)
- [ ] Combined summary page
- [ ] Export to HTML interactive report (optional)

### Phase 3: CLI Integration (Week 2)

#### Task 3.1: CLI Script
**파일**: `scripts/explain_video_hybrid.py`

```python
"""
Hybrid MMMS-BA + PIA XAI CLI

Usage:
    python scripts/explain_video_hybrid.py \
        --video path/to/video.mp4 \
        --npz preprocessed_data/test/00000.npz \
        --mmms-checkpoint models/checkpoints/mmms-ba_best.pth \
        --pia-checkpoint models/checkpoints/pia_best.pth \
        --output outputs/xai/hybrid/00000 \
        --threshold 0.6
"""

def main():
    # 1. Load config
    config = load_hybrid_config()

    # 2. Initialize explainer
    explainer = HybridMMSBAPIA(...)

    # 3. Run explanation
    result = explainer.explain(
        video_path=args.video,
        npz_path=args.npz,
        output_dir=args.output
    )

    # 4. Print summary
    print_summary(result)
```

**Subtasks**:
- [ ] Argument parsing
- [ ] Progress logging
- [ ] Error handling
- [ ] Summary printing

---

## 💡 Usage Examples

### Example 1: Basic Usage

```bash
# Activate environment
conda activate deepfake_fixed

# Run hybrid XAI
python scripts/explain_video_hybrid.py \
    --video E:/capstone/real_deepfake_dataset/003.딥페이크/1.Training/원천데이터/02.변조/00000.mp4 \
    --npz E:/capstone/preprocessed_data_phoneme/test/00000.npz \
    --mmms-checkpoint models/checkpoints/mmms-ba_best.pth \
    --pia-checkpoint models/checkpoints/pia_best.pth \
    --output outputs/xai/hybrid/00000 \
    --threshold 0.6
```

**Expected Output**:
```
================================================================================
HYBRID MMMS-BA + PIA XAI ANALYSIS
================================================================================

[Stage 1/2] MMMS-BA Full Timeline Scan
  Video: 00000.mp4
  Total frames: 900 (30.0s @ 30fps)
  Scanning all frames...
  [OK] Found 2 suspicious intervals (threshold: 0.6)

Suspicious Intervals:
  1. [8.2s - 10.4s] (68 frames) - Mean P(Fake): 0.73
  2. [22.6s - 24.1s] (46 frames) - Mean P(Fake): 0.81

[Stage 2/2] PIA XAI Analysis on Suspicious Intervals
  Analyzing Interval 1/2 [8.2s - 10.4s]...
    - Resampling 68 frames to 14×5 format
    - Extracting features (geometry, visual, identity)
    - Running XAI analysis
    - Generating visualizations
  [OK] Interval 1 complete

  Analyzing Interval 2/2 [22.6s - 24.1s]...
    - Resampling 46 frames to 14×5 format
    - Extracting features (geometry, visual, identity)
    - Running XAI analysis
    - Generating visualizations
  [OK] Interval 2 complete

================================================================================
RESULTS SUMMARY
================================================================================

Overall Verdict: FAKE (81.2% confidence)
Suspicious Ratio: 12.7% (114/900 frames)

Interval 1 [8.2s - 10.4s]:
  - Prediction: FAKE (73.4%)
  - Top Contributing Branch: Visual (82.3%)
  - Key Phoneme: 'ㅊ' (attention: 51.9%)
  - MAR Anomaly: Mean=0.42 (Fake pattern detected)

Interval 2 [22.6s - 24.1s]:
  - Prediction: FAKE (81.7%)
  - Top Contributing Branch: Visual (78.1%)
  - Key Phoneme: 'ㅏ' (attention: 38.2%)
  - MAR Anomaly: Mean=0.39 (Fake pattern detected)

Output Files:
  ✓ outputs/xai/hybrid/00000/stage1_timeline.png
  ✓ outputs/xai/hybrid/00000/stage2_interval_1_xai.png
  ✓ outputs/xai/hybrid/00000/stage2_interval_2_xai.png
  ✓ outputs/xai/hybrid/00000/combined_explanation.json

================================================================================
```

### Example 2: Batch Processing

```python
# Batch analyze all test videos
import glob
from hybrid_mmms_pia_explainer import HybridMMSBAPIA

explainer = HybridMMSBAPIA(
    mmms_ba_checkpoint="models/checkpoints/mmms-ba_best.pth",
    pia_checkpoint="models/checkpoints/pia_best.pth",
    config=load_config("configs/hybrid_xai_config.yaml")
)

test_npzs = glob.glob("preprocessed_data_phoneme/test/*.npz")

for npz_path in test_npzs:
    video_id = Path(npz_path).stem
    result = explainer.explain(
        video_path=find_original_video(video_id),
        npz_path=npz_path,
        output_dir=f"outputs/xai/hybrid/{video_id}"
    )
    print(f"[{video_id}] Suspicious intervals: {len(result['intervals'])}")
```

---

## 📈 Performance Analysis

### Time Complexity

**전체 프레임 PIA 분석 (기존)**:
- 30초 영상 (900 frames)
- 리샘플링 필요: 900 → 14×5 (정보 손실 큼)
- Feature extraction: 70 points × 3 branches
- XAI analysis: 1회
- **Total**: ~5-7초

**하이브리드 파이프라인 (제안)**:
- Stage 1 (MMMS-BA): 900 frames scan → ~2초
- 의심 프레임 필터링: ~10% (90 frames)
- Stage 2 (PIA XAI): 2개 구간 × 14×5 각각 → ~3초
- **Total**: ~5초

### Memory Usage

| Component | Memory (MB) |
|-----------|------------|
| Full frames (900×224×224×3) | ~540 MB |
| MMMS-BA inference | ~200 MB |
| PIA inference (per interval) | ~150 MB |
| **Peak Usage** | ~890 MB |

### 효율성 비교

| 지표 | 전체 PIA | 하이브리드 |
|------|---------|----------|
| 타임라인 커버리지 | 2.3초 | **30초 (전체)** ✓ |
| XAI 상세도 | 높음 | **높음 (동일)** ✓ |
| 처리 시간 | 5-7초 | **5초** ✓ |
| 정보 손실 | 큼 (압축) | **작음 (의심 구간만)** ✓ |
| 확장성 | 낮음 | **높음** ✓ |

---

## 🎨 Visualization Design

### Timeline Visualization (Stage 1)

```
┌─────────────────────────────────────────────────────────────────────┐
│ Video: 00000.mp4 | Duration: 30.0s | Verdict: FAKE (81.2%)          │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│ Frame-Level Fake Probability                                         │
│ 1.0 ┤                                                                 │
│     │        ▄▄▄▄▄                    ▄▄▄▄▄▄                         │
│ 0.8 ┤       █████                   ███████                          │
│     │      ██████                  ████████                          │
│ 0.6 ┤─────███████──────────────────████████─────────────────        │
│     │    ████████                 █████████                          │
│ 0.4 ┤   █████████               ██████████                           │
│     │  ██████████             ███████████                            │
│ 0.2 ┤ ███████████           ████████████                             │
│     │███████████         ███████████████                             │
│ 0.0 ┼────────────────────────────────────────────────────────>       │
│     0s     5s    10s   15s   20s   25s   30s                         │
│            ▲                      ▲                                   │
│         Interval 1            Interval 2                              │
│       [8.2s-10.4s]          [22.6s-24.1s]                            │
│       73.4% Fake            81.7% Fake                                │
└─────────────────────────────────────────────────────────────────────┘
```

### Interval XAI Visualization (Stage 2)

```
┌─────────────────────────────────────────────────────────────────────┐
│ Interval 1: [8.2s - 10.4s] | Duration: 2.2s | Fake: 73.4%           │
├──────────────────────────────┬──────────────────────────────────────┤
│ Branch Contributions         │ Phoneme Attention Weights            │
│                              │                                       │
│  ████████████████ Visual    │  ㅊ ████████████ 51.9%               │
│  ██████ Geometry             │  ㅏ ██████ 38.2%                     │
│  ███ Identity                │  ㄴ ███ 19.3%                        │
│                              │  ㅅ ██ 12.7%                         │
│  82.3%   12.1%   5.6%       │  ... (top 4 shown)                    │
├──────────────────────────────┴──────────────────────────────────────┤
│ Temporal Heatmap (14 Phonemes × 5 Frames)                            │
│                                                                       │
│ ㅊ │▓▓▓▓▓│  ← High fake probability                                 │
│ ㅏ │▓▓▓▓░│                                                           │
│ ㄴ │░░░░░│  ← Low fake probability                                  │
│ ㅅ │▓░░░░│                                                           │
│ ... (14 rows)                                                         │
├─────────────────────────────────────────────────────────────────────┤
│ Geometry Analysis (MAR)                                               │
│   Mean MAR: 0.42 (↑ compared to Real baseline: 0.39)                │
│   Std MAR: 0.15 (↑ higher variance suggests manipulation)           │
│                                                                       │
│ 🇰🇷 한국어 설명:                                                       │
│   이 구간은 FAKE로 판정되었습니다 (신뢰도: 73.4%).                     │
│   - Visual 브랜치가 가장 높은 기여도(82.3%)를 보였습니다.              │
│   - 'ㅊ' 음소에서 가장 높은 어텐션(51.9%)이 관찰되었습니다.            │
│   - 입 벌림 비율(MAR)이 실제 영상보다 높게(0.42 vs 0.39) 나타나       │
│     부자연스러운 입 움직임이 감지되었습니다.                           │
└─────────────────────────────────────────────────────────────────────┘
```

---

## ✅ Testing Strategy

### Unit Tests

```python
# tests/test_hybrid_explainer.py
def test_stage1_mmms_ba_scan():
    """Stage 1: MMMS-BA 전체 스캔 테스트"""
    # Given: 900 프레임 영상
    # When: Stage 1 실행
    # Then: fake_probs (900,) 반환

def test_filter_suspicious_frames():
    """의심 프레임 필터링 테스트"""
    # Given: fake_probs with threshold 0.6
    # When: filter_suspicious_frames()
    # Then: 올바른 구간 검출

def test_resample_to_pia_format():
    """리샘플링 테스트"""
    # Given: 68 frames for interval
    # When: resample_to_pia_format()
    # Then: (14, 5, 224, 224, 3) 반환

def test_stage2_pia_xai():
    """Stage 2: PIA XAI 분석 테스트"""
    # Given: 14×5 리샘플된 데이터
    # When: Stage 2 실행
    # Then: XAI 결과 반환
```

### Integration Tests

```python
# tests/test_hybrid_integration.py
def test_full_pipeline():
    """전체 파이프라인 통합 테스트"""
    # Given: 테스트 영상 (00000.mp4)
    # When: explain() 실행
    # Then:
    #   - Timeline PNG 생성
    #   - Interval XAI PNGs 생성
    #   - JSON 결과 저장
```

### Expected Test Cases

| 케이스 | 입력 | 예상 결과 |
|-------|-----|---------|
| 전체 Fake | 모든 프레임 >0.6 | 1개 구간 (전체) |
| 전체 Real | 모든 프레임 <0.6 | 0개 구간 |
| 부분 Fake | 일부 프레임 >0.6 | 2-3개 구간 |
| 짧은 구간 | <14 프레임 | 패딩 후 처리 |
| 긴 구간 | >100 프레임 | 14×5 샘플링 |

---

## 🚀 Deployment Checklist

- [ ] **Phase 1 완료**
  - [ ] `HybridMMSBAPIA` 클래스 구현
  - [ ] Resampling utilities 구현
  - [ ] Timestamp matching 구현
  - [ ] Unit tests 작성 및 통과

- [ ] **Phase 2 완료**
  - [ ] `HybridVisualizer` 클래스 구현
  - [ ] Timeline visualization
  - [ ] Interval XAI visualization
  - [ ] Integration tests 통과

- [ ] **Phase 3 완료**
  - [ ] CLI script 구현
  - [ ] Documentation 작성
  - [ ] Example outputs 생성
  - [ ] Performance benchmarking

- [ ] **최종 검증**
  - [ ] 147개 테스트 샘플 분석
  - [ ] 결과 정확도 검증 (vs 기존 PIA)
  - [ ] 처리 속도 측정
  - [ ] 메모리 사용량 확인
  - [ ] Edge cases 처리 확인

---

## 📚 References

- **MMMS-BA Model**: `mobile_deepfake_detector/src/models/teacher.py`
- **PIA Model**: `mobile_deepfake_detector/src/models/pia_model.py`
- **PIA XAI**: `mobile_deepfake_detector/src/xai/pia_explainer.py`
- **PIA Visualizer**: `mobile_deepfake_detector/src/xai/pia_visualizer.py`
- **MMMS-BA Adapter**: `mobile_deepfake_detector/src/utils/mmms_ba_adapter.py`
- **Temporal Viz**: `mobile_deepfake_detector/visualize_temporal_prediction.py`

---

## 💬 Notes

1. **Resampling Quality**: 리샘플링 전략이 XAI 결과에 영향을 줄 수 있음. Uniform sampling vs interpolation 비교 필요.

2. **Threshold Tuning**: 0.6 threshold는 초기값. 실제 데이터로 최적값 탐색 권장 (0.5-0.7 범위).

3. **Phoneme Matching**: WhisperX alignment가 정확하지 않은 경우 fallback 전략 필요 (Wav2Vec2 사용).

4. **Memory Optimization**: 전체 프레임을 메모리에 로드하므로 긴 영상(>60초)은 배치 처리 고려.

5. **Interval Merging**: 너무 가까운 의심 구간(예: 1초 이내)은 병합하는 것이 효율적일 수 있음.

6. **False Positive Handling**: MMMS-BA에서 오탐된 구간도 PIA에서 재검증되므로 최종 정확도는 유지됨.

---

---

## 🔄 Implementation Notes & Future Roadmap

### Current Architecture Limitations (발견된 문제점)

**2025-11-17 분석 결과**:

이 계획(1116)은 **현재 학습된 MMMS-BA 모델(50 프레임 샘플)** 을 사용하는 XAI 파이프라인입니다.

#### 한계점

1. **NPZ 의존성**
   - 전처리 필수: `preprocess_parallel.py` 실행 필요
   - 저장 공간: ~500GB (전체 데이터셋)
   - 실시간 추론 불가능

2. **이중 처리 문제**
   ```
   영상 → preprocess_parallel.py (전체 처리) → NPZ
        → MMSBAdapter (NPZ에서 다시 로드) → MMMS-BA
   ```
   - 영상을 사실상 2번 처리하는 비효율적 구조
   - NPZ 생성: ~30초
   - NPZ 로드: ~5초
   - **총 전처리 시간**: ~35초

3. **50개 샘플 학습의 한계**
   - MMMS-BA가 50개 프레임으로만 학습됨
   - 전체 영상 정보의 일부만 활용
   - 중요한 딥페이크 구간을 놓칠 수 있음

### 헷갈렸던 부분과 해결 (Confusion & Resolution)

#### 혼란 1: "영상을 2번 처리하는 것 아닌가?"

**문제**:
- Stage 1에서 MMSBAdapter가 NPZ에서 전체 프레임을 로드
- 그런데 NPZ는 이미 `preprocess_parallel.py`가 영상을 처리해서 만든 것
- 결국 영상을 2번 처리?

**해결**:
- **맞습니다!** 현재 구조는 비효율적입니다.
- NPZ를 만들 때: 영상 → 특징 추출 (1차 처리)
- XAI 분석 시: NPZ → 다시 로드 (2차 처리)
- 이는 **현재 학습된 모델을 사용하기 위한 타협안**입니다.

#### 혼란 2: "50개 샘플로 학습한 모델이 전체 프레임을 어떻게 처리?"

**문제**:
- MMMS-BA는 50개 프레임으로 학습됨
- 근데 Stage 1에서 전체 프레임(900개)을 처리한다고?
- 입력 형식이 다른데 어떻게 가능한가?

**해결**:
- **MMMS-BA 모델 자체는 가변 길이 지원**
  ```python
  # teacher.py에서 이미 구현됨
  packed_audio = nn.utils.rnn.pack_padded_sequence(...)
  logits = model(..., frame_level=True)  # (B, T, 2)
  ```
- GRU가 `pack_padded_sequence`를 사용하므로 가변 길이 OK
- 단, **학습은 50개로 했으므로 전체 프레임에서의 성능은 검증 필요**

#### 혼란 3: "실시간 추론이 목표인가, XAI 분석이 목표인가?"

**문제**:
- 1116: NPZ 기반 XAI 분석
- 사용자 요구: 실시간 추론 (NPZ 없이)
- 목표가 불명확

**해결**:
- **두 가지는 다른 목표입니다**
  1. **1116 (현재)**: 기존 학습된 모델로 XAI 분석
  2. **1117 (미래)**: 재학습 후 실시간 추론 가능
- 1116은 **과도기적 해결책**이며, 궁극적으로는 1117로 전환 필요

### Roadmap: 1116 → 1117 전환 계획

#### Phase 1: Current State (1116) - 지금 바로 구현 가능

**목적**: 기존 학습된 MMMS-BA로 XAI 분석

```
NPZ (전처리됨, 50 프레임 샘플)
  ↓
MMSBAdapter (전체 프레임 로드)
  ↓
MMMS-BA (50 프레임 학습됨, 하지만 가변 길이 지원)
  ↓
Stage 1: 전체 타임라인 스캔 (frame_level=True)
  ↓
Stage 2: PIA XAI (의심 구간만)
```

**장점**:
- 즉시 구현 가능 (재학습 불필요)
- 기존 학습된 모델 활용
- XAI 분석 가능

**단점**:
- NPZ 전처리 필수 (~35초)
- 영상 2번 처리 (비효율)
- 50개 샘플 학습의 한계

**구현 기간**: 1-2주

#### Phase 2: Model Retraining (1117 Step 1) - 재학습

**목적**: 전체 프레임으로 MMMS-BA 재학습

```
원본 영상
  ↓
FullFrameDataset (전체 프레임 추출, 청킹)
  ↓
MMMS-BA 재학습 (300 프레임 단위)
  ↓
새로운 체크포인트: mmms_ba_full_frame.pth
```

**변경 사항**:
- `FullFrameDataset` 구현
- `train_full_frame.py` 작성
- Gradient accumulation, 작은 배치 크기
- Frame-level loss

**구현 기간**: 1주 (코드) + 1-2일 (학습)

#### Phase 3: Real-time Inference (1117 Step 2) - 실시간 추론

**목적**: NPZ 없이 영상 직접 입력

```
원본 영상
  ↓
VideoFeatureExtractor (실시간 특징 추출)
  ↓
MMMS-BA (전체 프레임 학습됨)
  ↓
Stage 1: 프레임별 예측
  ↓
Stage 2: PIA XAI
```

**장점**:
- NPZ 불필요
- 영상 1번만 처리
- 진정한 실시간 추론
- 전체 프레임 정보 활용

**구현 기간**: 3-5일

#### Phase 4: Optimization (최적화)

- GPU 메모리 최적화
- 배치 처리 최적화
- 스트리밍 지원

**구현 기간**: 1주

### Implementation Priority (우선순위)

#### 지금 당장 (1-2주)
1. ✅ **1116 구현** (현재 계획서)
   - 기존 모델로 XAI 분석 가능하게
   - NPZ 기반이지만 즉시 사용 가능

#### 단기 (1개월)
2. 🔄 **1117 Phase 2 구현** (재학습)
   - FullFrameDataset 작성
   - MMMS-BA 전체 프레임 재학습
   - 새 체크포인트 생성

#### 중기 (2개월)
3. 🎯 **1117 Phase 3 구현** (실시간 추론)
   - VideoFeatureExtractor 통합
   - NPZ 제거
   - 실시간 파이프라인 완성

### Decision Tree (의사 결정 트리)

```
Q: 지금 당장 XAI 분석이 필요한가?
├─ YES → 1116 구현 (1-2주)
│         └─ 기존 모델 사용, NPZ 기반
│
└─ NO → 재학습 후 사용해도 OK
          └─ 1117 전체 구현 (1-2개월)
              └─ 실시간 추론 가능
```

### 결론: 두 계획의 관계

**1116 (현재 계획)**:
- **현재 구현 가능한 최선**
- 기존 학습된 모델 활용
- NPZ 기반 (타협안)
- XAI 분석 목적

**1117 (미래 계획)**:
- **이상적인 최종 구조**
- 재학습 필요
- 실시간 추론
- 생산 배포 목적

**관계**:
```
1116 (지금) → 재학습 (1개월) → 1117 (미래)
  ↑                                  ↑
과도기적 해결책                    최종 목표
```

### 권장 사항

1. **단기**: 1116 먼저 구현
   - 기존 모델로 XAI 파이프라인 검증
   - 리샘플링 전략 테스트
   - 시각화 개선

2. **중기**: 1117 재학습 준비
   - FullFrameDataset 구현
   - 작은 데이터셋으로 PoC
   - 메모리/성능 검증

3. **장기**: 1117 완전 전환
   - NPZ 제거
   - 실시간 파이프라인
   - 모바일 배포

---

**작성자**: Claude Code
**최종 수정**: 2025-11-17
**버전**: 1.1
**상태**: Implementation Ready + Future Roadmap Added