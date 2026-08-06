# Hybrid MMMS-BA + PIA XAI Pipeline Fix Summary

**Date**: 2025-11-17
**Problem**: Using non-existent `VideoFeatureExtractor` instead of following preprocess_parallel.py pattern

## Changes Required

### 1. ✅ COMPLETED: Fix Imports and __init__

**File**: `E:\capstone\mobile_deepfake_detector\src\xai\hybrid_mmms_pia_explainer.py`

```python
# Line 26: Added cv2 import
import cv2

# Lines 64-100: Fixed __init__ method
def __init__(
    self,
    mmms_model_path: str,
    pia_model_path: str,
    config_path: str = "configs/train_teacher_korean.yaml",
    pia_config_path: str = "configs/train_pia.yaml",
    device: str = "cuda"  # REMOVED extract_all_frames parameter
):
    self.device = torch.device(device if torch.cuda.is_available() else "cpu")

    # Load configurations
    self.mmms_config = load_config(config_path)
    self.pia_config = load_config(pia_config_path)

    # Load Korean phoneme vocabulary
    with open("configs/phoneme_vocab.json", "r", encoding="utf-8") as f:
        vocab_data = json.load(f)
        self.phoneme_vocab = vocab_data["vocab"]

    # Initialize ShortsPreprocessor for Stage 1 (frames/audio/lip ONLY)
    logger.info("Initializing ShortsPreprocessor for Stage 1...")
    self.preprocessor = ShortsPreprocessor(self.mmms_config)

    # Stage 2 extractors (lazy initialization - only create when needed)
    self.phoneme_aligner = None
    self.mar_extractor = None
    self.arcface_extractor = None

    # Load MMMS-BA and PIA models...
```

### 2. ⚠️ NEEDS FIX: run_stage1_temporal_scan() - Line 165-240

**Current (WRONG)**:
```python
# Line 194: Uses non-existent feature_extractor
features = self.feature_extractor.extract_all_features(video_path)
```

**Should Be** (following preprocess_parallel.py lines 72-124):
```python
def run_stage1_temporal_scan(
    self,
    video_path: str,
    threshold: float = 0.5
) -> Dict[str, Any]:
    logger.info(f"[Stage 1] Running MMMS-BA temporal scan on video: {video_path}")

    # Extract ONLY frames, audio, lip using ShortsPreprocessor
    logger.info("  Extracting frames, audio, lip from video...")
    result = self.preprocessor.process_video(
        str(video_path),
        extract_audio=True,
        extract_lip=True
    )

    # Get extracted features
    frames = result['frames']  # (T, 224, 224, 3)
    audio = result['audio']    # (T_audio, 40)
    lip = result['lip']        # (T, 96, 96, 3)

    logger.info(f"  Extracted features: {frames.shape[0]} frames")

    video_id = Path(video_path).stem

    # Calculate timestamps using cv2 (same as preprocess_parallel.py lines 108-124)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 25.0
    total_frames = frames.shape[0]
    cap.release()

    # Create timestamps array
    timestamps = np.arange(total_frames, dtype=np.float32) / fps

    # Run MMMS-BA frame-level prediction
    logger.info(f"  Running frame-level prediction on {total_frames} frames...")
    fake_probs = self._predict_frame_level(frames, audio, lip)

    # Identify suspicious frames
    suspicious_indices = np.where(fake_probs > threshold)[0]
    suspicious_ratio = len(suspicious_indices) / total_frames * 100

    # Overall verdict
    mean_fake_prob = np.mean(fake_probs)
    overall_verdict = "fake" if mean_fake_prob > 0.5 else "real"
    overall_confidence = mean_fake_prob if overall_verdict == "fake" else 1 - mean_fake_prob

    logger.info(f"  Stage 1 Results:")
    logger.info(f"    - Total frames: {total_frames}")
    logger.info(f"    - Suspicious frames: {len(suspicious_indices)} ({suspicious_ratio:.1f}%)")
    logger.info(f"    - Overall verdict: {overall_verdict.upper()} (confidence: {overall_confidence:.2%})")

    return {
        'fake_probs': fake_probs,
        'frames': frames,  # Pass to Stage 2
        'audio': audio,
        'lip': lip,
        'timestamps': timestamps,
        'fps': fps,
        'total_frames': total_frames,
        'suspicious_indices': suspicious_indices,
        'suspicious_ratio': suspicious_ratio,
        'overall_verdict': overall_verdict,
        'overall_confidence': overall_confidence,
        'video_path': video_path,
        'video_id': video_id
    }
```

### 3. ⚠️ NEEDS FIX: run_stage2_interval_xai() - Lines 292-387

**Current (WRONG)**:
```python
# Lines 322-326: Tries to slice features that don't exist yet
interval_features = {
    'frames': features['frames'][start_frame:end_frame+1],
    'geometry': features['geometry'][start_frame:end_frame+1],  # NOT EXTRACTED YET
    'arcface': features['arcface'][start_frame:end_frame+1],      # NOT EXTRACTED YET
    'phoneme_labels': features['phoneme_labels'][start_frame:end_frame+1],  # NOT EXTRACTED YET
    'timestamps': features['timestamps'][start_frame:end_frame+1]
}
```

**Should Be** (following preprocess_parallel.py lines 97-189):
```python
def run_stage2_interval_xai(
    self,
    video_path: str,  # Changed from features dict
    stage1_result: Dict,  # Need full stage1 result
    interval: Dict,
    output_dir: Optional[str] = None
) -> Dict[str, Any]:
    interval_id = interval['interval_id']
    logger.info(f"[Stage 2] Running PIA XAI on interval {interval_id}: "
               f"{interval['start_time']:.1f}s - {interval['end_time']:.1f}s")

    # Extract interval frame range
    start_frame = interval['start_frame']
    end_frame = interval['end_frame']

    # Slice existing frames from Stage 1
    interval_frames = stage1_result['frames'][start_frame:end_frame+1]
    interval_timestamps = stage1_result['timestamps'][start_frame:end_frame+1]
    num_frames = len(interval_frames)

    # === Lazy Initialize Stage 2 Extractors (ONLY if not already initialized) ===

    # 1. Phoneme Aligner
    if self.phoneme_aligner is None:
        logger.info("  Initializing HybridPhonemeAligner (first-time only)...")
        self.phoneme_aligner = HybridPhonemeAligner(
            whisper_model="base",
            device="cuda",
            compute_type="float16"
        )

    # 2. MAR Extractor
    if self.mar_extractor is None:
        logger.info("  Initializing EnhancedMARExtractor (first-time only)...")
        self.mar_extractor = EnhancedMARExtractor()

    # 3. ArcFace Extractor
    if self.arcface_extractor is None:
        logger.info("  Initializing ArcFaceExtractor (first-time only)...")
        self.arcface_extractor = ArcFaceExtractor(device="cuda", model_name="buffalo_l")

    # === Extract Features for THIS INTERVAL ONLY ===

    # 1. Phoneme alignment for interval
    logger.info(f"  Extracting phonemes for interval {interval_id}...")
    try:
        alignment = self.phoneme_aligner.align_video(video_path)

        # Filter phonemes to interval time range
        phoneme_intervals = [
            {'phoneme': p, 'start': s, 'end': e}
            for p, (s, e) in zip(alignment['phonemes'], alignment['intervals'])
            if interval['start_time'] <= s <= interval['end_time'] or
               interval['start_time'] <= e <= interval['end_time']
        ]

        # Match phonemes to interval frames
        phoneme_labels = match_phoneme_to_frames(phoneme_intervals, interval_timestamps)
    except Exception as e:
        logger.warning(f"Phoneme alignment failed for interval {interval_id}: {e}")
        phoneme_labels = np.array(['<sil>'] * num_frames, dtype=object)

    # 2. MAR extraction for interval (following preprocess_parallel.py lines 149-167)
    logger.info(f"  Extracting MAR for interval {interval_id}...")
    try:
        mar_result = self.mar_extractor.extract_from_video(video_path, max_frames=num_frames)
        geometry = np.array(mar_result['mar_vertical']).reshape(-1, 1)  # (T, 1)

        # Slice to interval frames
        geometry = geometry[start_frame:end_frame+1]
    except Exception as e:
        logger.warning(f"MAR extraction failed for interval {interval_id}: {e}")
        geometry = np.zeros((num_frames, 1), dtype=np.float32)

    # 3. ArcFace extraction for interval (following preprocess_parallel.py lines 169-189)
    logger.info(f"  Extracting ArcFace for interval {interval_id}...")
    try:
        arcface_full = self.arcface_extractor.extract_from_video(
            video_path,
            max_frames=stage1_result['total_frames'],
            show_progress=False
        )  # (T_full, 512)

        # Slice to interval frames
        arcface = arcface_full[start_frame:end_frame+1]
    except Exception as e:
        logger.warning(f"ArcFace extraction failed for interval {interval_id}: {e}")
        arcface = np.zeros((num_frames, 512), dtype=np.float32)

    # === Now proceed with PIA XAI analysis ===

    # Convert phoneme labels to interval format
    phonemes = get_interval_phoneme_dict(
        phoneme_labels=phoneme_labels,
        timestamps=interval_timestamps
    )

    # Resample frames to PIA 14×5 format
    resampled_frames, matched_phonemes = resample_frames_to_pia_format(
        frames=interval_frames,
        timestamps=interval_timestamps,
        phonemes=phonemes,
        target_phonemes=14,
        frames_per_phoneme=5
    )

    # Resample geometry and arcface to 14×5
    resampled_geometry = self._resample_features_to_grid(
        geometry, interval_timestamps, phonemes, 14, 5
    )
    resampled_arcface = self._resample_features_to_grid(
        arcface, interval_timestamps, phonemes, 14, 5
    )

    # Convert to tensors
    geoms_tensor = torch.from_numpy(resampled_geometry).float().unsqueeze(0)
    imgs_tensor = torch.from_numpy(resampled_frames).float().unsqueeze(0)
    arcs_tensor = torch.from_numpy(resampled_arcface).float().unsqueeze(0)
    mask_tensor = torch.ones(1, 14, 5).bool()

    # Run PIA XAI analysis
    xai_result = self.pia_explainer.explain(
        geoms=geoms_tensor,
        imgs=imgs_tensor,
        arcs=arcs_tensor,
        mask=mask_tensor,
        phonemes=matched_phonemes,
        timestamps=interval_timestamps
    )

    # Save visualization if requested
    if output_dir:
        output_path = Path(output_dir) / f"interval_{interval_id}_xai.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        self.pia_visualizer.visualize_full_analysis(
            xai_result=xai_result,
            output_path=str(output_path),
            video_id=f"interval_{interval_id}"
        )
        logger.info(f"    Saved visualization to {output_path}")

    return {
        'interval_id': interval_id,
        'interval_info': interval,
        'pia_xai': xai_result
    }
```

### 4. ⚠️ NEEDS FIX: run_hybrid_pipeline() - Line 502

**Current (WRONG)**:
```python
# Line 502: Passes features dict
interval_xai = self.run_stage2_interval_xai(
    features=stage1_result['features'],
    interval=interval,
    output_dir=output_dir
)
```

**Should Be**:
```python
interval_xai = self.run_stage2_interval_xai(
    video_path=video_path,  # Pass video path
    stage1_result=stage1_result,  # Pass full stage1 result
    interval=interval,
    output_dir=output_dir
)
```

### 5. ⚠️ NEEDS FIX: Stage1Scanner.__init__() - Line 657

**Current (WRONG)**:
```python
# Line 657: Passes extract_all_frames parameter
self.hybrid_pipeline = HybridMMSBAPIA(
    mmms_model_path=model_path,
    pia_model_path="dummy",
    config_path=config_path,
    device=device,
    extract_all_frames=True  # REMOVE THIS
)
```

**Should Be**:
```python
self.hybrid_pipeline = HybridMMSBAPIA(
    mmms_model_path=model_path,
    pia_model_path="dummy",
    config_path=config_path,
    device=device
)
```

### 6. ⚠️ NEEDS FIX: Stage2Analyzer - Lines 932-941 and 982

**Line 932-941: Remove extract_all_frames**:
```python
self.hybrid_pipeline = HybridMMSBAPIA(
    mmms_model_path="dummy",
    pia_model_path=pia_model_path,
    config_path=pia_config_path,
    pia_config_path=pia_config_path,
    device=device
    # REMOVED: extract_all_frames=True
)
```

**Line 982: Change from feature_extractor to video_path**:
```python
# WRONG:
features = self.hybrid_pipeline.feature_extractor.extract_all_features(video_path)

# CORRECT:
# Just pass video_path directly to run_stage2_interval_xai
# The method will handle extraction internally
```

### 7. ⚠️ NEEDS FIX: main() function - Lines 1686-1689

**Remove extract_all_frames parameter**:
```python
# Lines 1686-1689
pipeline = HybridMMSBAPIA(
    mmms_model_path=args.mmms_model,
    pia_model_path=args.pia_model,
    device=args.device
    # REMOVED: extract_all_frames=args.extract_all_frames
)
```

**Also remove from argparse** (line 1679):
```python
# DELETE THIS LINE:
parser.add_argument('--extract-all-frames', action='store_true', help='Extract all frames (slower)')
```

## Implementation Pattern

The corrected implementation follows `preprocess_parallel.py` exactly:

1. **Stage 1**: Use `ShortsPreprocessor` to extract frames/audio/lip ONLY
2. **Stage 2**: Lazy-load extractors on first use
3. **Per-Interval**: Extract phoneme/MAR/ArcFace ONLY for that interval's frames

## Success Criteria

- [ ] No references to `VideoFeatureExtractor`
- [ ] `ShortsPreprocessor` used in Stage 1
- [ ] Lazy initialization for Stage 2 extractors
- [ ] Phoneme/MAR/ArcFace extracted per-interval
- [ ] No `extract_all_frames` parameter anywhere
- [ ] Code matches `preprocess_parallel.py` pattern

## File Locations

- **Main File**: `E:\capstone\mobile_deepfake_detector\src\xai\hybrid_mmms_pia_explainer.py`
- **Reference**: `E:\capstone\preprocess_parallel.py` (lines 97-189)
- **Plans**: `E:\capstone\mobile_deepfake_detector\plans\1116_hybrid_mmms_ba_pia_xai_pipeline.md`