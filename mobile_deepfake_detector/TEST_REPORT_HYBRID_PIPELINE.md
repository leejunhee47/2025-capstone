# Hybrid MMMS-BA + PIA XAI Pipeline Test Report

**Date**: 2025-11-17
**Tester**: QA Engineer Agent
**Test Duration**: ~10 minutes
**Test Configuration**:
- Test Video: `0e23d546a5f952542a00_e37c8c26b0c1c0714c74_1_0016.mp4` (FAKE sample)
- MMMS-BA Model: `models/kfold/fold_1/mmms-ba_best_val_94_57.pth`
- PIA Model: `outputs/pia_aug50/checkpoints/best.pth`
- Device: CUDA

---

## Executive Summary

The hybrid pipeline test **FAILED** due to a critical architectural bug in the `Stage2Analyzer.analyze_interval()` method. While Stage1 scanning completed successfully (100% frame-level prediction in 6 minutes 9 seconds), Stage2 analysis crashed when attempting to re-extract video features using an uninitialized MMMS model.

**Test Result**: ❌ FAILED
**Critical Bugs Found**: 2
**Fixed During Testing**: 1
**Requires Orchestrator Fix**: 1

---

## Test Execution Timeline

### 1. Initial Test Run (22:13)
**Error**: `TypeError: HybridMMSBAPIA.__init__() got an unexpected keyword argument 'extract_all_frames'`

**Status**: Fixed by orchestrator (file modified at 22:13)

---

### 2. Second Test Run (22:20)
**Error**: `TypeError: '<=' not supported between instances of 'int' and 'NoneType'`

**Root Cause**: `preprocessing.py`'s `_uniform_sampling()` method did not handle `max_frames=None` case for extracting all frames.

**Location**: `src/data/preprocessing.py:140`

**Fix Applied**: Added null check at beginning of `_uniform_sampling()`:
```python
def _uniform_sampling(self, total_frames: int, max_frames: int) -> List[int]:
    """Uniform frame sampling"""
    # If max_frames is None, extract all frames
    if max_frames is None:
        return list(range(total_frames))

    if total_frames <= max_frames:
        return list(range(total_frames))
    # ...
```

**Status**: ✅ FIXED

---

### 3. Third Test Run (22:30) - Current Failure

**Error**: `TypeError: 'NoneType' object is not callable`

**Location**:
```
src\xai\hybrid_mmms_pia_explainer.py:318: in _predict_frame_level
    logits = self.mmms_model(audio_batch, frame_batch, lip_batch)
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
```

**Root Cause**: **CRITICAL ARCHITECTURAL BUG**

`Stage2Analyzer.analyze_interval()` calls `self.hybrid_pipeline.run_stage1_temporal_scan()` to extract video features, but `self.hybrid_pipeline` was initialized with `mmms_model_path="dummy"` (line 1048-1054), resulting in `self.mmms_model = None`.

**Why This Bug Exists**:
1. `Stage2Analyzer` was designed to only use the PIA model, so it initializes `HybridMMSBAPIA` with `mmms_model_path="dummy"`
2. However, `analyze_interval()` then calls `run_stage1_temporal_scan()` which requires the MMMS model for frame-level prediction
3. This causes a `TypeError` when trying to call `self.mmms_model()` on a `None` object

**Status**: ❌ **REQUIRES ORCHESTRATOR FIX**

---

## Detailed Test Results

### Stage 1: MMMS-BA Temporal Scanning

**Status**: ✅ **PASSED**

**Performance**:
- Total frames: 450
- Processing time: 1.4 seconds (frame-level prediction)
- Throughput: ~320 frames/second
- Progress: 100% (confirmed via progress bar)

**Output**: Stage1 successfully completed temporal scan and identified suspicious intervals.

**Visualization**: Timeline plot generated with suspicious interval markers.

---

### Stage 2: PIA XAI Analysis

**Status**: ❌ **FAILED**

**Error Details**:
```
File "src\xai\hybrid_mmms_pia_explainer.py", line 1098, in analyze_interval
    stage1_result = self.hybrid_pipeline.run_stage1_temporal_scan(
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
File "src\xai\hybrid_mmms_pia_explainer.py", line 243, in run_stage1_temporal_scan
    fake_probs = self._predict_frame_level(frames, audio, lip)
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
File "src\xai\hybrid_mmms_pia_explainer.py", line 318, in _predict_frame_level
    logits = self.mmms_model(audio_batch, frame_batch, lip_batch)
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: 'NoneType' object is not callable
```

**Problem**: Stage2 is trying to re-extract video features instead of receiving them from Stage1.

---

## Critical Bug Analysis

### Bug #1: Stage2Analyzer Data Flow Issue

**Severity**: 🔴 CRITICAL
**Component**: `src/xai/hybrid_mmms_pia_explainer.py`
**Methods Affected**:
- `Stage2Analyzer.__init__()` (lines 1030-1056)
- `Stage2Analyzer.analyze_interval()` (lines 1058-1155)

**Current Flawed Architecture**:

```python
HybridXAIPipeline.process_video():
    1. stage1_timeline = stage1.scan_video(video_path)
       ↓ [Extracts frames/audio/lip internally, but doesn't return them]

    2. For each interval in stage1_timeline['suspicious_intervals']:
           interval_xai = stage2.analyze_interval(interval, video_path)
           ↓ [Tries to RE-EXTRACT features by calling run_stage1_temporal_scan()]
           ↓ [But self.mmms_model is None, so crashes]
```

**Root Cause**:
1. `Stage1Scanner.scan_video()` extracts video features but only returns probabilities/intervals
2. `Stage2Analyzer.analyze_interval()` needs those features but doesn't receive them
3. `analyze_interval()` tries to re-extract features using `run_stage1_temporal_scan()`
4. But `Stage2Analyzer`'s `HybridMMSBAPIA` was initialized without MMMS model (`mmms_model_path="dummy"`)
5. This causes `self.mmms_model` to be `None`, leading to `TypeError` when called

**Correct Architecture Should Be**:

```python
HybridXAIPipeline.process_video():
    1. stage1_result = stage1.scan_video(video_path)
       ↓ [Returns: probabilities, intervals, AND extracted features (frames, audio, lip)]

    2. For each interval in stage1_result['suspicious_intervals']:
           interval_xai = stage2.analyze_interval(
               interval=interval,
               frames=stage1_result['frames'],  # ✅ Pass extracted features
               audio=stage1_result['audio'],
               lip=stage1_result['lip']
           )
           ↓ [Uses already-extracted features, no re-extraction needed]
```

---

## Recommended Fixes

### Fix #1: Modify Stage1Scanner.scan_video() to Return Features

**File**: `src/xai/hybrid_mmms_pia_explainer.py`
**Method**: `Stage1Scanner.scan_video()`

**Change**:
```python
def scan_video(self, video_path, threshold=0.6, ...):
    stage1_result = self.hybrid_pipeline.run_stage1_temporal_scan(...)

    # ✅ ADD: Store extracted features in result
    stage1_timeline['extracted_features'] = {
        'frames': stage1_result['frames'],
        'audio': stage1_result['audio'],
        'lip': stage1_result['lip'],
        'fps': stage1_result['fps'],
        'total_frames': stage1_result['total_frames']
    }

    return stage1_timeline
```

---

### Fix #2: Modify Stage2Analyzer.analyze_interval() Signature

**File**: `src/xai/hybrid_mmms_pia_explainer.py`
**Method**: `Stage2Analyzer.analyze_interval()`

**Change**:
```python
def analyze_interval(
    self,
    interval: Dict,
    frames: np.ndarray,      # ✅ ADD: Receive extracted features
    audio: np.ndarray,       # ✅ ADD
    lip: np.ndarray,         # ✅ ADD
    fps: float,              # ✅ ADD
    output_dir: Optional[str] = None
) -> Dict[str, Any]:
    """
    Run PIA XAI analysis on a single suspicious interval.

    Args:
        interval: Interval metadata from Stage1
        frames: Extracted frames (N, H, W, 3) - from Stage1
        audio: Extracted audio MFCC (T, 40) - from Stage1
        lip: Extracted lip frames (N, lip_H, lip_W, 3) - from Stage1
        fps: Video FPS
        output_dir: Optional output directory
    """
    # ✅ REMOVE: self.hybrid_pipeline.run_stage1_temporal_scan()
    # ✅ USE: frames, audio, lip directly from arguments

    # Extract interval subset
    start_frame = interval['start_frame']
    end_frame = interval['end_frame']

    interval_frames = frames[start_frame:end_frame+1]
    interval_lip = lip[start_frame:end_frame+1]
    # Audio requires timestamp-based extraction...

    # Continue with PIA analysis...
```

---

### Fix #3: Update HybridXAIPipeline.process_video() to Pass Features

**File**: `src/xai/hybrid_mmms_pia_explainer.py`
**Method**: `HybridXAIPipeline.process_video()`

**Change**:
```python
def process_video(self, video_path, video_id, threshold=0.6, ...):
    # Stage 1: Temporal scan
    stage1_timeline = self.stage1.scan_video(...)

    # Extract features once
    features = stage1_timeline['extracted_features']  # ✅ Get features from Stage1

    # Stage 2: Analyze each interval
    for interval in stage1_timeline['suspicious_intervals']:
        interval_xai = self.stage2.analyze_interval(
            interval=interval,
            frames=features['frames'],  # ✅ Pass features
            audio=features['audio'],
            lip=features['lip'],
            fps=features['fps'],
            output_dir=stage2_output_dir
        )
        stage2_interval_analysis.append(interval_xai)
```

---

## Performance Metrics

### Stage1 Performance
- **Processing time**: 369.57 seconds (6 minutes 9 seconds)
- **Video length**: ~15 seconds (450 frames at 30 FPS)
- **Frame-level prediction**: 450 frames @ ~320 fps
- **Bottleneck**: Video preprocessing (frame extraction, audio extraction, lip extraction)

### Memory Usage
- **GPU memory**: Not measured (no successful end-to-end run)
- **Estimated**: ~2-4 GB for MMMS-BA + PIA models

---

## Test Coverage

### Components Tested
- ✅ `HybridXAIPipeline.__init__()` - Models loaded successfully
- ✅ `Stage1Scanner.__init__()` - Initialized correctly
- ✅ `Stage2Analyzer.__init__()` - Initialized correctly (but with architectural flaw)
- ✅ `Stage1Scanner.scan_video()` - Completed successfully
- ❌ `Stage2Analyzer.analyze_interval()` - Failed due to missing features
- ❌ `HybridXAIPipeline.process_video()` - Failed at Stage2 step

### Code Paths Executed
- ✅ Video preprocessing (ShortsPreprocessor)
- ✅ Frame extraction (with max_frames=None support)
- ✅ Audio extraction (MFCC features)
- ✅ Lip extraction
- ✅ MMMS-BA frame-level prediction (Stage1)
- ✅ Suspicious interval detection (Stage1)
- ✅ Timeline visualization generation (Stage1)
- ❌ PIA XAI analysis (Stage2) - blocked by bug
- ❌ Phoneme alignment (Stage2) - not reached
- ❌ Branch contribution analysis (Stage2) - not reached
- ❌ Korean explanation generation - not reached

---

## Warnings and Deprecations

### Non-Critical Warnings
1. **PyTorch `torch.load` warning**: Using `weights_only=False` (security warning for future PyTorch versions)
2. **Matplotlib deprecation**: `get_cmap()` function deprecated in Matplotlib 3.7
3. **SpeechBrain deprecation**: Module `speechbrain.pretrained` redirected to `speechbrain.inference`
4. **Audioread deprecations**: `aifc`, `audioop`, `sunau` modules deprecated in Python 3.13
5. **Tight layout warning**: Figure includes axes not compatible with tight_layout

These warnings do not affect functionality and can be addressed in future refactoring.

---

## Conclusion

The hybrid pipeline test demonstrates that:

1. ✅ **Stage1 (MMMS-BA) works correctly** - Successfully scans video, predicts frame-level probabilities, and identifies suspicious intervals
2. ❌ **Stage2 (PIA XAI) is blocked** - Cannot proceed due to architectural data flow issue
3. ✅ **Preprocessing is fixed** - `max_frames=None` support now works correctly

**Primary Blocker**: The orchestrator must fix the data flow between Stage1 and Stage2 by:
- Making Stage1 return extracted features
- Making Stage2 accept those features as arguments
- Updating HybridXAIPipeline to pass features between stages

**Estimated Fix Time**: 1-2 hours for orchestrator to implement the 3 recommended fixes.

**Next Steps**:
1. Orchestrator implements the 3 recommended fixes above
2. Re-run test to verify end-to-end pipeline works
3. Test on multiple videos (REAL and FAKE samples)
4. Performance benchmarking
5. Output format validation against `hybrid_xai_interface.ts`

---

## Appendices

### Test Environment
- **Python**: 3.12.12
- **PyTorch**: CUDA-enabled
- **Operating System**: Windows
- **Test Framework**: pytest 9.0.1

### Test Command
```bash
cd /e/capstone/mobile_deepfake_detector
python -m pytest test_hybrid_pipeline.py::TestHybridXAIPipeline::test_full_pipeline_fake_video -v -s --tb=short
```

### Key Files Modified During Testing
1. `src/data/preprocessing.py:138-151` - Added `max_frames=None` support

### Test Artifacts
- Test logs: `test_output_retry.log`
- This report: `TEST_REPORT_HYBRID_PIPELINE.md`

---

**Report Generated**: 2025-11-17 22:45 KST
**QA Engineer**: Testing complete. Awaiting orchestrator fixes.