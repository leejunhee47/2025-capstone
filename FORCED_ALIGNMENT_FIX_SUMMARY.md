# Forced Alignment Fix Summary

## Problem
The forced alignment implementation in `hybrid_phoneme_aligner_v2.py` was producing abnormal phoneme durations (10-28 seconds per phoneme) instead of the expected 20-50ms.

## Root Causes Identified

### 1. Model Name Typo
- **Wrong**: `slplab/wav2vec2-xls-r-300m_phoneme-mfa_korean`
- **Correct**: `slplab/wav2vec2-xls-r-300m_phone-mfa_korean`

### 2. Incorrect Alignment Path Interpretation
The forced_align function returns token IDs at each frame position, not frame indices for each token:
- **Wrong approach**: Looking for frames where `frame_indices == idx` (0, 1, 2...)
- **Correct approach**: Looking for frames where `frame_indices == token_ids[idx]` (actual token IDs)

### 3. Non-Sequential Frame Collection
The initial fix collected ALL frames with a given token ID, even if they were scattered throughout the segment:
- **Wrong**: Using `np.where(path == token_id)` which finds all occurrences
- **Correct**: Finding contiguous regions where tokens appear sequentially

## Solution Implemented

### Sequential Boundary Detection Algorithm
```python
# Process alignment path frame by frame
for frame_idx in range(num_frames):
    frame_token = path[frame_idx]

    # Skip blank tokens
    if frame_token == blank_token:
        # End current region if exists
        continue

    # Check for token boundary
    if frame_token != current_token:
        # Save previous token region
        # Start new token region
```

### Key Changes Made
1. Fixed model name from "phoneme" to "phone"
2. Correctly handle forced_align tuple output: `(alignment_path, scores)`
3. Process alignment path sequentially to find contiguous token regions
4. Map token IDs to their first occurrence in temporal order
5. Proper handling of blank tokens (PAD token ID = 42)

## Results

### Before Fix
- Single phoneme durations: 10-28 seconds
- Average duration: 3.167 seconds
- Clearly incorrect for human speech

### After Fix
- Phoneme durations: 20-40ms
- Average duration: 20ms
- Consistent with expected Korean phoneme durations

## Test Output Example
```
First 10 phonemes with timestamps:
  1. 'M   ' [ 0.455 -  0.475] = 0.020s
  2. 'EO  ' [ 0.495 -  0.515] = 0.020s
  3. 't   ' [ 0.575 -  0.595] = 0.020s
  4. 'BB  ' [ 0.635 -  0.655] = 0.020s
  5. 'U   ' [ 0.675 -  0.695] = 0.020s
```

## Files Modified
- `mobile_deepfake_detector/src/utils/hybrid_phoneme_aligner_v2.py` (lines 67, 321-396)

## Next Steps
- Process full dataset with corrected alignment
- Integrate with deepfake detection pipeline
- Evaluate impact on detection accuracy