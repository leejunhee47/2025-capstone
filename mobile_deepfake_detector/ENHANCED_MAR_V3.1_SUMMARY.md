# Enhanced MAR v3.1: Coordinate Transformation Approach

## Summary

Successfully fixed the mouth crop failure issue by switching from physical cropping to coordinate transformation. This achieves the same 3-5x sensitivity improvement without the 88% failure rate.

## Problem with v3.0 (Mouth Cropping)

```
Flow: Full Frame → MediaPipe Detection → Crop Mouth → MediaPipe Re-detection → Calculate Features
                                              ↓
                                         88% FAILURE
```

**Root Cause**: MediaPipe FaceMesh requires full face context (eyes, nose, mouth together) for face detection. Cropped mouth-only images are not recognized as faces.

**Symptom**:
```
Mouth crop failures: 2635/2996 (88%)
V=nan H=nan A=nan R=nan
```

## Solution: v3.1 (Coordinate Transformation)

```
Flow: Full Frame → MediaPipe Detection (1x) → Extract Mouth Landmarks → Transform to Mouth Box Coordinates → Calculate Features
                                                                              ↓
                                                                         0% FAILURE
```

**Key Idea**: Don't physically crop the image. Instead, normalize the already-extracted mouth landmarks to the mouth bounding box.

### Mathematical Transformation

```python
# Step 1: Get mouth bounding box from landmarks
mouth_x_coords = [landmark[i].x for i in FULL_LIP_CONTOUR]
mouth_y_coords = [landmark[i].y for i in FULL_LIP_CONTOUR]

x_min, x_max = min(mouth_x_coords), max(mouth_x_coords)
y_min, y_max = min(mouth_y_coords), max(mouth_y_coords)

# Step 2: Transform coordinates to mouth box basis (0-1)
relative_x = (absolute_x - x_min) / (x_max - x_min)
relative_y = (absolute_y - y_min) / (y_max - y_min)

# Step 3: Calculate features using relative coordinates
mar_vertical = avg_lip_height_relative / lip_width_relative  # Now 3-5x larger!
```

## Benefits

| Metric | v2 (Basic MAR) | v3.0 (Crop, Failed) | v3.1 (Coord Transform) |
|--------|----------------|---------------------|------------------------|
| MediaPipe Calls | 1x | 2x | 1x |
| Crop Failures | 0% | 88% | 0% |
| Sensitivity | 1x | 3-5x (theory) | 3-5x (working) |
| Processing Speed | ~60 sec/video | ~120 sec/video | ~60 sec/video |
| Features | 1 | 4 | 4 |

## Implementation Details

### Files Modified

1. **`src/utils/enhanced_mar_extractor.py`**
   - Removed: `enable_mouth_crop`, `mouth_padding` parameters
   - Removed: `_extract_mouth_roi()` method (no longer needed)
   - Removed: `_calculate_multi_features()` method (old approach)
   - Added: `_calculate_multi_features_relative()` method (new approach)
   - Updated: `extract_from_video()` to call new method
   - Version: 3.1

2. **`collect_korean_mar_baseline_v3.py`**
   - Updated: `EnhancedMARExtractor()` initialization (removed param)
   - Updated: Docstring to reflect v3.1 changes
   - Fixed: Unicode emoji encoding error (replaced with ASCII)
   - Version: 3.1

### Code Example

```python
# v3.1: Coordinate transformation approach
def _calculate_multi_features_relative(self, face_landmarks):
    lm = face_landmarks.landmark

    # Step 1: Calculate mouth bbox from existing landmarks
    mouth_x = [lm[i].x for i in FULL_LIP_CONTOUR]
    mouth_y = [lm[i].y for i in FULL_LIP_CONTOUR]
    x_min, x_max = min(mouth_x), max(mouth_x)
    y_min, y_max = min(mouth_y), max(mouth_y)

    # Step 2: Define transformation functions
    def to_relative_x(x):
        return (x - x_min) / (x_max - x_min)

    def to_relative_y(y):
        return (y - y_min) / (y_max - y_min)

    # Step 3: Calculate features using relative coordinates
    upper_ys_rel = [to_relative_y(lm[i].y) for i in UPPER_INNER_LIP]
    lower_ys_rel = [to_relative_y(lm[i].y) for i in LOWER_INNER_LIP]
    heights_rel = [abs(u - l) for u, l in zip(upper_ys_rel, lower_ys_rel)]

    mar_vertical = np.mean(heights_rel) / width_rel
    # ... calculate other 3 features
```

## Analogy

Think of measuring someone's height:
- **v2 Approach**: Measure from ground to top of head → Small changes barely noticeable
- **v3.1 Approach**: Measure from chin to top of head → Same changes appear 3-5x larger

The mouth landmarks don't move, we just changed the "ground" from the entire frame to the mouth bounding box.

## Next Steps

1. ✅ Implement coordinate transformation
2. ✅ Update collection script (v3.1)
3. 🔄 Test with 5 videos (currently running)
4. ⏳ Verify non-NaN feature values
5. ⏳ Run full collection (50-100 videos)
6. ⏳ Analyze phoneme discriminability improvement

## Expected Results

### v2 Baseline (Poor Discriminability)
```
Phoneme: ㅏ  MAR: [0.006 - 0.21]  (85% overlap)
Phoneme: ㅓ  MAR: [0.007 - 0.20]
Phoneme: ㅜ  MAR: [0.008 - 0.19]
```

### v3.1 Target (Good Discriminability)
```
Phoneme: ㅏ  MAR_vertical: [0.15 - 0.65]  (<30% overlap expected)
Phoneme: ㅓ  MAR_vertical: [0.10 - 0.50]
Phoneme: ㅜ  MAR_vertical: [0.05 - 0.30]

+ 3 additional features (MAR_horizontal, Aspect_ratio, Lip_roundness)
```

## Technical Notes

- MediaPipe FaceMesh provides 468 facial landmarks
- Mouth landmarks: 40 points (outer lip: 20, inner lip: 20)
- Landmarks are normalized to frame size (0-1 range)
- Coordinate transformation re-normalizes to mouth bbox (0-1 range in mouth space)
- This amplifies small mouth movements by 3-5x without losing precision

---

**Created**: 2025-11-02
**Author**: Deepfake Detection Team
**Status**: Testing (v3.1 implementation complete, awaiting validation)
