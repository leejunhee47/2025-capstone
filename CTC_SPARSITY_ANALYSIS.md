# CTC Sparsity Analysis - Forced Alignment Issue

## Problem Summary
The Wav2Vec2 Korean phoneme model produces **extremely sparse CTC outputs** during forced alignment, resulting in uniform 20ms phoneme durations instead of variable durations.

## Key Findings

### 1. CTC Output Pattern
```
[42, 17, 42, 7, 42, 42, 42, 37, 42, 42, 2, 42, 26, 42, 42, 22, 42, 42, 12, 42]
```
- **42 = blank token (PAD)**
- Non-blank tokens appear for only 1 frame each
- ~95% of frames are blank tokens

### 2. Merging Results
```
Merged token 17: frames 1-1 (single frame)
Merged token 7: frames 3-3 (single frame)
Merged token 37: frames 7-7 (single frame)
```
- Each phoneme token appears for exactly 1 frame
- No consecutive identical tokens to merge
- Result: All phonemes get 20ms duration (1 frame @ 50fps)

### 3. Why This Happens

The Wav2Vec2 model is doing **greedy CTC decoding** rather than proper forced alignment:

- **Expected behavior**: Phoneme tokens should span multiple consecutive frames
- **Actual behavior**: Model emits each phoneme for only 1 frame, filling rest with blanks
- **Root cause**: The model may not be trained for forced alignment, only for recognition

## Comparison with PIA

### PIA's Approach (Works)
1. Uses phonemizer for initial uniform timestamps
2. WhisperX's `align()` function with `return_char_alignments=True`
3. WhisperX internally handles CTC properly, producing variable durations

### Our Approach (Not Working)
1. Direct Wav2Vec2 forced alignment
2. CTC outputs are too sparse (1 frame per phoneme)
3. Merging doesn't help when tokens only appear once

## Solutions

### Option 1: Uniform Distribution Within Words (Recommended)
Since forced alignment isn't working properly, use WhisperX word-level timestamps:
```python
# Get word boundaries from WhisperX
words = whisperx_result["segments"][0]["words"]
for word in words:
    word_phonemes = text_to_phonemes(word["word"])
    # Distribute phonemes uniformly within word boundaries
    phoneme_duration = (word["end"] - word["start"]) / len(word_phonemes)
```

### Option 2: Use WhisperX Character Alignment
Enable WhisperX's character-level alignment like PIA:
```python
result = whisperx.align(
    transcript,
    align_model,
    metadata,
    audio,
    device,
    return_char_alignments=True  # Key parameter
)
```

### Option 3: Different Forced Alignment Model
Try a model specifically trained for Korean forced alignment, not just recognition.

## Evidence from Testing

### Random Audio Test
- Input: 1 second of random noise
- Output: 100% blank tokens (no phonemes detected)
- Confirms model is doing recognition, not alignment

### Real Audio Test
- Input: Korean speech with known phoneme sequence
- Output: ~95% blank tokens, single-frame phonemes
- Phonemes detected but not properly aligned

## Recommendation

**Don't rely on direct Wav2Vec2 forced alignment for Korean.** Instead:

1. Use WhisperX word-level timestamps as anchors
2. Distribute phonemes within word boundaries
3. This gives approximate timing that's sufficient for deepfake detection

As the PIA paper shows, even they don't use direct CTC - they use WhisperX's wrapper which handles the complexity internally.