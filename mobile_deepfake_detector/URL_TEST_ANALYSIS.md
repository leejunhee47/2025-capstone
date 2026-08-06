# YouTube Shorts Model Test Analysis

**Test Date**: 2025-10-15 20:26:40
**Model**: MMMS-BA Teacher Model (Korean Deepfake Dataset)
**Checkpoint**: `models/checkpoints/korean/best.pth`
**Test Set**: 15 YouTube Shorts (10 fake, 5 real)

---

## Executive Summary

The trained model showed **severe performance degradation** when tested on real YouTube Shorts:

- **AUC: 28.00%** (Primary Metric) - Significantly worse than random (50%)
- **Accuracy: 26.67%** - Worse than random guessing
- **Precision: 0.00%** - Cannot detect ANY fake videos correctly
- **Recall: 0.00%** - Missed ALL 10 fake videos
- **F1 Score: 0.00%**

### Confusion Matrix
```
              Predicted
           Real    Fake
Actual
Real      4       1       (4/5 = 80% correct)
Fake      10      0       (0/10 = 0% correct)
```

**Critical Finding**: The model is extremely biased towards predicting "REAL" with very high confidence (78-99%), even for actual deepfake videos.

---

## Performance Breakdown

### Real Videos (5 total)
- **Correct: 4/5 (80.00%)**
- **Incorrect: 1/5 (20.00%)**

| Video ID | True Label | Predicted | Confidence | Correct |
|----------|------------|-----------|------------|---------|
| real_youtube_001 | REAL | REAL | 99.91% | ✓ |
| real_youtube_002 | REAL | REAL | 96.38% | ✓ |
| real_youtube_003 | REAL | FAKE | **78.78%** | ✗ |
| real_youtube_004 | REAL | REAL | 84.63% | ✓ |
| real_youtube_005 | REAL | REAL | 84.80% | ✓ |

**Analysis**: Model performs reasonably well on real videos (80% accuracy), but with one false positive.

### Fake Videos (10 total)
- **Correct: 0/10 (0.00%)**
- **Incorrect: 10/10 (100.00%)**

| Video ID | True Label | Predicted | Confidence | Fake Probability |
|----------|------------|-----------|------------|------------------|
| fake_youtube_001 | FAKE | REAL | 99.86% | 0.14% |
| fake_youtube_002 | FAKE | REAL | 99.97% | 0.03% |
| fake_youtube_003 | FAKE | REAL | 78.55% | 21.45% |
| fake_youtube_004 | FAKE | REAL | 85.92% | 14.08% |
| fake_youtube_005 | FAKE | REAL | 97.35% | 2.65% |
| fake_youtube_006 | FAKE | REAL | 92.63% | 7.37% |
| fake_youtube_007 | FAKE | REAL | 90.55% | 9.45% |
| fake_youtube_008 | FAKE | REAL | 99.81% | 0.19% |
| fake_youtube_009 | FAKE | REAL | 99.97% | 0.03% |
| fake_youtube_010 | FAKE | REAL | 98.16% | 1.84% |

**Analysis**: Model completely fails to detect deepfakes, classifying ALL 10 fake videos as REAL with extremely high confidence.

---

## Root Cause Analysis

### 1. **Severe Domain Gap**

The model was trained on the **Korean Deepfake Dataset (KoDF)** which consists of:
- Studio-quality Korean face swaps
- Controlled lighting and environments
- High-resolution source material
- Limited post-processing (filters/effects)

However, real **YouTube Shorts** have drastically different characteristics:
- Heavy compression (YouTube video encoding)
- Various aspect ratios and resolutions
- Beauty filters and real-time effects
- Dynamic lighting and movement
- Different deepfake generation methods (potentially more advanced)
- Platform-specific video processing artifacts

### 2. **Distribution Shift in Training Data**

The KoDF dataset is **severely imbalanced**:
- **84% Fake** videos
- **16% Real** videos

This created a model bias towards predicting "fake" during training, but the **domain shift** reversed this behavior when encountering YouTube Shorts. The model likely learned to associate:
- **High-quality studio features → FAKE**
- **Compressed/filtered features → REAL**

This explains why YouTube deepfakes (which have platform compression) are classified as REAL.

### 3. **Possible Feature Distribution Collapse**

Looking at the confidence scores:
- 7/10 fake videos predicted as REAL with >95% confidence
- 4/5 real videos predicted as REAL with >84% confidence

The model's features may have collapsed to a single cluster in the embedding space when processing YouTube Shorts, making it unable to distinguish between real and fake.

### 4. **Preprocessing Pipeline Mismatch**

The preprocessing was designed for the KoDF dataset:
- MFCC audio features (40 coefficients, 16kHz)
- Frame extraction (224x224, uniform sampling)
- Lip region extraction (96x96, Haar Cascade face detection)

YouTube Shorts may have:
- Different audio characteristics (music, voice filters)
- More aggressive compression affecting MFCC patterns
- Makeup/filters affecting lip detection
- Fast movements affecting frame sampling

---

## Key Observations

### Pattern 1: Extremely High Confidence on Wrong Predictions
- 9/10 fake videos were classified as REAL with 85-99% confidence
- This suggests the model is **not uncertain** but rather **confidently wrong**

### Pattern 2: Foreign vs Korean Deepfakes
- `fake_youtube_003` (외국인): 78.55% REAL, 21.45% FAKE
- `fake_youtube_004` (외국인): 85.92% REAL, 14.08% FAKE

The foreign (non-Korean) deepfakes showed slightly lower confidence and higher fake probabilities (21.45% and 14.08%), suggesting the model may be slightly less biased on non-Korean faces. However, it still misclassified both.

### Pattern 3: Only One False Positive
- `real_youtube_003`: Classified as FAKE (78.78%)

This is the only real video misclassified. It would be valuable to inspect this video to understand what features triggered a "fake" prediction.

---

## Implications for Mobile App Development

### Critical Blocker
This result is a **critical blocker** for the mobile app project:
1. **Current model is unusable** for real-world YouTube Shorts detection
2. **28% AUC** is worse than a coin flip (50%)
3. **0% recall on fakes** means the app would miss every deepfake

### Required Actions

#### Option 1: Fine-tune on Real YouTube Shorts Data (Recommended)
- Collect 500-1000 real YouTube Shorts (mix of real and deepfake)
- Split: 70% train, 15% val, 15% test
- Fine-tune the existing model on this data
- Use data augmentation to match YouTube Shorts characteristics:
  - Add compression artifacts
  - Apply filters and color adjustments
  - Add audio distortion

**Estimated Effort**: 2-3 weeks (1 week data collection, 1-2 weeks fine-tuning)

#### Option 2: Domain Adaptation Techniques
- Use Unsupervised Domain Adaptation (UDA) methods:
  - DANN (Domain Adversarial Neural Network)
  - CORAL (Correlation Alignment)
  - MMD (Maximum Mean Discrepancy)
- Train domain classifier to make features domain-invariant

**Estimated Effort**: 2-3 weeks (research + implementation)

#### Option 3: Collect More Diverse Training Data
- Augment KoDF dataset with:
  - Compressed versions (YouTube-level compression)
  - Applied filters (beauty filters, color grading)
  - Different aspect ratios (vertical video)
  - Audio augmentation (background music, voice effects)
- Retrain from scratch

**Estimated Effort**: 3-4 weeks (preprocessing + retraining)

#### Option 4: Ensemble with Additional Models
- Train separate models on:
  - KoDF dataset (existing)
  - YouTube Shorts dataset (new)
  - FakeAVCeleb dataset (existing, Western faces)
- Use weighted ensemble voting

**Estimated Effort**: 4-5 weeks (new model training + ensemble)

---

## Recommended Next Steps

### Immediate (Week 1)
1. **Manual inspection of test videos**:
   - Watch all 15 videos to understand visual characteristics
   - Identify common patterns in misclassified deepfakes
   - Document differences between KoDF and YouTube Shorts

2. **Feature analysis**:
   - Visualize feature embeddings (t-SNE/UMAP)
   - Check if KoDF and YouTube Shorts form separate clusters
   - Analyze attention weights to see what the model is focusing on

3. **Failure mode analysis**:
   - Inspect `fake_youtube_003` (21.45% fake prob) - closest to detection
   - Inspect `real_youtube_003` (78.78% fake prob) - false positive
   - Compare their preprocessing outputs with correctly classified videos

### Short-term (Week 2-3)
4. **Quick wins - Data augmentation**:
   - Re-preprocess KoDF dataset with YouTube-like compression
   - Add filters and color adjustments during training
   - Retrain and test on the same 15 URLs

5. **Start collecting YouTube Shorts dataset**:
   - Download 100-200 YouTube Shorts for quick experiments
   - Create a balanced dataset (50% real, 50% fake)
   - Test fine-tuning on a small subset

### Medium-term (Week 4-6)
6. **Implement fine-tuning pipeline**:
   - Freeze early layers, fine-tune later layers
   - Use lower learning rate (1e-5 to 1e-6)
   - Monitor validation metrics on YouTube Shorts

7. **Model diagnostics**:
   - Implement Grad-CAM visualization
   - Check which features the model relies on
   - Verify tri-modal attention is working correctly

---

## Technical Recommendations

### Preprocessing Improvements
```python
# Add YouTube-like compression simulation during training
def youtube_compression_augmentation(video):
    # Simulate H.264 compression
    encode_param = [cv2.IMWRITE_JPEG_QUALITY, 70]  # Lower quality
    _, encoded = cv2.imencode('.jpg', video, encode_param)
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return decoded

# Add audio augmentation for YouTube-like artifacts
def audio_compression_augmentation(audio, sr=16000):
    # Add background noise
    noise = np.random.normal(0, 0.005, audio.shape)
    audio_noisy = audio + noise

    # Simulate MP3 compression
    # (Implementation using scipy or pydub)
    return audio_noisy
```

### Training Strategy
```python
# Fine-tuning configuration
fine_tune_config = {
    'learning_rate': 1e-5,  # 100x lower than initial training
    'freeze_early_layers': True,
    'epochs': 10,
    'batch_size': 8,
    'early_stopping_patience': 3
}

# Weighted loss to handle distribution shift
class_weights = torch.tensor([1.0, 2.0])  # Give more weight to fake class
criterion = nn.CrossEntropyLoss(weight=class_weights)
```

### Evaluation Protocol
```python
# Test on multiple domains
test_sets = {
    'kodf_test': kodf_test_loader,
    'youtube_shorts': youtube_shorts_loader,
    'tiktok': tiktok_loader
}

for domain, loader in test_sets.items():
    metrics = evaluate_model(model, loader)
    print(f"{domain}: AUC={metrics['auc']:.2%}, Acc={metrics['acc']:.2%}")
```

---

## Conclusion

The current model trained on the Korean Deepfake Dataset (KoDF) **cannot generalize to real YouTube Shorts** due to severe domain shift. With 0% recall on fake videos and 28% AUC, the model is **not production-ready** for the mobile application.

**Critical Decision Point**: The project timeline (2 months remaining) requires a quick pivot to address this issue. The recommended path is **Option 1: Fine-tune on Real YouTube Shorts Data**, which offers the fastest route to a working prototype.

**Alternative Strategy**: If collecting YouTube Shorts data is too time-consuming, consider focusing the app on **KoDF-style deepfakes** (studio quality Korean deepfakes) and clearly communicate this limitation to users, positioning the app as a "Korean Deepfake Detection Tool" rather than a general YouTube Shorts detector.

However, this significantly reduces the app's real-world utility, as most viral deepfakes circulate on platforms like YouTube Shorts, TikTok, and Instagram Reels - not in studio environments.

---

## Appendix: Full Test Results

### Misclassified Videos (11/15)

#### False Negatives (10 fake videos predicted as real)
1. **fake_youtube_001** - Korean, 99.86% REAL
2. **fake_youtube_002** - Korean, 99.97% REAL
3. **fake_youtube_003** - Foreign, 78.55% REAL
4. **fake_youtube_004** - Foreign, 85.92% REAL
5. **fake_youtube_005** - Korean, 97.35% REAL
6. **fake_youtube_006** - Korean, 92.63% REAL
7. **fake_youtube_007** - Korean, 90.55% REAL
8. **fake_youtube_008** - Korean, 99.81% REAL
9. **fake_youtube_009** - Korean, 99.97% REAL
10. **fake_youtube_010** - Korean, 98.16% REAL

#### False Positives (1 real video predicted as fake)
11. **real_youtube_003** - Korean, 78.78% FAKE

### Test Environment
- **GPU**: CUDA enabled
- **Preprocessing**: Parallel (6 workers)
- **Total Time**: ~5-10 minutes (download + preprocess + inference)
- **All videos successfully processed**: 15/15

### Files Generated
- `results_20251015_202640.json` - Detailed results with probabilities
- `confusion_matrix_20251015_202640.png` - Confusion matrix visualization
- `roc_curve_20251015_202640.png` - ROC curve (AUC=28%)
- `test.log` - Full execution log
