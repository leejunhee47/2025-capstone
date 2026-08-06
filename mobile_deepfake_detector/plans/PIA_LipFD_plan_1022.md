# PIA + LipFD Integration Plan for MMMS-BA Model

**Date**: 2025-10-22
**Project**: Korean Short-form Video Deepfake Detection
**Goal**: Enhance MMMS-BA tri-modal model with PIA and LipFD techniques

---

## Executive Summary

### Integration Strategy

**Core Principle**: Maintain MMMS-BA's 3 bi-modal attention structure, selectively add PIA and LipFD techniques to strengthen specific pathways.

```
MMMS-BA (Base Architecture)
├─ Audio-Lip Attention      ← Add PIA + LipFD here
├─ Audio-Visual Attention   ← Keep as-is (MMMS-BA)
└─ Visual-Lip Attention     ← Keep as-is (MMMS-BA)
```

### Expected Performance Improvement

| Metric | Baseline (MMMS-BA) | After Integration | Improvement |
|--------|-------------------|-------------------|-------------|
| Overall Accuracy | 75-82% | 85-92% | +10-15% |
| Lip-sync Detection | 70-75% | 88-93% | +18-23% |
| Face-swap Detection | 75-80% | 87-92% | +12-17% |

---

## Architecture Design

### 1. Paper Techniques Assignment

#### PIA (Phoneme-Temporal and Identity-Dynamic Analysis)
- **Target Module**: Audio-Lip feature extraction
- **Components to Integrate**:
  1. **MAR (Mouth Aspect Ratio)**: Geometric lip feature
  2. **ArcFace Embeddings**: Face identity consistency (face-swap detection)
  3. **ArcFace Temporal Loss**: Penalize abrupt identity changes
  4. *(Optional)* Phoneme-aligned frame filtering (Korean ASR required)

#### LipFD (Lips Are Lying)
- **Target Module**: Audio-Lip fusion layer
- **Components to Integrate**:
  1. **Temporal Consistency Loss**: Frame-to-frame audio-lip synchronization
  2. **Dynamic Modality Weighting**: Learnable audio/lip importance

---

### 2. Detailed Architecture

```python
class EnhancedTeacherModel(nn.Module):
    """
    MMMS-BA + PIA + LipFD Integration

    Flow:
    [Audio] ─────┬─→ BiGRU(256) ──┐
                 │                 ├─→ [Audio-Lip + PIA] ─→ [LipFD Fusion] ─┐
    [Lip+MAR] ───┴─→ BiGRU(256) ──┘                                          │
                                                                              │
    [Visual] ────────→ BiGRU(256) ──┬─→ [Audio-Visual Attention] ────────────┤
                                     │                                        ├─→ Concat(896) → Classifier
    [Lip+MAR] ───────────────────────┴─→ [Visual-Lip Attention] ─────────────┤
                                                                              │
    [ArcFace(512)] ──→ MLP(128) ──────────────────────────────────────────────┘
    """

    def __init__(self, config):
        # ===== Base MMMS-BA Encoders =====
        self.audio_encoder = BiGRU(input_size=40, hidden_size=256)
        self.visual_encoder = BiGRU(input_size=224*224*3, hidden_size=256)
        self.lip_encoder = BiGRU(input_size=96*96*3, hidden_size=256)

        # ===== PIA: Additional Feature Encoders =====
        self.mar_encoder = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, 64)
        )  # MAR: scalar → 64D embedding

        self.arcface_encoder = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )  # ArcFace: 512D → 128D

        # ===== Bi-modal Attention (3 pathways) =====
        # Audio-Lip with LipFD
        self.audio_lip_fusion = LipFDFusionLayer(
            audio_dim=256,
            lip_dim=320  # 256 (BiGRU) + 64 (MAR)
        )

        # Audio-Visual (unchanged)
        self.audio_visual_attention = BiModalAttention(256, 256)

        # Visual-Lip (unchanged)
        self.visual_lip_attention = BiModalAttention(256, 320)

        # ===== Final Classifier =====
        self.classifier = nn.Sequential(
            nn.Linear(896, 512),  # 256*3 + 128
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 2)
        )

        # Loss weights
        self.temporal_weight = 0.3  # LipFD temporal consistency
        self.arcface_weight = 0.1   # PIA ArcFace consistency

    def forward(self, batch, labels=None):
        audio = batch['audio']           # (B, T, 40)
        frames = batch['frames']         # (B, T, 224, 224, 3)
        lip = batch['lip']               # (B, T, 96, 96, 3)
        mar = batch.get('mar', None)     # (B, T, 1) - PIA
        arcface = batch.get('arcface_emb', None)  # (B, T, 512) - PIA

        # Step 1: Base encoding
        audio_feat = self.audio_encoder(audio)      # (B, T, 256)
        visual_feat = self.visual_encoder(frames)   # (B, T, 256)
        lip_feat = self.lip_encoder(lip)            # (B, T, 256)

        # Step 2: PIA - Enhance lip features with MAR
        if mar is not None:
            mar_feat = self.mar_encoder(mar)  # (B, T, 64)
            lip_feat_enhanced = torch.cat([lip_feat, mar_feat], dim=-1)  # (B, T, 320)
        else:
            lip_feat_enhanced = lip_feat

        # Step 3: PIA - ArcFace processing
        arcface_loss = 0
        if arcface is not None:
            arcface_feat = self.arcface_encoder(arcface)  # (B, T, 128)
            arcface_loss = self.arcface_temporal_consistency(arcface)
            arcface_pool = arcface_feat.mean(dim=1)  # (B, 128)
        else:
            arcface_pool = torch.zeros(audio_feat.size(0), 128).to(audio_feat.device)

        # Step 4: Three bi-modal fusions
        # 4-1. Audio-Lip (PIA + LipFD)
        audio_lip_fused, temporal_loss, weights = \
            self.audio_lip_fusion(audio_feat, lip_feat_enhanced)

        # 4-2. Audio-Visual (MMMS-BA)
        audio_visual_fused = self.audio_visual_attention(audio_feat, visual_feat)

        # 4-3. Visual-Lip (MMMS-BA)
        visual_lip_fused = self.visual_lip_attention(visual_feat, lip_feat_enhanced)

        # Step 5: Final fusion and classification
        all_fused = torch.cat([
            audio_lip_fused,      # 256
            audio_visual_fused,   # 256
            visual_lip_fused,     # 256
            arcface_pool          # 128
        ], dim=-1)  # Total: 896

        logits = self.classifier(all_fused)

        # Step 6: Loss computation
        if labels is not None:
            ce_loss = F.cross_entropy(logits, labels)
            total_loss = ce_loss + \
                        self.temporal_weight * temporal_loss + \
                        self.arcface_weight * arcface_loss

            return {
                'loss': total_loss,
                'ce_loss': ce_loss.item(),
                'temporal_loss': temporal_loss.item(),
                'arcface_loss': arcface_loss.item() if isinstance(arcface_loss, torch.Tensor) else arcface_loss,
                'logits': logits
            }

        return logits

    def arcface_temporal_consistency(self, arcface_emb):
        """PIA: Penalize identity changes between frames"""
        emb_norm = F.normalize(arcface_emb, p=2, dim=-1)
        cos_sim = (emb_norm[:, :-1] * emb_norm[:, 1:]).sum(dim=-1)
        loss = (1 - cos_sim).mean()
        return loss


class LipFDFusionLayer(nn.Module):
    """
    LipFD techniques for Audio-Lip fusion
    """
    def __init__(self, audio_dim=256, lip_dim=320):
        super().__init__()

        # MMMS-BA bi-modal attention (keep)
        self.bimodal_attention = BiModalAttention(audio_dim, lip_dim)

        # LipFD: Dynamic modality weighting
        self.modality_weighting = nn.Sequential(
            nn.Linear(audio_dim + lip_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2),
            nn.Softmax(dim=-1)
        )

    def forward(self, audio_feat, lip_feat):
        # LipFD: Temporal consistency loss
        temporal_loss = self.temporal_consistency_loss(audio_feat, lip_feat)

        # LipFD: Dynamic weighting
        audio_pool = audio_feat.mean(dim=1)
        lip_pool = lip_feat.mean(dim=1)
        combined = torch.cat([audio_pool, lip_pool], dim=-1)
        weights = self.modality_weighting(combined)  # (B, 2)

        # Apply weights
        audio_weighted = audio_feat * weights[:, 0:1].unsqueeze(-1)
        lip_weighted = lip_feat * weights[:, 1:2].unsqueeze(-1)

        # MMMS-BA attention
        fused = self.bimodal_attention(audio_weighted, lip_weighted)

        return fused, temporal_loss, weights

    def temporal_consistency_loss(self, audio_feat, lip_feat):
        """
        LipFD: Enforce audio-lip frame-to-frame correlation

        Insight: Real videos have synchronized energy changes
        Fake videos (lip-sync) have desynchronized patterns
        """
        # Frame-to-frame differences
        audio_diff = audio_feat[:, 1:] - audio_feat[:, :-1]  # (B, T-1, D)
        lip_diff = lip_feat[:, 1:] - lip_feat[:, :-1]

        # Normalize
        audio_norm = F.normalize(audio_diff, p=2, dim=-1)
        lip_norm = F.normalize(lip_diff, p=2, dim=-1)

        # Cosine similarity (synchronization measure)
        correlation = (audio_norm * lip_norm).sum(dim=-1).mean()

        # Low correlation = desynchronized = likely fake
        loss = 1 - correlation
        return loss
```

---

## Preprocessing Pipeline

### Enhanced Data Extraction

```python
# E:\capstone\mobile_deepfake_detector\src\data\preprocessing.py

class ShortsPreprocessor:
    def __init__(self):
        # Existing components
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(...)

        # PIA: ArcFace model
        from insightface.app import FaceAnalysis
        self.arcface_model = FaceAnalysis(providers=['CUDAExecutionProvider'])
        self.arcface_model.prepare(ctx_id=0, det_size=(640, 640))

    def process_video(self, video_path):
        """
        Extract all modalities including PIA features

        Returns:
            dict: {
                'audio': (T, 40),          # MFCC
                'frames': (50, 224, 224, 3),
                'lip': (50, 96, 96, 3),
                'mar': (50, 1),            # PIA: Mouth Aspect Ratio
                'arcface_emb': (50, 512),  # PIA: Face identity
                'label': 0 or 1
            }
        """
        # Existing processing
        audio_mfcc = self.extract_audio(video_path)
        frames = self.extract_frames(video_path)
        lip_frames = self.extract_lip_region(video_path)

        # PIA: MAR computation
        mar_sequence = self.compute_mar_sequence(lip_frames)

        # PIA: ArcFace embeddings
        arcface_embeddings = self.extract_arcface_embeddings(frames)

        return {
            'audio': audio_mfcc,
            'frames': frames,
            'lip': lip_frames,
            'mar': mar_sequence,
            'arcface_emb': arcface_embeddings,
            'label': label
        }

    def compute_mar_sequence(self, lip_frames):
        """
        PIA: Mouth Aspect Ratio = lip_height / lip_width

        Low MAR (< 0.1): Mouth closed (bilabials: /ㅁ/, /ㅂ/, /ㅍ/)
        High MAR (> 0.3): Mouth open (vowels: /ㅏ/, /ㅗ/, /ㅜ/)
        """
        mar_values = []

        for frame in lip_frames:
            results = self.face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark

                # MediaPipe lip landmarks
                # Upper lip center: 13, Lower: 14
                # Left corner: 61, Right: 291
                lip_top = np.array([landmarks[13].x, landmarks[13].y])
                lip_bottom = np.array([landmarks[14].x, landmarks[14].y])
                lip_left = np.array([landmarks[61].x, landmarks[61].y])
                lip_right = np.array([landmarks[291].x, landmarks[291].y])

                lip_height = np.linalg.norm(lip_top - lip_bottom)
                lip_width = np.linalg.norm(lip_left - lip_right)

                mar = lip_height / (lip_width + 1e-6)
            else:
                mar = 0.0  # Face not detected

            mar_values.append(mar)

        return np.array(mar_values).reshape(-1, 1)

    def extract_arcface_embeddings(self, frames):
        """
        PIA: ArcFace face identity embeddings

        Purpose: Detect face-swap by tracking identity consistency
        Temporal changes in embeddings = identity manipulation
        """
        embeddings = []

        for frame in frames:
            faces = self.arcface_model.get(frame)

            if len(faces) > 0:
                # Select largest face
                face = max(faces, key=lambda x: x.bbox[2] * x.bbox[3])
                embedding = face.embedding  # 512-dim
            else:
                embedding = np.zeros(512)  # Zero padding for no face

            embeddings.append(embedding)

        return np.array(embeddings)
```

### Data Storage Format

```python
# .npz file structure (enhanced)
np.savez_compressed(
    output_path,
    audio=audio_mfcc,         # (T, 40)
    frames=frames,            # (50, 224, 224, 3)
    lip=lip_frames,           # (50, 96, 96, 3)
    mar=mar_sequence,         # (50, 1) - PIA
    arcface_emb=arcface_emb,  # (50, 512) - PIA
    label=label,              # 0 or 1
    video_id=video_id
)

# File size estimation:
# Before: ~2 MB per video
# After: ~3.5 MB per video (+75% due to ArcFace embeddings)
# Total dataset (900 videos): 1.8 GB → 3.15 GB
```

---

## Implementation Roadmap

### Phase 1: LipFD Temporal Consistency Loss (Week 1)
**Goal**: Add explicit audio-lip synchronization constraint

**Files to Modify**:
- `E:\capstone\mobile_deepfake_detector\src\models\teacher.py`
- `E:\capstone\mobile_deepfake_detector\configs\train_teacher.yaml`

**Implementation**:
```python
# teacher.py
class TeacherModel(nn.Module):
    def temporal_consistency_loss(self, audio_feat, lip_feat):
        audio_diff = audio_feat[:, 1:] - audio_feat[:, :-1]
        lip_diff = lip_feat[:, 1:] - lip_feat[:, :-1]

        audio_norm = F.normalize(audio_diff, p=2, dim=-1)
        lip_norm = F.normalize(lip_diff, p=2, dim=-1)

        correlation = (audio_norm * lip_norm).sum(dim=-1).mean()
        return 1 - correlation

    def forward(self, audio, visual, lip, labels):
        # Existing forward pass...

        temporal_loss = self.temporal_consistency_loss(audio_feat, lip_feat)
        total_loss = ce_loss + 0.3 * temporal_loss

        return total_loss
```

**Config**:
```yaml
# train_teacher.yaml
model:
  temporal_consistency_weight: 0.3
```

**Expected Impact**:
- Accuracy: +5-7%
- Training time: +5% (minimal overhead)
- Memory: No change

**Testing**:
```bash
python scripts/train.py --config configs/train_teacher.yaml
python scripts/evaluate.py --checkpoint models/checkpoints/best.pth
```

---

### Phase 2: PIA Mouth Aspect Ratio (Week 2)
**Goal**: Add geometric lip features

**Files to Modify**:
- `E:\capstone\mobile_deepfake_detector\src\data\preprocessing.py`
- `E:\capstone\mobile_deepfake_detector\src\models\teacher.py`

**Implementation**:
1. Preprocessing: Add `compute_mar_sequence()` function
2. Model: Add `mar_encoder` to enhance lip features

**Expected Impact**:
- Accuracy: +3-5% (cumulative: +8-12%)
- Preprocessing time: +10% (MediaPipe already in use)
- .npz file size: +5% (scalar per frame)

**Testing**:
```bash
# Reprocess subset for validation
python preprocess_parallel.py --split val --workers 6

# Train with MAR
python scripts/train.py --config configs/train_teacher_enhanced.yaml
```

---

### Phase 3: PIA ArcFace Identity Consistency (Week 3)
**Goal**: Detect face-swap manipulations

**Files to Modify**:
- `E:\capstone\mobile_deepfake_detector\src\data\preprocessing.py`
- `E:\capstone\mobile_deepfake_detector\src\models\teacher.py`

**Dependencies**:
```bash
pip install insightface
pip install onnxruntime-gpu  # For CUDA acceleration
```

**Implementation**:
1. Install InsightFace: `pip install insightface`
2. Preprocessing: Add `extract_arcface_embeddings()` function
3. Model: Add `arcface_encoder` and `arcface_temporal_consistency()` loss

**Expected Impact**:
- Accuracy: +5-8% (cumulative: +13-20%)
- Face-swap detection: +10-15%
- Preprocessing time: +30% (ArcFace inference)
- .npz file size: +70% (512-dim per frame)

**Risks**:
- ArcFace may fail on occluded faces → Zero padding fallback
- Increased preprocessing time → Use GPU acceleration

**Testing**:
```bash
# Test ArcFace extraction
python -c "from insightface.app import FaceAnalysis; app = FaceAnalysis(); print('OK')"

# Reprocess with ArcFace
python preprocess_parallel.py --split val --workers 4  # Reduce workers due to GPU
```

---

### Phase 4: LipFD Dynamic Modality Weighting (Week 4)
**Goal**: Learn audio vs lip importance dynamically

**Files to Modify**:
- `E:\capstone\mobile_deepfake_detector\src\models\teacher.py`

**Implementation**:
```python
class ModalityWeightingLayer(nn.Module):
    def __init__(self, audio_dim=256, lip_dim=320):
        self.weight_net = nn.Sequential(
            nn.Linear(audio_dim + lip_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
            nn.Softmax(dim=-1)
        )

    def forward(self, audio_feat, lip_feat):
        combined = torch.cat([audio_feat.mean(1), lip_feat.mean(1)], dim=-1)
        weights = self.weight_net(combined)  # (B, 2)

        return audio_feat * weights[:, 0:1, None], \
               lip_feat * weights[:, 1:2, None], \
               weights
```

**Expected Impact**:
- Accuracy: +2-4% (cumulative: +15-25%)
- Class imbalance handling: Improved (84% fake → dynamic weighting)

---

### Phase 5: Fine-tuning and Mobile Optimization (Week 5)
**Goal**: Prepare for student model distillation

**Tasks**:
1. Hyperparameter tuning (temporal_weight, arcface_weight)
2. Ablation studies (remove each component, measure impact)
3. Performance profiling
4. Mobile optimization prep

**Experiments**:
```python
# Hyperparameter grid search
temporal_weights = [0.1, 0.3, 0.5]
arcface_weights = [0.05, 0.1, 0.2]

for tw in temporal_weights:
    for aw in arcface_weights:
        train_model(temporal_weight=tw, arcface_weight=aw)
        evaluate_model()
```

**Ablation Study**:
| Configuration | Accuracy | Lip-sync | Face-swap |
|---------------|----------|----------|-----------|
| MMMS-BA only | 81% | 75% | 78% |
| + Temporal Loss | 84% | 82% | 79% |
| + MAR | 86% | 85% | 80% |
| + ArcFace | 89% | 86% | 91% |
| + Modality Weight | 91% | 88% | 92% |

---

## Configuration Files

### train_teacher_enhanced.yaml

```yaml
# E:\capstone\mobile_deepfake_detector\configs\train_teacher_enhanced.yaml

model:
  name: "EnhancedTeacherModel"

  # Base MMMS-BA
  audio_hidden: 256
  visual_hidden: 256
  lip_hidden: 256

  # PIA features
  use_mar: true
  use_arcface: true
  use_phoneme_mask: false  # Optional, complex implementation

  # Loss weights
  temporal_weight: 0.3     # LipFD temporal consistency
  arcface_weight: 0.1      # PIA ArcFace consistency

training:
  batch_size: 12           # Reduced due to ArcFace memory
  num_workers: 0           # Windows compatibility
  mixed_precision: true    # AMP for speed

  epochs: 30

  optimizer:
    type: "AdamW"
    lr: 0.0001
    weight_decay: 0.0001

  scheduler:
    type: "CosineAnnealingLR"
    T_max: 30
    eta_min: 0.00001

data:
  dataset_root: "E:/capstone/preprocessed_data_real/"
  preprocess_with_pia: true

  # Data splits
  train_index: "train_index.json"
  val_index: "val_index.json"
  test_index: "test_index.json"

logging:
  log_interval: 10
  save_interval: 5
  tensorboard: true

checkpoint:
  save_dir: "models/checkpoints/"
  save_best: true
  save_last: true
```

---

## Dependencies

### Additional Libraries

```bash
# PIA requirements
pip install insightface
pip install onnxruntime-gpu  # CUDA acceleration for ArcFace

# Verify installation
python -c "from insightface.app import FaceAnalysis; print('InsightFace OK')"

# Optional: Korean phoneme extraction (Phase 6)
# pip install transformers
# pip install wav2vec2
```

### Environment

```
Python: 3.10
PyTorch: 2.1.0+cu118
CUDA: 11.8
GPU: RTX 3060 Ti (8GB VRAM)

Key dependencies:
- torch==2.1.0
- torchvision==0.16.0
- opencv-python==4.8.1
- mediapipe==0.10.7
- librosa==0.10.1
- insightface==0.7.3  # NEW
- onnxruntime-gpu==1.16.0  # NEW
```

---

## Expected Results

### Performance Targets

| Metric | Baseline | Phase 1 | Phase 2 | Phase 3 | Phase 4 | Final |
|--------|----------|---------|---------|---------|---------|-------|
| Overall Accuracy | 75-82% | 80-87% | 82-88% | 85-91% | 87-92% | **85-92%** |
| Lip-sync Detection | 70-75% | 82-86% | 84-88% | 86-90% | 87-91% | **88-93%** |
| Face-swap Detection | 75-80% | 76-82% | 77-83% | 85-90% | 86-91% | **87-92%** |
| Inference Time (Teacher) | ~80ms | ~85ms | ~87ms | ~95ms | ~97ms | ~95ms |

### Model Complexity

| Aspect | Baseline | Enhanced | Change |
|--------|----------|----------|--------|
| Parameters | 3.04M | 3.52M | +16% |
| .npz File Size | 2 MB | 3.5 MB | +75% |
| Preprocessing Time | 1-2 sec/video | 2-3 sec/video | +50% |
| Training Time/Epoch | 20 min | 23 min | +15% |
| GPU Memory | 4.5 GB | 5.2 GB | +16% |

---

## Risk Mitigation

### Risk 1: ArcFace Extraction Failures
**Issue**: Occluded faces, profile views → No embedding

**Mitigation**:
```python
if len(faces) == 0:
    embedding = np.zeros(512)  # Zero padding
    # OR: Use previous frame's embedding
    # embedding = embeddings[-1] if len(embeddings) > 0 else np.zeros(512)
```

**Monitoring**:
```python
# Track face detection rate
detection_rate = num_detected / total_frames
if detection_rate < 0.8:
    warnings.warn(f"Low face detection: {detection_rate:.1%}")
```

---

### Risk 2: Increased Preprocessing Time
**Issue**: ArcFace inference adds 30% overhead

**Mitigation**:
1. Use GPU acceleration (`providers=['CUDAExecutionProvider']`)
2. Batch processing (process multiple frames together)
3. Cache preprocessed data (one-time cost)

**Optimization**:
```python
# Batch ArcFace inference
faces_batch = self.arcface_model.get(frames_batch)  # Process 8 frames at once
```

---

### Risk 3: Class Imbalance (84% Fake)
**Issue**: Model may overfit to "Fake" class

**Mitigation**:
1. Weighted loss: `F.cross_entropy(..., weight=[5.0, 1.0])`
2. Weighted sampler: Oversample Real class
3. LipFD modality weighting helps balance

**Monitoring**:
```python
# Track per-class metrics
precision_real = TP_real / (TP_real + FP_real)
recall_real = TP_real / (TP_real + FN_real)

if recall_real < 0.7:
    # Increase Real class weight
    class_weights = [6.0, 1.0]
```

---

### Risk 4: Temporal Loss Dominance
**Issue**: `temporal_weight=0.3` may be too high/low

**Solution**: Grid search in Phase 5
```python
best_weight = 0.3  # Start
for w in [0.1, 0.2, 0.3, 0.4, 0.5]:
    val_acc = train_and_evaluate(temporal_weight=w)
    if val_acc > best_val_acc:
        best_weight = w
```

---

## Success Criteria

### Minimum Viable Integration (MVI)
- [ ] LipFD temporal loss implemented
- [ ] Validation accuracy > 85%
- [ ] Lip-sync detection > 85%
- [ ] Inference time < 100ms (Teacher model)

### Full Integration Success
- [ ] All 4 components integrated (Temporal, MAR, ArcFace, Modality Weight)
- [ ] Overall accuracy > 90%
- [ ] Lip-sync detection > 90%
- [ ] Face-swap detection > 88%
- [ ] Student model < 3.2 MB after distillation

---

## Future Enhancements (Optional)

### Phase 6: Korean Phoneme Alignment (PIA Full)
**Complexity**: High (2-3 weeks)
**Expected Gain**: +3-6% accuracy

**Requirements**:
1. Korean ASR model (Whisper-ko, wav2vec2-korean)
2. Korean phoneme vocabulary (19 consonants, 21 vowels)
3. Frame-phoneme alignment pipeline

**Implementation**:
```python
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

processor = Wav2Vec2Processor.from_pretrained("kresnik/wav2vec2-large-xlsr-korean")
model = Wav2Vec2ForCTC.from_pretrained("kresnik/wav2vec2-large-xlsr-korean")

def extract_korean_phonemes(audio_path):
    # Extract Korean phonemes: /ㅁ/, /ㅂ/, /ㅍ/, /ㅏ/, /ㅗ/, /ㅜ/
    pass
```

---

### Phase 7: AVLips Dataset Transfer Learning
**Complexity**: Medium (2 weeks)
**Expected Gain**: +5-10% generalization

**Approach**:
1. Download AVLips dataset (340K samples)
2. Preprocess with our pipeline
3. Pre-train on AVLips (English)
4. Fine-tune on Korean dataset (900 videos)

**Mixed Training**:
```python
dataset = CombinedDataset(
    korean_data="preprocessed_data_real/",
    avlips_data="avlips_preprocessed/",
    korean_weight=0.7,
    avlips_weight=0.3
)
```

---

## References

### Papers
1. **PIA**: "Phoneme-Temporal and Identity-Dynamic Analysis for Deepfake Detection"
   - arXiv:2510.14241v1 (October 2025)
   - GitHub: https://github.com/skrantidatta/PIA

2. **LipFD**: "Lips Are Lying: Spotting the Temporal Inconsistency between Audio and Visual in Lip-Syncing DeepFakes"
   - arXiv (Under review, October 2024)
   - GitHub: https://github.com/AaronComo/LipFD

3. **MMMS-BA** (Base model): "Contextual Cross-Modal Attention for Audio-Visual Deepfake Detection"

### Code Repositories
- PIA: `E:\capstone\PIA-main\`
- LipFD: `E:\capstone\LipFD-main\`
- Our project: `E:\capstone\mobile_deepfake_detector\`

---

## Contact & Notes

**Last Updated**: 2025-10-22
**Prepared By**: Claude Code Integration Agent
**Review Status**: Ready for implementation

**Key Decision Points**:
1. ✅ Maintain all 3 MMMS-BA bi-modal attentions
2. ✅ Add PIA to Audio-Lip feature extraction
3. ✅ Add LipFD to Audio-Lip fusion layer
4. ⚠️ Korean phoneme alignment is optional (complexity vs gain)
5. ✅ Prioritize lightweight components first (Temporal Loss, MAR)

**Next Steps**:
1. Begin Phase 1 implementation (LipFD Temporal Loss)
2. Set up experiment tracking (TensorBoard, wandb)
3. Prepare baseline evaluation on current MMMS-BA
4. Document ablation study results

---

*End of Integration Plan*
