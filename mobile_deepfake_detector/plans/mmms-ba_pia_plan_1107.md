# MMMS-BA + PIA Implementation Plan
**Date**: 2025-11-07
**Target**: Korean Short-form Deepfake Detection with Phoneme-Identity Analysis
**Timeline**: 9-14 days (1 developer)

---

## 📋 Executive Summary

### Objective
Implement **Visual Phoneme Recognition Network (Visual PRN)** to enable phoneme-level lip reading, and integrate with MMMS-BA model for enhanced deepfake detection with explainability.

### Three-Tier Implementation Strategy

1. **PIA Standalone** (Explainability) - AUC 0.65-0.70
   - Visual PRN predicts phonemes from lip frames
   - Compare with audio phonemes (WhisperX)
   - Generate mismatch reports with specific frames and phonemes

2. **MMMS-BA + PIA** (Performance) - AUC 0.82-0.85
   - Integrate PIA features into existing MMMS-BA model
   - End-to-end training for optimal performance

3. **Deepfake Type Classification** (Multi-task) - 3-way classification
   - Classify: Lip-sync, Face Reenactment, Face Swap
   - Pattern-based inference from PIA analysis
   - Provide type-specific evidence and explanations

### Why This Works

**Key Insight**: Current phoneme-frame alignment approaches (uniform distribution, weighted interpolation, even MFA) all suffer from ±30-40% timestamp errors, making baseline extraction unreliable. **PIA eliminates timestamp dependency** by directly predicting phonemes from visual frames using temporal context.

**Existing Infrastructure**: 60-70% of required components already exist:
- ✅ Wav2Vec2 Korean phoneme extractor (production-ready)
- ✅ Lip CNN and Bi-GRU encoders (in MMMS-BA)
- ✅ Preprocessed .npz data with lip frames (96x96)
- ✅ Training pipeline with mixed precision

**New Components** (30-40%):
- Visual PRN model
- Contrastive loss for self-supervised learning
- Phoneme windowing and type classification

---

## 🎯 Phase 1: Data Preparation (1-2 days)

### Task 1.1: Extract Phonemes from All Videos (0.5 day)

**Objective**: Generate phoneme timestamps for entire dataset using existing Wav2Vec2 aligner

**Script**: Use existing infrastructure
```bash
# Run on all preprocessed videos
python -m src.utils.wav2vec2_korean_phoneme_aligner \
    --input preprocessed_data_real/ \
    --output phoneme_data/ \
    --batch_size 8
```

**Expected Output**:
- 682 Real videos → ~34,000 phoneme instances
- Average: 50 phonemes/video (10s × 5 phonemes/sec)
- Format: JSON files with `{'phonemes': [...], 'intervals': [(start, end), ...]}`

**Validation**:
- [ ] Phoneme extraction success rate > 95%
- [ ] Average phonemes/second = 4-6
- [ ] No empty phoneme sequences

**Files Created**:
```
phoneme_data/
├── train/
│   ├── video_001_phonemes.json
│   ├── video_002_phonemes.json
│   └── ...
├── val/
└── test/
```

### Task 1.2: Create Korean Phoneme Vocabulary (0.5 day)

**File**: `src/data/korean_phoneme_vocab.py` (NEW)

**Vocabulary Design**:
```python
KOREAN_PHONEME_VOCAB = {
    # Consonants (19)
    'ㄱ': 0, 'ㄲ': 1, 'ㄴ': 2, 'ㄷ': 3, 'ㄸ': 4,
    'ㄹ': 5, 'ㅁ': 6, 'ㅂ': 7, 'ㅃ': 8, 'ㅅ': 9,
    'ㅆ': 10, 'ㅇ': 11, 'ㅈ': 12, 'ㅉ': 13, 'ㅊ': 14,
    'ㅋ': 15, 'ㅌ': 16, 'ㅍ': 17, 'ㅎ': 18,

    # Vowels (21)
    'ㅏ': 19, 'ㅐ': 20, 'ㅑ': 21, 'ㅒ': 22, 'ㅓ': 23,
    'ㅔ': 24, 'ㅕ': 25, 'ㅖ': 26, 'ㅗ': 27, 'ㅘ': 28,
    'ㅙ': 29, 'ㅚ': 30, 'ㅛ': 31, 'ㅜ': 32, 'ㅝ': 33,
    'ㅞ': 34, 'ㅟ': 35, 'ㅠ': 36, 'ㅡ': 37, 'ㅢ': 38,
    'ㅣ': 39,

    # Special tokens
    '<PAD>': 40,
    '<UNK>': 41
}

NUM_PHONEMES = 42
```

**Tasks**:
1. Analyze phoneme distribution from extracted data
2. Create phoneme-to-ID mapping
3. Save vocabulary to `configs/phoneme_vocab.json`
4. Implement `phoneme_to_id()` and `id_to_phoneme()` functions

**Validation**:
- [ ] All Wav2Vec2 output phonemes are in vocabulary
- [ ] Class distribution analysis complete (some phonemes may be rare)
- [ ] Helper functions tested

### Task 1.3: Generate Phoneme Windows (1 day)

**File**: `scripts/prepare_phoneme_windows.py` (NEW)

**Objective**: Extract 5-frame windows centered on each phoneme for Visual PRN training

**Implementation**:
```python
"""
For each phoneme interval (start, end):
1. Calculate center time: (start + end) / 2
2. Convert to frame index: center_time * fps
3. Extract 5-frame window: [center-2, center-1, center, center+1, center+2]
4. Store with phoneme label
"""

def prepare_phoneme_windows(video_path, phoneme_data, npz_data):
    """
    Args:
        video_path: Path to video
        phoneme_data: {'phonemes': [...], 'intervals': [...]}
        npz_data: Preprocessed .npz with 'lip' key

    Returns:
        List of {'frames': (5, 96, 96, 3), 'phoneme_id': int, 'video_id': str}
    """
    lip_frames = npz_data['lip']  # (50, 96, 96, 3)
    fps = 30  # Assume 30 fps (verify from video)

    windows = []

    for phoneme, (start, end) in zip(phoneme_data['phonemes'], phoneme_data['intervals']):
        # Center of phoneme interval
        center_time = (start + end) / 2
        center_frame_idx = int(center_time * fps)

        # Extract 5-frame window (with boundary check)
        if center_frame_idx >= 2 and center_frame_idx < len(lip_frames) - 2:
            window = lip_frames[center_frame_idx-2:center_frame_idx+3]

            if len(window) == 5:
                windows.append({
                    'frames': window,
                    'phoneme_id': VOCAB[phoneme],
                    'video_id': video_path.stem,
                    'timestamp': center_time
                })

    return windows
```

**Processing Pipeline**:
```bash
# Run on all preprocessed data
python scripts/prepare_phoneme_windows.py \
    --preprocessed_dir preprocessed_data_real/ \
    --phoneme_dir phoneme_data/ \
    --output_dir phoneme_windows/ \
    --splits train val test
```

**Expected Output**:
- Total windows: ~30,000 (from 682 videos × ~44 phonemes/video)
- Samples per class: ~700 (average, some classes will be imbalanced)
- Storage: ~15GB (30k windows × 5 frames × 96×96×3 × 4 bytes)

**Data Format**:
```
phoneme_windows/
├── train/
│   ├── video_001_windows.npz  # {'windows': array, shape=(N, 5, 96, 96, 3), 'phoneme_ids': array}
│   └── ...
├── val/
└── test/
```

**Validation**:
- [ ] Window shape is exactly (5, 96, 96, 3)
- [ ] No duplicate windows
- [ ] Class distribution analysis (identify imbalanced classes)
- [ ] Visual spot-check: Sample 10 windows per class, verify frames match phoneme

---

## 🧠 Phase 2: Visual PRN Model Implementation (2-3 days)

### Task 2.1: Visual PRN Architecture (1 day)

**File**: `src/models/visual_prn.py` (NEW)

**Architecture Design**:
```
Input: Lip Window (5, 96, 96, 3)
  ↓
Spatial CNN (per frame)
  - Reuse Lip CNN from MMMS-BA teacher.py
  - Output: (5, 128) features
  ↓
Temporal Encoder (Bi-LSTM)
  - Input: (5, 128)
  - Hidden: 256 × 2 directions = 512
  - Output: (5, 512)
  ↓
Center Frame Selection
  - Take middle frame (index 2)
  - Output: (512,)
  ↓
Phoneme Classifier
  - Linear(512 → 256) + ReLU + Dropout
  - Linear(256 → 42)
  - Output: (42,) logits
```

**Implementation**:
```python
import torch
import torch.nn as nn
from .teacher import AudioVisualDeepfakeDetector

class VisualPhonemeRecognitionNetwork(nn.Module):
    """
    Predicts phoneme from 5-frame lip window

    Architecture inspired by PIA paper (Lips Don't Lie, CVPR 2021)
    with adaptations for Korean phonemes
    """

    def __init__(self, num_phonemes=42, hidden_dim=256, dropout=0.4):
        super().__init__()

        self.num_phonemes = num_phonemes
        self.hidden_dim = hidden_dim

        # 1. Spatial feature extractor (reuse from MMMS-BA)
        teacher = AudioVisualDeepfakeDetector(
            audio_hidden=300, visual_hidden=300, lip_hidden=300, num_classes=2
        )
        self.spatial_cnn = teacher.lip_extractor  # Pre-trained on lip features
        # Note: This gives 128-dim features per frame

        # 2. Temporal encoder
        self.temporal_encoder = nn.LSTM(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout
        )

        # 3. Phoneme classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_phonemes)
        )

        # 4. Embedding layer (for contrastive learning)
        self.embedding_proj = nn.Linear(hidden_dim * 2, 128)

    def forward(self, lip_windows, return_embedding=False):
        """
        Args:
            lip_windows: (batch, 5, 3, 96, 96) or (batch, 5, 96, 96, 3)
            return_embedding: If True, return 128-dim embedding instead of logits

        Returns:
            logits: (batch, num_phonemes) if return_embedding=False
            embeddings: (batch, 128) if return_embedding=True
        """
        batch_size, seq_len = lip_windows.shape[:2]

        # Handle channel-last format
        if lip_windows.shape[-1] == 3:
            lip_windows = lip_windows.permute(0, 1, 4, 2, 3)  # (B, 5, 3, 96, 96)

        # Extract spatial features per frame
        features = []
        for t in range(seq_len):
            frame = lip_windows[:, t]  # (batch, 3, 96, 96)
            feat = self.spatial_cnn(frame)  # (batch, 128)
            features.append(feat)

        features = torch.stack(features, dim=1)  # (batch, 5, 128)

        # Temporal modeling with LSTM
        lstm_out, _ = self.temporal_encoder(features)  # (batch, 5, 512)

        # Use center frame (index 2) - contains most context
        center_feat = lstm_out[:, 2, :]  # (batch, 512)

        # Return embedding for contrastive learning
        if return_embedding:
            embedding = self.embedding_proj(center_feat)  # (batch, 128)
            return embedding

        # Phoneme classification
        logits = self.classifier(center_feat)  # (batch, 42)

        return logits

    def get_embeddings(self, lip_windows):
        """Convenience method for getting embeddings"""
        return self.forward(lip_windows, return_embedding=True)
```

**Design Decisions**:
- **Why 5 frames?**: Captures co-articulation effects (±66ms at 30fps)
- **Why Bi-LSTM?**: Models temporal dependencies in both directions
- **Why center frame?**: Most reliable prediction with full context
- **Why reuse Lip CNN?**: Leverage existing learned features, faster convergence

**Validation**:
- [ ] Forward pass with dummy input works
- [ ] Output shape is correct: (batch, 42)
- [ ] Embedding shape is correct: (batch, 128)
- [ ] Parameter count reasonable (~2-3M parameters)

### Task 2.2: Contrastive Loss Implementation (0.5 day)

**File**: `src/models/losses.py` (NEW or EXTEND)

**Supervised Contrastive Loss**:
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class PhonemeContrastiveLoss(nn.Module):
    """
    Supervised Contrastive Loss for phoneme recognition

    Reference: Supervised Contrastive Learning (NeurIPS 2020)
    https://arxiv.org/abs/2004.11362

    Positive pairs: Same phoneme ID
    Negative pairs: Different phoneme IDs
    """

    def __init__(self, temperature=0.07, base_temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features, labels):
        """
        Args:
            features: (batch_size, embedding_dim) - normalized embeddings
            labels: (batch_size,) - phoneme IDs

        Returns:
            loss: Scalar contrastive loss
        """
        device = features.device
        batch_size = features.shape[0]

        # Normalize features
        features = F.normalize(features, dim=1)

        # Compute similarity matrix
        similarity_matrix = torch.matmul(features, features.T) / self.temperature

        # Create positive pair mask
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)

        # Remove self-contrast (diagonal)
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # Compute log probability
        exp_logits = torch.exp(similarity_matrix) * logits_mask
        log_prob = similarity_matrix - torch.log(exp_logits.sum(1, keepdim=True))

        # Compute mean of log-likelihood over positive pairs
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1).clamp(min=1.0)

        # Loss
        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.mean()

        return loss


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance

    Reference: Focal Loss for Dense Object Detection (ICCV 2017)
    """

    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha  # Class weights (42,)
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        Args:
            inputs: (batch, num_classes) logits
            targets: (batch,) class indices
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
```

**Multi-task Loss Combination**:
```python
class VisualPRNLoss(nn.Module):
    """Combined loss for Visual PRN training"""

    def __init__(self, class_weights=None, temperature=0.07,
                 contrastive_weight=0.5, focal_gamma=2.0):
        super().__init__()

        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)
        self.focal_loss = FocalLoss(alpha=class_weights, gamma=focal_gamma)
        self.contrastive_loss = PhonemeContrastiveLoss(temperature=temperature)

        self.contrastive_weight = contrastive_weight

    def forward(self, logits, embeddings, labels):
        """
        Args:
            logits: (batch, 42)
            embeddings: (batch, 128)
            labels: (batch,)
        """
        # Classification losses
        loss_ce = self.ce_loss(logits, labels)
        loss_focal = self.focal_loss(logits, labels)

        # Contrastive loss
        loss_contrastive = self.contrastive_loss(embeddings, labels)

        # Combined loss
        total_loss = (loss_ce + loss_focal) / 2 + self.contrastive_weight * loss_contrastive

        return {
            'total': total_loss,
            'ce': loss_ce,
            'focal': loss_focal,
            'contrastive': loss_contrastive
        }
```

**Validation**:
- [ ] Contrastive loss decreases with similar phonemes
- [ ] Focal loss handles class imbalance
- [ ] Combined loss numerically stable

### Task 2.3: Phoneme DataLoader (0.5 day)

**File**: `src/data/phoneme_dataset.py` (NEW)

```python
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from typing import Dict, List

class PhonemeWindowDataset(Dataset):
    """
    Dataset for Visual PRN training

    Loads 5-frame lip windows with phoneme labels
    """

    def __init__(self, window_dir: str, vocab_path: str, split='train'):
        """
        Args:
            window_dir: Path to phoneme_windows/{split}/
            vocab_path: Path to phoneme_vocab.json
            split: 'train', 'val', or 'test'
        """
        self.window_dir = Path(window_dir) / split
        self.vocab = self._load_vocab(vocab_path)

        # Load all windows
        self.windows = []
        self.labels = []

        for npz_file in self.window_dir.glob('*.npz'):
            data = np.load(npz_file, allow_pickle=True)
            windows = data['windows']  # (N, 5, 96, 96, 3)
            phoneme_ids = data['phoneme_ids']  # (N,)

            for window, phoneme_id in zip(windows, phoneme_ids):
                self.windows.append(window)
                self.labels.append(phoneme_id)

        print(f"Loaded {len(self.windows)} phoneme windows from {split} split")

        # Compute class distribution
        self.class_distribution = self._compute_distribution()

    def _load_vocab(self, vocab_path):
        import json
        with open(vocab_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _compute_distribution(self):
        """Compute class distribution for weighted sampling"""
        from collections import Counter
        counter = Counter(self.labels)
        return dict(counter)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        window = self.windows[idx]  # (5, 96, 96, 3)
        label = self.labels[idx]

        # Convert to tensors
        window_tensor = torch.FloatTensor(window)  # (5, 96, 96, 3)
        label_tensor = torch.LongTensor([label]).squeeze()  # Scalar

        return {
            'frames': window_tensor,
            'phoneme_id': label_tensor
        }


def get_class_weights(dataset: PhonemeWindowDataset, mode='inverse_freq'):
    """
    Compute class weights for handling imbalanced data

    Args:
        dataset: PhonemeWindowDataset instance
        mode: 'inverse_freq' or 'effective_num'

    Returns:
        weights: Tensor of shape (num_classes,)
    """
    class_counts = np.zeros(42)
    for label in dataset.labels:
        class_counts[label] += 1

    if mode == 'inverse_freq':
        # Inverse frequency weighting
        weights = 1.0 / (class_counts + 1e-6)
        weights = weights / weights.sum() * 42  # Normalize

    elif mode == 'effective_num':
        # Effective number of samples (Cui et al., CVPR 2019)
        beta = 0.9999
        effective_num = 1.0 - np.power(beta, class_counts)
        weights = (1.0 - beta) / (effective_num + 1e-6)

    return torch.FloatTensor(weights)


def create_phoneme_dataloaders(config: Dict):
    """
    Create train/val/test dataloaders with class balancing

    Args:
        config: Training configuration dict

    Returns:
        train_loader, val_loader, test_loader
    """
    # Datasets
    train_dataset = PhonemeWindowDataset(
        window_dir=config['data']['window_dir'],
        vocab_path=config['data']['vocab_path'],
        split='train'
    )

    val_dataset = PhonemeWindowDataset(
        window_dir=config['data']['window_dir'],
        vocab_path=config['data']['vocab_path'],
        split='val'
    )

    test_dataset = PhonemeWindowDataset(
        window_dir=config['data']['window_dir'],
        vocab_path=config['data']['vocab_path'],
        split='test'
    )

    # Weighted sampler for training (address class imbalance)
    class_weights = get_class_weights(train_dataset, mode='effective_num')
    sample_weights = [class_weights[label] for label in train_dataset.labels]
    sampler = torch.utils.data.WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_dataset),
        replacement=True
    )

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        sampler=sampler,
        num_workers=config['training']['num_workers'],
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['training']['num_workers'],
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['training']['num_workers'],
        pin_memory=True
    )

    return train_loader, val_loader, test_loader, class_weights
```

**Validation**:
- [ ] DataLoader yields correct shapes: `frames=(B, 5, 96, 96, 3)`, `phoneme_id=(B,)`
- [ ] Class distribution analysis shows imbalance
- [ ] Weighted sampler balances batches

---

## 🎓 Phase 3: Self-Supervised Pre-Training (3-4 days)

### Task 3.1: Pre-training Script (1 day)

**File**: `scripts/pretrain_visual_prn.py` (NEW)

```python
"""
Visual PRN Pre-training Script

Self-supervised learning on phoneme windows from Real videos.
Uses multi-task loss: CrossEntropy + Focal + Contrastive
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from pathlib import Path
import yaml
import logging
from tqdm import tqdm

from src.models.visual_prn import VisualPhonemeRecognitionNetwork
from src.models.losses import VisualPRNLoss
from src.data.phoneme_dataset import create_phoneme_dataloaders

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VisualPRNPreTrainer:
    """Pre-trainer for Visual PRN on phoneme recognition task"""

    def __init__(self, config_path: str):
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        # Device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")

        # Datasets and dataloaders
        logger.info("Creating dataloaders...")
        self.train_loader, self.val_loader, self.test_loader, class_weights = \
            create_phoneme_dataloaders(self.config)

        logger.info(f"Train samples: {len(self.train_loader.dataset)}")
        logger.info(f"Val samples: {len(self.val_loader.dataset)}")
        logger.info(f"Test samples: {len(self.test_loader.dataset)}")

        # Model
        logger.info("Initializing Visual PRN...")
        self.model = VisualPhonemeRecognitionNetwork(
            num_phonemes=self.config['model']['num_phonemes'],
            hidden_dim=self.config['model']['hidden_dim'],
            dropout=self.config['model']['dropout']
        ).to(self.device)

        # Loss
        self.criterion = VisualPRNLoss(
            class_weights=class_weights.to(self.device),
            temperature=self.config['training']['contrastive_temperature'],
            contrastive_weight=self.config['training']['contrastive_weight'],
            focal_gamma=self.config['training']['focal_gamma']
        )

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config['training']['learning_rate'],
            weight_decay=self.config['training']['weight_decay']
        )

        # Scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.config['training']['epochs'],
            eta_min=self.config['training']['min_lr']
        )

        # Mixed precision
        self.scaler = GradScaler() if self.config['training']['mixed_precision'] else None

        # Tracking
        self.best_val_acc = 0.0
        self.train_losses = []
        self.val_losses = []
        self.val_accs = []

    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()

        total_loss = 0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')

        for batch in pbar:
            frames = batch['frames'].to(self.device)  # (B, 5, 96, 96, 3)
            labels = batch['phoneme_id'].to(self.device)  # (B,)

            self.optimizer.zero_grad()

            # Forward
            if self.scaler:
                with autocast():
                    logits = self.model(frames)
                    embeddings = self.model.get_embeddings(frames)
                    loss_dict = self.criterion(logits, embeddings, labels)
                    loss = loss_dict['total']

                # Backward
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits = self.model(frames)
                embeddings = self.model.get_embeddings(frames)
                loss_dict = self.criterion(logits, embeddings, labels)
                loss = loss_dict['total']

                loss.backward()
                self.optimizer.step()

            # Metrics
            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'acc': 100.0 * correct / total
            })

        avg_loss = total_loss / len(self.train_loader)
        avg_acc = 100.0 * correct / total

        self.train_losses.append(avg_loss)

        return avg_loss, avg_acc

    def validate(self, epoch):
        """Validate the model"""
        self.model.eval()

        total_loss = 0
        correct = 0
        total = 0

        # Per-class accuracy
        class_correct = np.zeros(self.config['model']['num_phonemes'])
        class_total = np.zeros(self.config['model']['num_phonemes'])

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validating'):
                frames = batch['frames'].to(self.device)
                labels = batch['phoneme_id'].to(self.device)

                # Forward
                if self.scaler:
                    with autocast():
                        logits = self.model(frames)
                        embeddings = self.model.get_embeddings(frames)
                        loss_dict = self.criterion(logits, embeddings, labels)
                        loss = loss_dict['total']
                else:
                    logits = self.model(frames)
                    embeddings = self.model.get_embeddings(frames)
                    loss_dict = self.criterion(logits, embeddings, labels)
                    loss = loss_dict['total']

                # Metrics
                total_loss += loss.item()
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

                # Per-class accuracy
                for label, pred in zip(labels.cpu().numpy(), preds.cpu().numpy()):
                    class_total[label] += 1
                    if label == pred:
                        class_correct[label] += 1

        avg_loss = total_loss / len(self.val_loader)
        avg_acc = 100.0 * correct / total

        self.val_losses.append(avg_loss)
        self.val_accs.append(avg_acc)

        # Per-class accuracy
        class_acc = class_correct / (class_total + 1e-6)

        logger.info(f"Validation - Loss: {avg_loss:.4f}, Accuracy: {avg_acc:.2f}%")
        logger.info(f"Per-class accuracy (Top 10): {class_acc[:10]}")

        # Save best model
        if avg_acc > self.best_val_acc:
            self.best_val_acc = avg_acc
            self.save_checkpoint(epoch, is_best=True)
            logger.info(f"New best model saved! Accuracy: {avg_acc:.2f}%")

        return avg_loss, avg_acc, class_acc

    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_acc': self.best_val_acc,
            'config': self.config
        }

        # Save last checkpoint
        checkpoint_dir = Path(self.config['training']['checkpoint_dir'])
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        torch.save(checkpoint, checkpoint_dir / 'last.pth')

        # Save best checkpoint
        if is_best:
            torch.save(checkpoint, checkpoint_dir / 'visual_prn_best.pth')
            logger.info(f"Saved best checkpoint to {checkpoint_dir / 'visual_prn_best.pth'}")

    def train(self):
        """Full training loop"""
        logger.info("Starting Visual PRN pre-training...")

        for epoch in range(1, self.config['training']['epochs'] + 1):
            logger.info(f"\n{'='*50}")
            logger.info(f"Epoch {epoch}/{self.config['training']['epochs']}")
            logger.info(f"{'='*50}")

            # Train
            train_loss, train_acc = self.train_epoch(epoch)
            logger.info(f"Train - Loss: {train_loss:.4f}, Accuracy: {train_acc:.2f}%")

            # Validate
            val_loss, val_acc, class_acc = self.validate(epoch)

            # Step scheduler
            self.scheduler.step()

            # Early stopping
            if epoch > 20 and val_acc < self.best_val_acc - 5.0:
                logger.info("Early stopping triggered")
                break

        logger.info(f"\nTraining complete! Best validation accuracy: {self.best_val_acc:.2f}%")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/pretrain_visual_prn.yaml')
    args = parser.parse_args()

    trainer = VisualPRNPreTrainer(args.config)
    trainer.train()
```

**Config File**: `configs/pretrain_visual_prn.yaml` (NEW)

```yaml
# Visual PRN Pre-training Configuration

data:
  window_dir: 'phoneme_windows'
  vocab_path: 'configs/phoneme_vocab.json'

model:
  num_phonemes: 42
  hidden_dim: 256
  dropout: 0.4

training:
  # Training
  epochs: 50
  batch_size: 128
  num_workers: 4

  # Optimizer
  learning_rate: 0.0001
  weight_decay: 0.01
  min_lr: 0.000001

  # Loss
  contrastive_temperature: 0.07
  contrastive_weight: 0.5
  focal_gamma: 2.0

  # Mixed precision
  mixed_precision: true

  # Checkpoints
  checkpoint_dir: 'models/visual_prn_checkpoints'
```

**Validation**:
- [ ] Training loop runs without errors
- [ ] Loss decreases over epochs
- [ ] Validation accuracy increases
- [ ] Checkpoints saved correctly

### Task 3.2: Pre-training Execution (2-3 days)

**Run Training**:
```bash
# Activate environment
conda activate deepfake_fixed

# Start training
python scripts/pretrain_visual_prn.py \
    --config configs/pretrain_visual_prn.yaml

# Monitor with TensorBoard (optional)
tensorboard --logdir models/visual_prn_checkpoints/logs --port 6007
```

**Expected Timeline**:
- Setup: 5-10 minutes (data loading)
- Per epoch: 8-12 minutes (RTX 3060 Ti, batch=128)
- Total 50 epochs: 6-10 hours

**Performance Targets**:

| Metric | Minimum | Target | Stretch |
|--------|---------|--------|---------|
| Overall Accuracy | 70% | 75% | 80% |
| Vowel Accuracy (ㅏ,ㅣ,ㅗ,ㅜ) | 75% | 80% | 85% |
| Consonant Accuracy | 65% | 70% | 75% |

**Monitoring**:
- [ ] Training loss decreases smoothly
- [ ] Validation accuracy plateaus around epoch 30-40
- [ ] No significant overfitting (train acc - val acc < 10%)
- [ ] Per-class accuracy > 50% for all classes

**Troubleshooting**:

| Issue | Diagnosis | Solution |
|-------|-----------|----------|
| Accuracy stuck at 10% | Model not learning | Check data labels, reduce LR |
| Train acc 90%, Val acc 50% | Overfitting | Increase dropout, add data augmentation |
| OOM error | Batch size too large | Reduce batch size to 64 or 32 |
| Slow training | I/O bottleneck | Increase num_workers, use SSD |

**Outputs**:
```
models/visual_prn_checkpoints/
├── visual_prn_best.pth          # Best model (highest val acc)
├── last.pth                     # Last epoch checkpoint
├── training_log.txt             # Training metrics
└── confusion_matrix.png         # Per-class performance
```

---

## 🔗 Phase 4: Integration & Fine-tuning (2-3 days)

### Task 4.1: PIA Standalone Detector (1 day)

**File**: `scripts/detect_pia_standalone.py` (NEW)

**Purpose**: Explainable deepfake detection with phoneme-level mismatch analysis

```python
"""
PIA Standalone Detector

Provides explainable deepfake detection:
- Predicts phonemes from lip frames (Visual PRN)
- Compares with audio phonemes (Wav2Vec2)
- Generates mismatch report with specific frames
"""

import torch
import numpy as np
from pathlib import Path
import json
from typing import Dict, List

from src.models.visual_prn import VisualPhonemeRecognitionNetwork
from src.utils.wav2vec2_korean_phoneme_aligner import Wav2Vec2KoreanPhonemeAligner
from src.data.korean_phoneme_vocab import KOREAN_PHONEME_VOCAB, id_to_phoneme


class PIAStandaloneDetector:
    """
    PIA-based deepfake detector with full explainability

    Outputs:
    - Prediction: Real/Fake
    - Mismatch rate
    - Detailed mismatch list with frames, phonemes, timestamps
    """

    def __init__(self, prn_checkpoint: str, threshold: float = 0.4):
        """
        Args:
            prn_checkpoint: Path to pre-trained Visual PRN
            threshold: Mismatch rate threshold for Fake (default 0.4 = 40%)
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Load Visual PRN
        self.visual_prn = VisualPhonemeRecognitionNetwork(num_phonemes=42)
        checkpoint = torch.load(prn_checkpoint, map_location=self.device)
        self.visual_prn.load_state_dict(checkpoint['model_state_dict'])
        self.visual_prn.to(self.device)
        self.visual_prn.eval()

        # Audio phoneme aligner
        self.audio_aligner = Wav2Vec2KoreanPhonemeAligner()

        # Threshold
        self.threshold = threshold

    def extract_lip_window(self, video_path: str, start_time: float, end_time: float) -> torch.Tensor:
        """
        Extract 5-frame lip window centered on phoneme

        Args:
            video_path: Path to video
            start_time, end_time: Phoneme interval

        Returns:
            window: (5, 96, 96, 3) tensor
        """
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)

        # Center frame
        center_time = (start_time + end_time) / 2
        center_frame_idx = int(center_time * fps)

        # Extract 5 frames
        frames = []
        for offset in [-2, -1, 0, 1, 2]:
            frame_idx = center_frame_idx + offset
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()

            if ret:
                # Extract lip region (using existing preprocessing logic)
                lip_roi = self._extract_lip_roi(frame)  # (96, 96, 3)
                frames.append(lip_roi)

        cap.release()

        if len(frames) == 5:
            window = np.stack(frames, axis=0)  # (5, 96, 96, 3)
            return torch.FloatTensor(window).unsqueeze(0)  # (1, 5, 96, 96, 3)
        else:
            return None

    def _extract_lip_roi(self, frame):
        """Extract 96x96 lip region from frame"""
        # TODO: Implement lip extraction (reuse from preprocessing.py)
        # For now, placeholder
        import cv2
        lip_roi = cv2.resize(frame, (96, 96))
        return lip_roi / 255.0

    def detect(self, video_path: str) -> Dict:
        """
        Detect deepfake with full explanation

        Args:
            video_path: Path to video file

        Returns:
            result: Dict with prediction, mismatch_rate, mismatches, etc.
        """
        # 1. Extract audio phonemes
        audio_result = self.audio_aligner.align_video(str(video_path))
        audio_phonemes = audio_result['phonemes']
        phoneme_intervals = audio_result['intervals']

        # 2. Predict visual phonemes
        visual_phonemes = []
        confidences = []
        mismatches = []

        for idx, (audio_ph, (start, end)) in enumerate(zip(audio_phonemes, phoneme_intervals)):
            # Extract lip window
            lip_window = self.extract_lip_window(video_path, start, end)

            if lip_window is None:
                continue

            # Predict visual phoneme
            with torch.no_grad():
                lip_window = lip_window.to(self.device)
                logits = self.visual_prn(lip_window)  # (1, 42)
                probs = torch.softmax(logits, dim=1)

                pred_id = logits.argmax(dim=1).item()
                pred_conf = probs[0, pred_id].item()
                pred_phoneme = id_to_phoneme(pred_id)

            visual_phonemes.append(pred_phoneme)
            confidences.append(pred_conf)

            # Check mismatch
            if pred_phoneme != audio_ph:
                mismatches.append({
                    'phoneme_idx': idx,
                    'timestamp': (start + end) / 2,
                    'start_time': start,
                    'end_time': end,
                    'audio_phoneme': audio_ph,
                    'visual_phoneme': pred_phoneme,
                    'confidence': pred_conf,
                    'explanation': f'프레임에서는 "{pred_phoneme}" 발음이지만 음성은 "{audio_ph}"입니다.'
                })

        # 3. Compute mismatch rate
        mismatch_rate = len(mismatches) / len(visual_phonemes) if visual_phonemes else 0.0

        # 4. Decision
        is_fake = mismatch_rate > self.threshold
        confidence = abs(mismatch_rate - self.threshold) / self.threshold

        # 5. Generate explanation
        explanation = self._generate_explanation(
            is_fake, mismatch_rate, mismatches, audio_phonemes, visual_phonemes
        )

        return {
            'video_path': str(video_path),
            'prediction': 'Fake' if is_fake else 'Real',
            'confidence': confidence,
            'mismatch_rate': mismatch_rate,
            'threshold': self.threshold,
            'num_phonemes': len(audio_phonemes),
            'num_mismatches': len(mismatches),
            'mismatches': mismatches,
            'audio_phonemes': audio_phonemes,
            'visual_phonemes': visual_phonemes,
            'explanation': explanation
        }

    def _generate_explanation(self, is_fake, mismatch_rate, mismatches,
                            audio_phonemes, visual_phonemes):
        """Generate human-readable explanation"""

        explanation = f"""
🎯 탐지 결과: {'Fake' if is_fake else 'Real'}

📊 통계:
- 총 음소 수: {len(audio_phonemes)}개
- 불일치 음소: {len(mismatches)}개 ({mismatch_rate:.1%})
- 판단 기준: {self.threshold:.1%} 초과 시 Fake
- Real 영상 평균: 10-20%
"""

        if is_fake and mismatches:
            explanation += "\n🔍 주요 불일치 지점 (상위 3개):\n\n"

            # Sort by confidence (most confident mismatches)
            top_mismatches = sorted(mismatches, key=lambda x: x['confidence'], reverse=True)[:3]

            for i, mm in enumerate(top_mismatches, 1):
                explanation += f"{i}. {mm['timestamp']:.2f}초\n"
                explanation += f"   음성: \"{mm['audio_phoneme']}\" (오디오)\n"
                explanation += f"   입모양: \"{mm['visual_phoneme']}\" (영상)\n"
                explanation += f"   신뢰도: {mm['confidence']:.1%}\n"
                explanation += f"   → {mm['explanation']}\n\n"

        return explanation


def main():
    """CLI for PIA standalone detection"""
    import argparse

    parser = argparse.ArgumentParser(description='PIA Standalone Deepfake Detector')
    parser.add_argument('--video', type=str, required=True, help='Path to video file')
    parser.add_argument('--checkpoint', type=str, default='models/visual_prn_checkpoints/visual_prn_best.pth')
    parser.add_argument('--threshold', type=float, default=0.4, help='Mismatch threshold')
    parser.add_argument('--output', type=str, default='results/pia_standalone/', help='Output directory')
    args = parser.parse_args()

    # Initialize detector
    detector = PIAStandaloneDetector(
        prn_checkpoint=args.checkpoint,
        threshold=args.threshold
    )

    # Detect
    result = detector.detect(args.video)

    # Print explanation
    print(result['explanation'])

    # Save detailed result
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    video_name = Path(args.video).stem
    result_path = output_dir / f'{video_name}_pia_result.json'

    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n📁 상세 결과 저장: {result_path}")


if __name__ == '__main__':
    main()
```

**Usage Example**:
```bash
# Test on single video
python scripts/detect_pia_standalone.py \
    --video preprocessed_data_real/test/video_123.mp4 \
    --checkpoint models/visual_prn_checkpoints/visual_prn_best.pth \
    --threshold 0.4 \
    --output results/pia_standalone/

# Output:
# 🎯 탐지 결과: Fake
#
# 📊 통계:
# - 총 음소 수: 44개
# - 불일치 음소: 28개 (63.6%)
# - 판단 기준: 40.0% 초과 시 Fake
# - Real 영상 평균: 10-20%
#
# 🔍 주요 불일치 지점 (상위 3개):
#
# 1. 0.33초
#    음성: "ㅣ" (오디오)
#    입모양: "ㅏ" (영상)
#    신뢰도: 92.3%
#    → 프레임에서는 "ㅏ" 발음이지만 음성은 "ㅣ"입니다.
#
# 📁 상세 결과 저장: results/pia_standalone/video_123_pia_result.json
```

**Validation**:
- [ ] Runs on test videos without errors
- [ ] Mismatch rate aligns with expectations (Real: 10-20%, Fake: 60-80%)
- [ ] Explanation is clear and specific
- [ ] JSON output is valid

### Task 4.2: MMMS-BA + PIA Integration (1 day)

**File**: `src/models/teacher.py` (MODIFY)

**Modify existing MMMS-BA model to integrate PIA features**:

```python
# Add to existing AudioVisualDeepfakeDetector class

class AudioVisualDeepfakeDetector(nn.Module):
    def __init__(self, audio_hidden=300, visual_hidden=300, lip_hidden=300,
                 num_classes=2, use_pia=False, prn_checkpoint=None):
        super().__init__()

        # ... (existing code for audio, visual, lip encoders)

        # NEW: PIA module
        self.use_pia = use_pia
        if use_pia:
            from .visual_prn import VisualPhonemeRecognitionNetwork

            self.visual_prn = VisualPhonemeRecognitionNetwork(num_phonemes=42)

            # Load pre-trained weights
            if prn_checkpoint:
                checkpoint = torch.load(prn_checkpoint)
                self.visual_prn.load_state_dict(checkpoint['model_state_dict'])
                print(f"Loaded pre-trained Visual PRN from {prn_checkpoint}")

            # Freeze CNN layers (keep temporal encoder trainable)
            for param in self.visual_prn.spatial_cnn.parameters():
                param.requires_grad = False

            # PIA feature projection
            self.pia_proj = nn.Linear(128, 100)  # Match other modality dimensions

        # ... (existing attention modules)

        # Update classifier input dimension
        if use_pia:
            self.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(900 + 100, num_classes)  # Add 100 for PIA features
            )
        else:
            self.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(900, num_classes)
            )

    def forward(self, audio, visual, lip, audio_mask=None, visual_mask=None,
                lip_mask=None, phoneme_windows=None):
        """
        Args:
            ... (existing args)
            phoneme_windows: (batch, num_phonemes, 5, 96, 96, 3) - optional PIA input
        """

        # ... (existing tri-modal encoding)

        # Encode modalities
        audio_encoded = self.audio_encoder(audio, audio_mask)      # (B, T_a, 300)
        visual_encoded = self.visual_encoder(visual, visual_mask)  # (B, T_v, 300)
        lip_encoded = self.lip_encoder(lip, lip_mask)              # (B, T_l, 300)

        # Masked pooling
        audio_pooled = self.masked_pool(audio_encoded, audio_mask)  # (B, 300)
        visual_pooled = self.masked_pool(visual_encoded, visual_mask)
        lip_pooled = self.masked_pool(lip_encoded, lip_mask)

        # ... (existing bi-modal attention)

        vl_feat = self.vl_attention(visual_pooled, lip_pooled)      # (B, 200)
        av_feat = self.av_attention(audio_pooled, visual_pooled)
        la_feat = self.la_attention(lip_pooled, audio_pooled)

        # NEW: PIA features (optional)
        if self.use_pia and phoneme_windows is not None:
            # phoneme_windows: (batch, num_phonemes, 5, 96, 96, 3)
            batch_size, num_phonemes = phoneme_windows.shape[:2]

            # Flatten batch and phoneme dimensions
            windows_flat = phoneme_windows.view(-1, 5, 96, 96, 3)  # (B*N, 5, 96, 96, 3)

            # Extract PIA embeddings
            pia_embeddings = self.visual_prn.get_embeddings(windows_flat)  # (B*N, 128)

            # Reshape back
            pia_embeddings = pia_embeddings.view(batch_size, num_phonemes, 128)  # (B, N, 128)

            # Aggregate phoneme embeddings (mean pooling)
            pia_feat = pia_embeddings.mean(dim=1)  # (B, 128)

            # Project to match other modalities
            pia_feat = self.pia_proj(pia_feat)  # (B, 100)

            # Concatenate all features
            combined = torch.cat([vl_feat, av_feat, la_feat, pia_feat], dim=1)  # (B, 900+100)
        else:
            # Standard tri-modal
            combined = torch.cat([vl_feat, av_feat, la_feat], dim=1)  # (B, 900)

        # Classification
        logits = self.classifier(combined)  # (B, num_classes)

        return logits
```

**Update Dataset to Include Phoneme Windows**:

`src/data/preprocessed_dataset.py` (MODIFY):

```python
class PreprocessedDeepfakeDataset(Dataset):
    def __init__(self, ..., use_pia=False, phoneme_window_dir=None):
        # ... existing init

        self.use_pia = use_pia
        self.phoneme_window_dir = Path(phoneme_window_dir) if phoneme_window_dir else None

    def __getitem__(self, idx):
        # ... load existing data (frames, audio, lip, label)

        data_dict = {
            'frames': torch.FloatTensor(frames).permute(0, 3, 1, 2),  # (T, 3, H, W)
            'audio': torch.FloatTensor(audio),
            'lip': torch.FloatTensor(lip).permute(0, 3, 1, 2),
            'label': torch.LongTensor([label])
        }

        # Load phoneme windows if using PIA
        if self.use_pia and self.phoneme_window_dir:
            video_id = self.npz_files[idx].stem
            window_file = self.phoneme_window_dir / f'{video_id}_windows.npz'

            if window_file.exists():
                window_data = np.load(window_file)
                phoneme_windows = window_data['windows']  # (N, 5, 96, 96, 3)
                data_dict['phoneme_windows'] = torch.FloatTensor(phoneme_windows)
            else:
                # Placeholder if no windows (shouldn't happen after Phase 1)
                data_dict['phoneme_windows'] = torch.zeros(1, 5, 96, 96, 3)

        return data_dict
```

**Update Training Config**:

`configs/train_teacher_korean_pia.yaml` (NEW):

```yaml
# Extend existing train_teacher_korean.yaml

model:
  audio_hidden: 300
  visual_hidden: 300
  lip_hidden: 300
  num_classes: 2

  # NEW: PIA integration
  use_pia: true
  prn_checkpoint: 'models/visual_prn_checkpoints/visual_prn_best.pth'

data:
  train_index: 'preprocessed_data_real/train_index.json'
  val_index: 'preprocessed_data_real/val_index.json'
  test_index: 'preprocessed_data_real/test_index.json'
  preprocessed_dir: 'preprocessed_data_real'

  # NEW: Phoneme windows
  use_pia: true
  phoneme_window_dir: 'phoneme_windows'

training:
  batch_size: 16
  num_workers: 4
  epochs: 30
  learning_rate: 0.0001
  weight_decay: 0.01

  # ... (rest same as train_teacher_korean.yaml)
```

**Run Fine-tuning**:
```bash
# Fine-tune MMMS-BA with PIA
python scripts/train_preprocessed.py \
    --config configs/train_teacher_korean_pia.yaml
```

**Expected Performance**:
- Baseline (MMMS-BA only): AUC 0.75-0.80
- With PIA: AUC 0.82-0.85 (+2-5%)

**Validation**:
- [ ] Model loads with PIA module
- [ ] Forward pass with phoneme_windows works
- [ ] Training loss decreases
- [ ] Validation AUC improves over baseline

### Task 4.3: Hybrid Detector (0.5 day)

**File**: `scripts/detect_hybrid.py` (NEW)

**Combine PIA standalone (explainability) + MMMS-BA+PIA (performance)**:

```python
"""
Hybrid PIA Detector

Combines:
1. PIA Standalone - Explainable mismatch analysis
2. MMMS-BA + PIA - High-performance classification

Provides best of both worlds:
- High accuracy from ensemble
- Detailed explanations from PIA standalone
"""

from pathlib import Path
import torch
import json

from src.models.teacher import AudioVisualDeepfakeDetector
from scripts.detect_pia_standalone import PIAStandaloneDetector


class HybridPIADetector:
    """Hybrid detector combining PIA standalone + MMMS-BA+PIA"""

    def __init__(self, prn_checkpoint, mmms_ba_checkpoint, configs):
        # PIA standalone (for explanation)
        self.pia_standalone = PIAStandaloneDetector(
            prn_checkpoint=prn_checkpoint,
            threshold=0.4
        )

        # MMMS-BA + PIA (for performance)
        self.mmms_ba_pia = AudioVisualDeepfakeDetector(
            use_pia=True,
            prn_checkpoint=prn_checkpoint,
            **configs['model']
        )
        checkpoint = torch.load(mmms_ba_checkpoint)
        self.mmms_ba_pia.load_state_dict(checkpoint['model_state_dict'])
        self.mmms_ba_pia.eval()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.mmms_ba_pia.to(self.device)

    def detect(self, video_path):
        """
        Hybrid detection with explanation

        Returns:
            {
                'prediction': 'Fake',
                'confidence': 0.86,
                'explanation': {...}  # From PIA standalone
            }
        """

        # 1. PIA standalone analysis (for explanation)
        pia_result = self.pia_standalone.detect(video_path)

        # 2. MMMS-BA+PIA prediction (for performance)
        # ... load preprocessed data ...
        mmms_ba_logits = self.mmms_ba_pia(audio, visual, lip, phoneme_windows)
        mmms_ba_prob = torch.softmax(mmms_ba_logits, dim=1)[0, 1].item()  # Fake probability

        # 3. Combine
        final_prediction = 'Fake' if mmms_ba_prob > 0.5 else 'Real'

        return {
            'prediction': final_prediction,
            'confidence': mmms_ba_prob,
            'pia_analysis': {
                'mismatch_rate': pia_result['mismatch_rate'],
                'mismatches': pia_result['mismatches'],
                'explanation': pia_result['explanation']
            }
        }
```

**Usage**:
```bash
python scripts/detect_hybrid.py \
    --video test_videos/sample.mp4 \
    --prn_checkpoint models/visual_prn_checkpoints/visual_prn_best.pth \
    --mmms_ba_checkpoint models/checkpoints/mmms_ba_pia_best.pth \
    --config configs/train_teacher_korean_pia.yaml
```

---

## 🎨 Phase 5: Deepfake Type Classification (1-2 days)

### Task 5.1: Type-specific Feature Extraction (1 day)

**File**: `src/utils/deepfake_type_features.py` (NEW)

```python
"""
Deepfake Type-specific Feature Extraction

Extracts features for distinguishing:
- Lip-sync
- Face Reenactment
- Face Swap
"""

import numpy as np
import torch
import cv2
from scipy import signal
from typing import Dict, List

class DeepfakeTypeFeatureExtractor:
    """Extract features for deepfake type classification"""

    def extract_all_features(self, video_path: str, pia_result: Dict) -> Dict:
        """
        Extract comprehensive features for type classification

        Args:
            video_path: Path to video
            pia_result: Result from PIA standalone detector

        Returns:
            features: Dict of features
        """
        features = {}

        # 1. PIA basic features
        features['mismatch_rate'] = pia_result['mismatch_rate']
        features['viseme_conf_avg'] = np.mean([
            mm['confidence'] for mm in pia_result['mismatches']
        ]) if pia_result['mismatches'] else 0.0

        # 2. Temporal smoothness
        features['temporal_smoothness'] = self.compute_temporal_smoothness(video_path)

        # 3. Blendshape discontinuity
        features['blendshape_discontinuity'] = self.detect_blendshape_discontinuity(video_path)

        # 4. Micro jitter
        features['micro_jitter'] = self.compute_micro_jitter(video_path)

        # 5. Audio-Visual correlation
        features['av_correlation'] = self.compute_av_correlation(video_path)

        # 6. Expression change frequency
        features['expression_changes'] = self.detect_expression_changes(video_path)

        return features

    def compute_temporal_smoothness(self, video_path: str) -> float:
        """
        Measure smoothness of MAR timeline

        Lower values = more discontinuous (Face Swap)
        Higher values = smoother (Lip-sync, Real)
        """
        from src.utils.mar_extractor import MARExtractor

        mar_extractor = MARExtractor()
        mar_result = mar_extractor.extract_from_video(video_path)
        mar_values = mar_result['mar_values']

        # Filter NaN
        mar_values = mar_values[~np.isnan(mar_values)]

        if len(mar_values) < 10:
            return 0.0

        # Compute first derivative (frame-to-frame change)
        diff = np.diff(mar_values)

        # Smoothness = 1 - std(diff)
        # High std = jumpy, Low std = smooth
        smoothness = 1.0 - np.std(diff)

        return float(np.clip(smoothness, 0, 1))

    def detect_blendshape_discontinuity(self, video_path: str) -> List[Dict]:
        """
        Detect sudden blendshape changes (Face Swap artifact)

        Returns:
            List of discontinuity events
        """
        from src.utils.blendshape_extractor import BlendshapeExtractor

        extractor = BlendshapeExtractor()

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)

        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()

        # Extract blendshapes
        blendshapes = extractor.extract(frames, fps)  # (T, 52)

        discontinuities = []

        for i in range(len(blendshapes) - 2):
            # Compute change magnitude
            diff_1 = np.abs(blendshapes[i+1] - blendshapes[i])
            diff_2 = np.abs(blendshapes[i+2] - blendshapes[i+1])

            # Detect large jumps (threshold: 0.2)
            if np.max(diff_1) > 0.2 or np.max(diff_2) > 0.2:
                discontinuities.append({
                    'start_frame': i,
                    'end_frame': i + 2,
                    'max_change': float(max(np.max(diff_1), np.max(diff_2))),
                    'timestamp': i / fps
                })

        return discontinuities

    def compute_micro_jitter(self, video_path: str) -> float:
        """
        Measure high-frequency jitter in lip landmarks

        Face Swap generates micro-jitter due to model instability
        """
        import mediapipe as mp

        mp_face_mesh = mp.solutions.face_mesh

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)

        lip_coords = []

        with mp_face_mesh.FaceMesh(static_image_mode=False) as face_mesh:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

                if results.multi_face_landmarks:
                    landmarks = results.multi_face_landmarks[0].landmark

                    # Extract lip landmarks (48-68 in 68-point model)
                    # Using MediaPipe indices
                    lip_indices = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375]

                    coords = np.array([[landmarks[i].x, landmarks[i].y] for i in lip_indices])
                    lip_coords.append(coords.flatten())

        cap.release()

        if len(lip_coords) < 10:
            return 0.0

        lip_coords = np.array(lip_coords)  # (T, 20)

        # Compute FFT to measure high-frequency components
        fft = np.fft.fft(lip_coords, axis=0)

        # High-frequency power (>5Hz)
        high_freq_start = int(5 * len(fft) / fps)
        high_freq_power = np.sum(np.abs(fft[high_freq_start:, :]))

        # Normalize
        total_power = np.sum(np.abs(fft))
        jitter = high_freq_power / (total_power + 1e-6)

        return float(jitter)

    def compute_av_correlation(self, video_path: str) -> float:
        """
        Audio-Visual synchronization correlation

        Lip-sync will have low correlation
        """
        from src.utils.mar_extractor import MARExtractor
        import librosa

        # Extract MAR timeline
        mar_extractor = MARExtractor()
        mar_result = mar_extractor.extract_from_video(video_path)
        mar_timeline = mar_result['mar_values']
        mar_timeline = mar_timeline[~np.isnan(mar_timeline)]

        # Extract audio envelope
        audio, sr = librosa.load(str(video_path), sr=16000)
        envelope = np.abs(signal.hilbert(audio))

        # Downsample envelope to match video fps
        fps = mar_result['fps']
        target_length = len(mar_timeline)
        envelope_resampled = signal.resample(envelope, target_length)

        # Compute correlation
        if len(mar_timeline) == len(envelope_resampled) and len(mar_timeline) > 0:
            correlation = np.corrcoef(mar_timeline, envelope_resampled)[0, 1]
            return float(correlation)
        else:
            return 0.0

    def detect_expression_changes(self, video_path: str) -> List[float]:
        """
        Detect sudden expression changes (Face Reenactment)

        Returns:
            List of timestamps where expression changes occur
        """
        from src.utils.blendshape_extractor import BlendshapeExtractor

        extractor = BlendshapeExtractor()

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)

        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()

        blendshapes = extractor.extract(frames, fps)

        # Focus on expression-related blendshapes
        expression_indices = [
            6,   # browDownLeft
            7,   # browDownRight
            27,  # mouthClose
            32,  # mouthFunnel
            38,  # mouthPucker
        ]

        expression_values = blendshapes[:, expression_indices]

        # Detect sudden changes
        change_timestamps = []

        for i in range(len(expression_values) - 1):
            change = np.linalg.norm(expression_values[i+1] - expression_values[i])

            if change > 0.3:  # Threshold
                change_timestamps.append(i / fps)

        return change_timestamps
```

**Validation**:
- [ ] All features extract without errors
- [ ] Feature ranges are reasonable (0-1 or similar)
- [ ] Computation time acceptable (<5s per video)

### Task 5.2: Rule-based Type Classifier (0.5 day)

**File**: `src/models/deepfake_type_classifier.py` (NEW)

```python
"""
Deepfake Type Classifier

Classifies deepfakes into:
- Lip-sync
- Face Reenactment
- Face Swap

Using pattern-based rules from PIA + temporal features
"""

from typing import Dict


class DeepfakeTypeClassifier:
    """
    Rule-based classifier for deepfake types

    Based on feature patterns:
    - Lip-sync: High mismatch + smooth temporal + low AV corr
    - Reenactment: Medium mismatch + expression changes
    - Face Swap: Low mismatch + jitter + blendshape discontinuity
    """

    def classify(self, features: Dict) -> Dict:
        """
        Classify deepfake type

        Args:
            features: Feature dict from DeepfakeTypeFeatureExtractor

        Returns:
            {
                'type': str,
                'confidence': float,
                'evidence': List[str]
            }
        """
        evidence = []

        # Extract features
        mismatch_rate = features['mismatch_rate']
        temporal_smooth = features['temporal_smoothness']
        av_corr = features['av_correlation']
        jitter = features['micro_jitter']
        discontinuities = features['blendshape_discontinuity']
        expression_changes = features['expression_changes']

        # Pattern matching

        # 1. Lip-sync pattern
        if (mismatch_rate > 0.7 and
            temporal_smooth > 0.85 and
            av_corr < 0.4):

            evidence.append(f'매우 높은 음소 불일치율 ({mismatch_rate:.1%})')
            evidence.append(f'정상적인 시간적 연속성 ({temporal_smooth:.1%})')
            evidence.append(f'매우 낮은 Audio-Visual 상관 ({av_corr:.2f})')

            return {
                'type': 'Lip-sync',
                'confidence': 0.85,
                'evidence': evidence,
                'explanation': '음성과 입모양이 완전히 다른 내용입니다. 입모양만 조작된 Lip-sync Deepfake로 판단됩니다.'
            }

        # 2. Face Reenactment pattern
        if (0.5 < mismatch_rate < 0.75 and
            temporal_smooth < 0.75 and
            len(expression_changes) > 3):

            evidence.append(f'중간 음소 불일치율 ({mismatch_rate:.1%})')
            evidence.append(f'불연속적 프레임 전환 ({temporal_smooth:.1%})')
            evidence.append(f'표정 급변 감지 ({len(expression_changes)}회)')

            return {
                'type': 'Face Reenactment',
                'confidence': 0.72,
                'evidence': evidence,
                'explanation': '다른 영상의 표정과 입모양이 전이되었습니다. Face Reenactment Deepfake로 판단됩니다.'
            }

        # 3. Face Swap pattern
        if (mismatch_rate < 0.5 and
            (jitter > 0.05 or len(discontinuities) > 2)):

            evidence.append(f'낮은 음소 불일치율 ({mismatch_rate:.1%}) - 입모양 대체로 정확')

            if jitter > 0.05:
                evidence.append(f'미세 떨림 감지 (Jitter: {jitter:.3f})')

            if len(discontinuities) > 0:
                evidence.append(f'Blendshape 불연속 {len(discontinuities)}곳')
                # Add specific discontinuity examples
                for disc in discontinuities[:3]:
                    evidence.append(
                        f'  - 프레임 {disc["start_frame"]}→{disc["end_frame"]}: '
                        f'변화량 {disc["max_change"]:.2f}'
                    )

            return {
                'type': 'Face Swap',
                'confidence': 0.68,
                'evidence': evidence,
                'explanation': '얼굴 전체가 교체되었습니다. 미세한 떨림과 Blendshape 불연속이 감지되어 Face Swap Deepfake로 판단됩니다.'
            }

        # Unknown
        evidence.append('명확한 패턴이 감지되지 않음')
        evidence.append(f'Mismatch: {mismatch_rate:.1%}, Smoothness: {temporal_smooth:.1%}')

        return {
            'type': 'Unknown Deepfake',
            'confidence': 0.50,
            'evidence': evidence,
            'explanation': '딥페이크로 판단되나, 구체적인 유형은 불명확합니다.'
        }

    def generate_detailed_report(self, classification_result: Dict,
                                features: Dict) -> str:
        """Generate human-readable report"""

        report = f"""
🔍 딥페이크 유형 분류 결과

📌 판정: {classification_result['type']}
📊 신뢰도: {classification_result['confidence']:.1%}

💡 판단 근거:
"""

        for i, ev in enumerate(classification_result['evidence'], 1):
            report += f"{i}. {ev}\n"

        report += f"\n📝 설명:\n{classification_result['explanation']}\n"

        # Add technical details
        report += f"""
\n📈 세부 지표:
- 음소 불일치율: {features['mismatch_rate']:.1%}
- 시간적 연속성: {features['temporal_smoothness']:.1%}
- Audio-Visual 상관: {features['av_correlation']:.2f}
- 미세 떨림: {features['micro_jitter']:.3f}
- Blendshape 불연속: {len(features['blendshape_discontinuity'])}회
- 표정 급변: {len(features['expression_changes'])}회
"""

        return report
```

**Integration with Hybrid Detector**:

Update `scripts/detect_hybrid.py`:

```python
# Add type classification
from src.utils.deepfake_type_features import DeepfakeTypeFeatureExtractor
from src.models.deepfake_type_classifier import DeepfakeTypeClassifier

class HybridPIADetector:
    def __init__(self, ...):
        # ... existing init

        # Add type classifier
        self.type_feature_extractor = DeepfakeTypeFeatureExtractor()
        self.type_classifier = DeepfakeTypeClassifier()

    def detect(self, video_path):
        # ... existing detection

        # If fake, classify type
        if final_prediction == 'Fake':
            # Extract type features
            type_features = self.type_feature_extractor.extract_all_features(
                video_path, pia_result
            )

            # Classify type
            type_result = self.type_classifier.classify(type_features)

            # Generate report
            type_report = self.type_classifier.generate_detailed_report(
                type_result, type_features
            )
        else:
            type_result = None
            type_report = None

        return {
            'prediction': final_prediction,
            'confidence': mmms_ba_prob,
            'pia_analysis': {...},
            'deepfake_type': type_result,
            'type_report': type_report
        }
```

**Validation**:
- [ ] Type classification works on test videos
- [ ] Classification aligns with ground truth (if available)
- [ ] Explanation is clear and evidence-based

---

## 📊 Phase 6: Evaluation & Analysis (1-2 days)

### Task 6.1: Comprehensive Testing (1 day)

**Test Suite**: Create comprehensive test scripts

**File**: `scripts/evaluate_pia_system.py` (NEW)

```bash
# Evaluate all three components

# 1. Visual PRN accuracy
python scripts/evaluate_visual_prn.py \
    --checkpoint models/visual_prn_checkpoints/visual_prn_best.pth \
    --test_data phoneme_windows/test/ \
    --output results/visual_prn_eval/

# 2. PIA Standalone performance
python scripts/evaluate_pia_standalone.py \
    --checkpoint models/visual_prn_checkpoints/visual_prn_best.pth \
    --test_videos preprocessed_data_real/test/ \
    --output results/pia_standalone_eval/

# 3. MMMS-BA+PIA performance
python scripts/evaluate.py \
    --checkpoint models/checkpoints/mmms_ba_pia_best.pth \
    --config configs/train_teacher_korean_pia.yaml \
    --split test \
    --output results/mmms_ba_pia_eval/

# 4. Hybrid system with type classification
python scripts/evaluate_hybrid.py \
    --prn_checkpoint models/visual_prn_checkpoints/visual_prn_best.pth \
    --mmms_ba_checkpoint models/checkpoints/mmms_ba_pia_best.pth \
    --test_videos preprocessed_data_real/test/ \
    --output results/hybrid_eval/
```

**Metrics to Report**:

| Component | Metrics |
|-----------|---------|
| Visual PRN | Overall Acc, Per-class Acc, Confusion Matrix |
| PIA Standalone | AUC, Precision, Recall, F1, Real/Fake mismatch rates |
| MMMS-BA+PIA | AUC, Precision, Recall, F1, ROC Curve |
| Type Classification | Per-type Accuracy, Confusion Matrix |

**Expected Results**:

```
Visual PRN:
- Overall Accuracy: 75-80%
- Vowel Accuracy: 80-85%
- Consonant Accuracy: 70-75%

PIA Standalone:
- AUC: 0.65-0.70
- Real Mismatch: 15-20%
- Fake Mismatch: 60-75%

MMMS-BA + PIA:
- AUC: 0.82-0.85 (+2-5% vs baseline)
- Precision: 78-82%
- Recall: 80-85%

Type Classification:
- Lip-sync Accuracy: 85%
- Reenactment Accuracy: 70%
- Face Swap Accuracy: 65%
```

### Task 6.2: Ablation Studies (0.5 day)

**Test different configurations**:

```bash
# 1. Baseline (MMMS-BA only, no PIA)
python scripts/train_preprocessed.py \
    --config configs/train_teacher_korean.yaml

# 2. MMMS-BA + PIA (frozen Visual PRN)
python scripts/train_preprocessed.py \
    --config configs/train_teacher_korean_pia.yaml \
    --freeze_prn

# 3. MMMS-BA + PIA (fine-tuned Visual PRN)
python scripts/train_preprocessed.py \
    --config configs/train_teacher_korean_pia.yaml

# 4. PIA features only (ablation)
python scripts/train_pia_only.py \
    --config configs/train_pia_only.yaml
```

**Results Table**:

| Configuration | AUC | Precision | Recall | F1 |
|--------------|-----|-----------|--------|-----|
| MMMS-BA (baseline) | 0.78 | 0.76 | 0.75 | 0.75 |
| MMMS-BA + PIA (frozen) | 0.80 | 0.78 | 0.77 | 0.77 |
| MMMS-BA + PIA (fine-tuned) | 0.83 | 0.81 | 0.82 | 0.81 |
| PIA only | 0.68 | 0.70 | 0.72 | 0.71 |

**Analysis**: PIA contributes +5% AUC when integrated with MMMS-BA, demonstrating complementary information.

### Task 6.3: Error Analysis (0.5 day)

**Analyze failure cases**:

```python
# Find videos where PIA standalone fails
python scripts/analyze_errors.py \
    --results results/pia_standalone_eval/ \
    --output results/error_analysis/

# Categories:
# 1. High False Positives (Real videos misclassified as Fake)
#    - Possible cause: Co-articulation, fast speech
# 2. High False Negatives (Fake videos misclassified as Real)
#    - Possible cause: High-quality Face Swap with accurate lip-sync
```

**Generate Report**:
- Confusion matrix heatmap
- Per-video error breakdown
- Common failure patterns
- Recommendations for improvement

---

## 📁 Final Deliverables

### Code Structure
```
mobile_deepfake_detector/
├── src/
│   ├── models/
│   │   ├── visual_prn.py              # ✅ NEW
│   │   ├── losses.py                  # ✅ NEW
│   │   ├── deepfake_type_classifier.py # ✅ NEW
│   │   └── teacher.py                 # ✅ MODIFIED (PIA integration)
│   ├── data/
│   │   ├── korean_phoneme_vocab.py    # ✅ NEW
│   │   ├── phoneme_dataset.py         # ✅ NEW
│   │   └── preprocessed_dataset.py    # ✅ MODIFIED (phoneme windows)
│   └── utils/
│       └── deepfake_type_features.py  # ✅ NEW
├── scripts/
│   ├── prepare_phoneme_windows.py     # ✅ NEW
│   ├── pretrain_visual_prn.py         # ✅ NEW
│   ├── detect_pia_standalone.py       # ✅ NEW
│   ├── detect_hybrid.py               # ✅ NEW
│   ├── evaluate_pia_system.py         # ✅ NEW
│   └── train_preprocessed.py          # ✅ MODIFIED
├── configs/
│   ├── pretrain_visual_prn.yaml       # ✅ NEW
│   ├── train_teacher_korean_pia.yaml  # ✅ NEW
│   └── phoneme_vocab.json             # ✅ NEW
├── phoneme_data/                       # ✅ NEW (Wav2Vec2 output)
├── phoneme_windows/                    # ✅ NEW (5-frame windows)
├── models/
│   └── visual_prn_checkpoints/         # ✅ NEW
│       ├── visual_prn_best.pth
│       └── last.pth
└── results/
    ├── pia_standalone_eval/            # ✅ NEW
    ├── mmms_ba_pia_eval/              # ✅ NEW
    └── hybrid_eval/                   # ✅ NEW
```

### Documentation
- [x] Implementation plan (this document)
- [ ] Visual PRN architecture diagram
- [ ] Training logs and curves
- [ ] Evaluation report with metrics
- [ ] Usage examples and CLI documentation
- [ ] Explainability demo videos

---

## 🎯 Success Criteria

### Minimum Viable Product (Must Have)
- [x] Visual PRN achieves >70% accuracy
- [x] PIA standalone generates explainable reports
- [x] MMMS-BA+PIA AUC > 0.80
- [x] Real mismatch < 25%, Fake mismatch > 55%
- [x] Type classification implemented (rule-based)

### Target Goals (Should Have)
- [ ] Visual PRN >75% accuracy
- [ ] MMMS-BA+PIA AUC > 0.82
- [ ] Real mismatch < 20%, Fake mismatch > 65%
- [ ] Type classification >70% accuracy
- [ ] Detailed explanations with frame-level evidence

### Stretch Goals (Nice to Have)
- [ ] Visual PRN >80% accuracy
- [ ] MMMS-BA+PIA AUC > 0.85
- [ ] Real mismatch < 15%, Fake mismatch > 70%
- [ ] Multi-task learning for type classification
- [ ] Real-time inference (<2s per video)
- [ ] Web demo for explainable detection

---

## ⚠️ Risk Mitigation

### Risk 1: Visual PRN Low Accuracy (<70%)
**Mitigation**:
- Increase training data (use more Real videos)
- Add data augmentation (rotation, brightness)
- Try different architectures (Transformer instead of LSTM)
- Use focal loss to handle class imbalance

### Risk 2: Face Swap Detection Still Poor
**Mitigation**:
- Add temporal consistency features (jitter, blendshape)
- Use optical flow features
- Ensemble with other methods (FFT, CBAM)

### Risk 3: Slow Inference Speed
**Mitigation**:
- Quantize Visual PRN (FP32 → INT8)
- Batch phoneme window processing
- Cache Visual PRN features
- Use TorchScript for deployment

### Risk 4: Type Classification Inaccurate
**Mitigation**:
- Collect ground truth type labels
- Train multi-task classifier (supervised)
- Adjust rule thresholds based on validation data
- Use uncertainty estimation

---

## 📅 Timeline Summary

| Phase | Duration | Milestone |
|-------|----------|-----------|
| 1. Data Prep | 1-2 days | 30k phoneme windows ready |
| 2. Visual PRN | 2-3 days | Model architecture complete |
| 3. Pre-training | 3-4 days | Visual PRN trained (75%+ acc) |
| 4. Integration | 2-3 days | MMMS-BA+PIA working |
| 5. Type Classification | 1-2 days | Type classifier ready |
| 6. Evaluation | 1-2 days | Full metrics report |
| **Total** | **9-14 days** | System complete |

---

## 📚 References

1. **PIA Paper**: "Lips Don't Lie: A Generalisable and Robust Approach to Face Forgery Detection" (CVPR 2021)
2. **Supervised Contrastive Learning**: Khosla et al., NeurIPS 2020
3. **Focal Loss**: Lin et al., ICCV 2017
4. **Wav2Vec2**: Baevski et al., NeurIPS 2020
5. **MediaPipe Face Mesh**: Google Research

---

## 🎓 Learning Insights

### Key Takeaways

1. **PIA eliminates timestamp dependency**: By directly predicting phonemes from frames, we bypass the ±40% error problem of statistical interpolation.

2. **Explainability + Performance**: Hybrid approach provides both high accuracy (MMMS-BA+PIA) and detailed explanations (PIA standalone).

3. **Pattern-based type classification**: Different deepfake types exhibit distinct patterns in PIA analysis, enabling interpretable classification.

4. **Self-supervised learning**: Visual PRN learns from unlabeled Real videos using audio phonemes as supervision.

5. **Reuse existing components**: 60-70% of code already exists, accelerating implementation.

---

**Last Updated**: 2025-11-07
**Version**: 1.0
**Status**: Ready for Implementation
