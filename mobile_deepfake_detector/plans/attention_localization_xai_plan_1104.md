# MMMS-BA Attention Localization & XAI Implementation Plan

**Date**: 2025-11-04
**Goal**: Implement tri-modal bi-modal attention with localization capabilities to identify and explain deepfake segments using Lip-Audio (L-A) attention as the primary detector.

---

## Overview

This plan implements **attention-based deepfake localization** and **explainable AI (XAI)** for the Korean short-form video deepfake detector. The system will:

1. Extract attention weights from all 3 bi-modal attention pairs (V-L, L-A, A-V)
2. Identify suspicious temporal segments using attention scores
3. Generate Korean-language explanations for detected deepfakes

---

## Phase 1: Update CLAUDE.md with MMMS-BA References

### Goal
Ensure all future MMMS-BA work references the official paper and open-source code

### File to Modify
`E:\capstone\CLAUDE.md`

### Changes
Add new section after "## Model Architecture":

```markdown
## MMMS-BA Implementation Guidelines

**CRITICAL REFERENCES**: When implementing or modifying MMMS-BA attention mechanisms, ALWAYS consult:

### Primary References

1. **Paper**: `E:\capstone\Contextual Cross-Modal Attention for Audio-Visual Deepfake Detection and Localization.pdf`
   - Section 3.2: Bi-Modal Attention architecture (pages 3-4)
   - Section 3.3: Localization using attention scores
   - Table 7: Ablation study - ALL 3 attention pairs required for best performance

2. **Official Implementation**: `E:\capstone\audio-visual-deepfake-main\contextual-cross-modal-attention\trimodal_attention_models.py`
   - `bi_modal_attention()` function (lines 112-138)
   - Tri-modal architecture with Visual-Lip, Lip-Audio, Audio-Visual attention

### Key Architecture Principles

- **Use ALL 3 attention pairs**: Visual-Lip (V-L) + Lip-Audio (L-A) + Audio-Visual (A-V)
- **L-A Attention Priority**: 92.4% AUC standalone - critical for Korean phoneme detection
- **Combined Performance**: 98.9% AUC when all three attention pairs used together
- **Attention Interpretation**: Low scores (<0.5) indicate cross-modal inconsistency → Fake detection

### Attention-Based Localization Strategy

From paper Section 3.3:

1. Compute attention scores for each temporal segment
2. Aggregate per-sequence scores (mean over attention weights)
3. Apply threshold (τ=0.5) to identify suspicious segments
4. Low L-A attention → audio-lip mismatch → deepfake segment

### Reference Implementation (TensorFlow/Keras)

```python
# From trimodal_attention_models.py lines 112-138
def bi_modal_attention(x, y):
    '''
    .  stands for dot product
    *  stands for elemwise multiplication
    {} stands for concatenation

    m1 = x . transpose(y) ||  m2 = y . transpose(x)
    n1 = softmax(m1)      ||  n2 = softmax(m2)
    o1 = n1 . y           ||  o2 = m2 . x
    a1 = o1 * x           ||  a2 = o2 * y

    return {a1, a2}
    '''

    m1 = dot([x, y], axes=[2, 2])
    n1 = Activation('softmax')(m1)  # ← attention weights (extract this!)
    o1 = dot([n1, y], axes=[2, 1])
    a1 = multiply([o1, x])

    m2 = dot([y, x], axes=[2, 2])
    n2 = Activation('softmax')(m2)  # ← attention weights (extract this!)
    o2 = dot([n2, x], axes=[2, 1])
    a2 = multiply([o2, y])

    return concatenate([a1, a2])
```

**PyTorch Equivalent**: Already implemented in `src/models/attention.py` with `return_attention` parameter
```

---

## Phase 2: Add Attention Extraction to MMMSBA

### Goal
Modify `teacher.py` to return attention weights for localization

### File to Modify
`mobile_deepfake_detector/src/models/teacher.py`

### Implementation Steps

#### Step 1: Update `forward()` signature

**Location**: `teacher.py:320`

```python
def forward(
    self,
    audio: torch.Tensor,
    frames: torch.Tensor,
    lip: torch.Tensor,
    audio_mask: torch.Tensor = None,
    frames_mask: torch.Tensor = None,
    return_attention: bool = False  # NEW PARAMETER
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict]]:
    """
    Forward pass with optional attention extraction

    Args:
        audio: Audio features (B, T_audio, audio_dim)
        frames: Visual frames (B, T_frames, 3, H, W)
        lip: Lip frames (B, T_lip, 3, lip_H, lip_W)
        audio_mask: Audio mask (B, T_audio)
        frames_mask: Frames mask (B, T_frames)
        return_attention: If True, return attention weights for localization

    Returns:
        If return_attention=False:
            logits: Classification logits (B, num_classes)
        If return_attention=True:
            (logits, attention_dict): Logits + attention weights/scores
    """
```

#### Step 2: Modify attention calls to extract weights

**Location**: `teacher.py:356-364` (in the bi_modal attention block)

**BEFORE**:
```python
# Visual-Lip attention
vl_att = self.attention_vl(visual_dense, lip_dense, frames_mask, frames_mask)

# Audio-Visual attention
av_att = self.attention_av(audio_dense, visual_dense, audio_mask, frames_mask)

# Lip-Audio attention
la_att = self.attention_la(lip_dense, audio_dense, frames_mask, audio_mask)
```

**AFTER**:
```python
# Visual-Lip attention
if return_attention:
    vl_att, (vl_attn_xy, vl_attn_yx) = self.attention_vl(
        visual_dense, lip_dense, frames_mask, frames_mask, return_attention=True
    )
else:
    vl_att = self.attention_vl(visual_dense, lip_dense, frames_mask, frames_mask)

# Audio-Visual attention
if return_attention:
    av_att, (av_attn_xy, av_attn_yx) = self.attention_av(
        audio_dense, visual_dense, audio_mask, frames_mask, return_attention=True
    )
else:
    av_att = self.attention_av(audio_dense, visual_dense, audio_mask, frames_mask)

# Lip-Audio attention (PRIMARY for Korean phoneme detection)
if return_attention:
    la_att, (la_attn_xy, la_attn_yx) = self.attention_la(
        lip_dense, audio_dense, frames_mask, audio_mask, return_attention=True
    )
else:
    la_att = self.attention_la(lip_dense, audio_dense, frames_mask, audio_mask)
```

#### Step 3: Compute per-sequence attention scores

**Location**: After attention computation, before pooling (new code block)

```python
if return_attention:
    # Aggregate attention scores per temporal sequence
    # Shape: (B, T_source, T_target) → (B, T_source)

    # Visual-Lip scores (B, T_frames)
    vl_scores = vl_attn_xy.mean(dim=-1)  # Mean over lip dimension

    # Lip-Audio scores (B, T_frames) - PRIMARY DETECTOR
    la_scores = la_attn_xy.mean(dim=-1)  # Mean over audio dimension

    # Audio-Visual scores (B, T_audio)
    av_scores = av_attn_xy.mean(dim=-1)  # Mean over visual dimension

    # For combined score, we need to align temporal dimensions
    # Use frames dimension as reference (most common)
    # Interpolate av_scores if needed to match frames dimension
    if av_scores.size(1) != vl_scores.size(1):
        av_scores_aligned = F.interpolate(
            av_scores.unsqueeze(1),  # (B, 1, T_audio)
            size=vl_scores.size(1),   # Target: T_frames
            mode='linear',
            align_corners=False
        ).squeeze(1)  # (B, T_frames)
    else:
        av_scores_aligned = av_scores

    # Combined attention score (average of all three)
    # Shape: (B, T_frames)
    combined_scores = (vl_scores + la_scores + av_scores_aligned) / 3.0

    # Identify suspicious segments (threshold from paper: τ=0.5)
    threshold = 0.5
    fake_mask = combined_scores < threshold  # (B, T_frames)

    # Get indices of fake segments: (N, 2) where N = number of segments
    # Each row: [batch_idx, time_idx]
    fake_segments = fake_mask.nonzero(as_tuple=False)
```

#### Step 4: Return attention dictionary

**Location**: Before the final return statement (teacher.py:~410)

```python
# === Classification ===
logits = self.classifier(merged)  # (B, num_classes)

# === Return with or without attention ===
if return_attention:
    attention_dict = {
        # Raw attention weights (for visualization)
        'vl_attention': (vl_attn_xy, vl_attn_yx),  # Visual→Lip, Lip→Visual
        'la_attention': (la_attn_xy, la_attn_yx),  # Lip→Audio, Audio→Lip
        'av_attention': (av_attn_xy, av_attn_yx),  # Audio→Visual, Visual→Audio

        # Per-sequence attention scores for localization
        'vl_scores': vl_scores,          # (B, T_frames)
        'la_scores': la_scores,          # (B, T_frames) - PRIMARY
        'av_scores': av_scores_aligned,  # (B, T_frames)
        'combined_scores': combined_scores,  # (B, T_frames)

        # Detected fake segments
        'fake_mask': fake_mask,          # (B, T_frames) boolean mask
        'fake_segments': fake_segments,  # (N, 2) [batch_idx, time_idx]
        'threshold': threshold,          # 0.5

        # Temporal information
        'fps': 30,  # Frames per second (for timestamp conversion)
    }
    return logits, attention_dict
else:
    return logits
```

#### Step 5: Add type hints import

**Location**: Top of file (teacher.py:12)

```python
from typing import Dict, Tuple, Union
```

---

## Phase 3: Create XAI Explanation Generator

### Goal
Generate human-readable Korean explanations for detected deepfake segments

### New Directory
`mobile_deepfake_detector/src/xai/`

### New File
`mobile_deepfake_detector/src/xai/explanation_generator.py`

### Implementation

```python
"""
XAI Explanation Generator for Deepfake Detection

Generates Korean-language explanations for detected deepfake segments
using attention scores and blendshape analysis.
"""

import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from pathlib import Path


class DeepfakeExplainer:
    """
    Generates explainable AI reports for deepfake detection
    """

    def __init__(
        self,
        model,
        blendshape_extractor=None,
        phoneme_aligner=None,
        fps: int = 30
    ):
        """
        Initialize explainer

        Args:
            model: MMMSBA model with attention extraction
            blendshape_extractor: Optional BlendshapeExtractor for detailed analysis
            phoneme_aligner: Optional phoneme aligner for audio-lip matching
            fps: Frames per second for timestamp conversion
        """
        self.model = model
        self.blendshape_extractor = blendshape_extractor
        self.phoneme_aligner = phoneme_aligner
        self.fps = fps

    def explain_video(
        self,
        audio: torch.Tensor,
        frames: torch.Tensor,
        lip: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        frames_mask: Optional[torch.Tensor] = None,
        video_path: Optional[str] = None
    ) -> Dict:
        """
        Generate explanation for entire video

        Args:
            audio: Audio features (B, T_audio, audio_dim)
            frames: Visual frames (B, T_frames, 3, H, W)
            lip: Lip frames (B, T_lip, 3, lip_H, lip_W)
            audio_mask: Optional audio mask
            frames_mask: Optional frames mask
            video_path: Optional path to original video for blendshape extraction

        Returns:
            explanation_dict: {
                'verdict': 'Real' or 'Fake',
                'confidence': float,
                'overall_attention_score': float,
                'suspicious_segments': List[Dict],
                'summary': str (Korean)
            }
        """
        # Run model inference with attention extraction
        with torch.no_grad():
            logits, attention_dict = self.model(
                audio, frames, lip,
                audio_mask, frames_mask,
                return_attention=True
            )

        # Get prediction
        probs = torch.softmax(logits, dim=-1)
        pred_class = torch.argmax(probs, dim=-1).item()
        confidence = probs[0, pred_class].item()

        verdict = "Real" if pred_class == 0 else "Fake"

        # Extract attention scores
        combined_scores = attention_dict['combined_scores'][0]  # (T,)
        la_scores = attention_dict['la_scores'][0]  # (T,)
        vl_scores = attention_dict['vl_scores'][0]  # (T,)
        av_scores = attention_dict['av_scores'][0]  # (T,)

        overall_attention_score = combined_scores.mean().item()

        # Identify suspicious segments
        fake_mask = attention_dict['fake_mask'][0]  # (T,)
        suspicious_segments = []

        if fake_mask.any():
            # Find contiguous segments
            segments = self._find_contiguous_segments(fake_mask)

            for start_idx, end_idx in segments:
                # Convert to timestamps
                start_time = start_idx / self.fps
                end_time = end_idx / self.fps

                # Get attention scores for this segment
                seg_la_score = la_scores[start_idx:end_idx].mean().item()
                seg_vl_score = vl_scores[start_idx:end_idx].mean().item()
                seg_av_score = av_scores[start_idx:end_idx].mean().item()
                seg_combined = combined_scores[start_idx:end_idx].mean().item()

                # Determine primary mismatch type
                mismatch_type = self._determine_mismatch_type(
                    seg_la_score, seg_vl_score, seg_av_score
                )

                # Generate explanation
                explanation = self._generate_segment_explanation(
                    start_time, end_time,
                    seg_la_score, seg_vl_score, seg_av_score,
                    mismatch_type
                )

                suspicious_segments.append({
                    'start_time': start_time,
                    'end_time': end_time,
                    'start_frame': start_idx,
                    'end_frame': end_idx,
                    'la_score': seg_la_score,
                    'vl_score': seg_vl_score,
                    'av_score': seg_av_score,
                    'combined_score': seg_combined,
                    'mismatch_type': mismatch_type,
                    'explanation': explanation
                })

        # Generate summary
        summary = self._generate_summary(
            verdict, confidence, overall_attention_score,
            len(suspicious_segments)
        )

        return {
            'verdict': verdict,
            'confidence': confidence,
            'overall_attention_score': overall_attention_score,
            'suspicious_segments': suspicious_segments,
            'summary': summary
        }

    def _find_contiguous_segments(
        self,
        mask: torch.Tensor
    ) -> List[Tuple[int, int]]:
        """
        Find contiguous True segments in boolean mask

        Returns:
            List of (start_idx, end_idx) tuples
        """
        mask_np = mask.cpu().numpy()
        segments = []

        in_segment = False
        start_idx = 0

        for i, val in enumerate(mask_np):
            if val and not in_segment:
                # Start new segment
                start_idx = i
                in_segment = True
            elif not val and in_segment:
                # End segment
                segments.append((start_idx, i))
                in_segment = False

        # Handle segment extending to end
        if in_segment:
            segments.append((start_idx, len(mask_np)))

        return segments

    def _determine_mismatch_type(
        self,
        la_score: float,
        vl_score: float,
        av_score: float
    ) -> str:
        """
        Determine which modality pair has the lowest attention

        Returns:
            'lip-audio', 'visual-lip', or 'audio-visual'
        """
        scores = {
            'lip-audio': la_score,
            'visual-lip': vl_score,
            'audio-visual': av_score
        }
        return min(scores, key=scores.get)

    def _generate_segment_explanation(
        self,
        start_time: float,
        end_time: float,
        la_score: float,
        vl_score: float,
        av_score: float,
        mismatch_type: str
    ) -> str:
        """
        Generate Korean explanation for a segment

        Example output:
        시간: 1.2초 - 1.5초
        불일치 유형: 음성-입모양 (L-A Attention: 0.32)
        → 음성이 재생되는데 입이 거의 움직이지 않습니다.
        """
        time_str = f"시간: {start_time:.1f}초 - {end_time:.1f}초"

        if mismatch_type == 'lip-audio':
            type_str = f"불일치 유형: 음성-입모양 (L-A Attention: {la_score:.2f})"
            detail = "→ 음성과 입모양이 일치하지 않습니다."
            if la_score < 0.3:
                detail = "→ 음성이 재생되는데 입이 거의 움직이지 않거나, 발음과 전혀 다른 입모양입니다."

        elif mismatch_type == 'visual-lip':
            type_str = f"불일치 유형: 영상-입모양 (V-L Attention: {vl_score:.2f})"
            detail = "→ 얼굴 전체와 입 주변의 움직임이 부자연스럽습니다."

        else:  # audio-visual
            type_str = f"불일치 유형: 음성-영상 (A-V Attention: {av_score:.2f})"
            detail = "→ 음성과 전체 영상의 움직임이 동기화되지 않습니다."

        return f"{time_str}\n{type_str}\n{detail}"

    def _generate_summary(
        self,
        verdict: str,
        confidence: float,
        overall_attention: float,
        num_segments: int
    ) -> str:
        """
        Generate Korean summary of detection result
        """
        if verdict == "Real":
            summary = f"✅ 실제 영상 (신뢰도: {confidence*100:.1f}%)\n"
            summary += f"평균 Attention Score: {overall_attention:.2f}\n"
            summary += "모든 모달리티(음성, 영상, 입모양)가 일치합니다."
        else:
            summary = f"⚠️ 딥페이크 영상 (신뢰도: {confidence*100:.1f}%)\n"
            summary += f"평균 Attention Score: {overall_attention:.2f} (임계값 0.5 미만)\n"
            summary += f"의심스러운 구간: {num_segments}개 발견\n"
            if num_segments > 0:
                summary += "→ 음성, 영상, 입모양 간 불일치가 감지되었습니다."

        return summary

    def save_report(
        self,
        explanation_dict: Dict,
        output_path: str
    ):
        """
        Save explanation report to file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("딥페이크 탐지 설명 보고서\n")
            f.write("=" * 60 + "\n\n")

            # Summary
            f.write(explanation_dict['summary'] + "\n\n")

            # Suspicious segments
            if explanation_dict['suspicious_segments']:
                f.write("-" * 60 + "\n")
                f.write("의심스러운 구간 상세 분석\n")
                f.write("-" * 60 + "\n\n")

                for i, seg in enumerate(explanation_dict['suspicious_segments'], 1):
                    f.write(f"[구간 {i}]\n")
                    f.write(seg['explanation'] + "\n\n")

        print(f"설명 보고서 저장됨: {output_path}")
```

### New File
`mobile_deepfake_detector/src/xai/__init__.py`

```python
from .explanation_generator import DeepfakeExplainer

__all__ = ['DeepfakeExplainer']
```

---

## Phase 4: Create Localization Test Script

### Goal
Test attention localization on real/fake videos and visualize results

### New File
`mobile_deepfake_detector/tests/test_attention_localization.py`

### Implementation

```python
"""
Test script for attention-based localization and XAI explanation
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import numpy as np
import matplotlib.pyplot as plt
from src.models.teacher import MMMSBA
from src.xai.explanation_generator import DeepfakeExplainer
from src.data.preprocessing import ShortsPreprocessor


def load_model(checkpoint_path: str, device: str = 'cuda'):
    """
    Load trained MMMSBA model
    """
    # Initialize model
    model = MMMSBA(
        audio_dim=40,
        visual_dim=2048,
        lip_dim=512,
        gru_hidden_dim=300,
        dense_hidden_dim=100,
        attention_type='bi_modal',
        num_classes=2
    ).to(device)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"✅ Model loaded from {checkpoint_path}")
    return model


def preprocess_video(video_path: str):
    """
    Preprocess video using ShortsPreprocessor
    """
    preprocessor = ShortsPreprocessor()
    result = preprocessor.preprocess_video(video_path)

    if result is None:
        raise ValueError(f"Failed to preprocess video: {video_path}")

    audio = torch.FloatTensor(result['audio']).unsqueeze(0)  # (1, T, 40)
    frames = torch.FloatTensor(result['frames']).unsqueeze(0)  # (1, T, 224, 224, 3)
    lip = torch.FloatTensor(result['lip']).unsqueeze(0)  # (1, T, 96, 96, 3)

    # Transpose for model input
    frames = frames.permute(0, 1, 4, 2, 3)  # (1, T, 3, 224, 224)
    lip = lip.permute(0, 1, 4, 2, 3)  # (1, T, 3, 96, 96)

    return audio, frames, lip


def visualize_attention_scores(
    attention_dict: dict,
    output_path: str,
    fps: int = 30
):
    """
    Visualize attention scores over time
    """
    combined_scores = attention_dict['combined_scores'][0].cpu().numpy()
    la_scores = attention_dict['la_scores'][0].cpu().numpy()
    vl_scores = attention_dict['vl_scores'][0].cpu().numpy()
    av_scores = attention_dict['av_scores'][0].cpu().numpy()

    threshold = attention_dict['threshold']
    T = len(combined_scores)
    time = np.arange(T) / fps

    fig, axes = plt.subplots(4, 1, figsize=(12, 10))

    # Combined scores
    axes[0].plot(time, combined_scores, label='Combined', linewidth=2)
    axes[0].axhline(y=threshold, color='r', linestyle='--', label=f'Threshold ({threshold})')
    axes[0].fill_between(time, 0, 1, where=combined_scores < threshold, alpha=0.3, color='red')
    axes[0].set_ylabel('Score')
    axes[0].set_title('Combined Attention Score')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1])

    # Lip-Audio scores
    axes[1].plot(time, la_scores, label='Lip-Audio', color='blue', linewidth=2)
    axes[1].axhline(y=threshold, color='r', linestyle='--', label=f'Threshold ({threshold})')
    axes[1].fill_between(time, 0, 1, where=la_scores < threshold, alpha=0.3, color='red')
    axes[1].set_ylabel('Score')
    axes[1].set_title('Lip-Audio Attention (PRIMARY for Korean)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1])

    # Visual-Lip scores
    axes[2].plot(time, vl_scores, label='Visual-Lip', color='green', linewidth=2)
    axes[2].axhline(y=threshold, color='r', linestyle='--', label=f'Threshold ({threshold})')
    axes[2].fill_between(time, 0, 1, where=vl_scores < threshold, alpha=0.3, color='red')
    axes[2].set_ylabel('Score')
    axes[2].set_title('Visual-Lip Attention')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    axes[2].set_ylim([0, 1])

    # Audio-Visual scores
    axes[3].plot(time, av_scores, label='Audio-Visual', color='orange', linewidth=2)
    axes[3].axhline(y=threshold, color='r', linestyle='--', label=f'Threshold ({threshold})')
    axes[3].fill_between(time, 0, 1, where=av_scores < threshold, alpha=0.3, color='red')
    axes[3].set_xlabel('Time (seconds)')
    axes[3].set_ylabel('Score')
    axes[3].set_title('Audio-Visual Attention')
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)
    axes[3].set_ylim([0, 1])

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"📊 Attention visualization saved: {output_path}")
    plt.close()


def main():
    """
    Main test function
    """
    print("=" * 60)
    print("Attention-Based Localization Test")
    print("=" * 60)

    # Configuration
    checkpoint_path = "models/checkpoints/best.pth"
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    output_dir = Path("outputs/localization_test")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get video path from user
    print("\n📹 비디오 경로를 입력하세요:")
    print("  예시 (Real): E:\\capstone\\test_videos\\test_real_video.mp4")
    print("  예시 (Fake): E:\\capstone\\real_deepfake_dataset\\...\\변조영상\\...")

    video_input = input("비디오 경로: ").strip()

    if not video_input or not Path(video_input).exists():
        print("❌ 비디오 파일을 찾을 수 없습니다.")
        return

    video_path = Path(video_input)

    # Determine label
    path_str = str(video_path).lower()
    if "변조" in path_str or "fake" in path_str:
        label = "fake"
    elif "원본" in path_str or "real" in path_str:
        label = "real"
    else:
        label = video_path.stem

    print(f"\n🎬 Processing video: {video_path.name}")
    print(f"   Label: {label}")

    # Load model
    print("\n📦 Loading model...")
    model = load_model(checkpoint_path, device)

    # Preprocess video
    print("\n🔧 Preprocessing video...")
    audio, frames, lip = preprocess_video(str(video_path))
    audio = audio.to(device)
    frames = frames.to(device)
    lip = lip.to(device)

    print(f"   Audio shape: {audio.shape}")
    print(f"   Frames shape: {frames.shape}")
    print(f"   Lip shape: {lip.shape}")

    # Run inference with attention extraction
    print("\n🔍 Running inference with attention extraction...")
    with torch.no_grad():
        logits, attention_dict = model(
            audio, frames, lip,
            return_attention=True
        )

    # Get prediction
    probs = torch.softmax(logits, dim=-1)
    pred_class = torch.argmax(probs, dim=-1).item()
    confidence = probs[0, pred_class].item()
    verdict = "Real" if pred_class == 0 else "Fake"

    print(f"\n📊 Prediction: {verdict} (confidence: {confidence*100:.1f}%)")

    # Analyze attention scores
    combined_scores = attention_dict['combined_scores'][0]
    overall_score = combined_scores.mean().item()

    print(f"   Overall Attention Score: {overall_score:.3f}")
    print(f"   Threshold: {attention_dict['threshold']}")

    num_fake_segments = attention_dict['fake_mask'][0].sum().item()
    print(f"   Suspicious frames: {num_fake_segments} / {len(combined_scores)}")

    # Visualize attention scores
    print("\n📈 Generating attention visualizations...")
    viz_path = output_dir / f"{label}_attention_scores.png"
    visualize_attention_scores(attention_dict, str(viz_path))

    # Generate XAI explanation
    print("\n💡 Generating XAI explanation...")
    explainer = DeepfakeExplainer(model, fps=30)
    explanation = explainer.explain_video(audio, frames, lip)

    # Print summary
    print("\n" + "=" * 60)
    print(explanation['summary'])
    print("=" * 60)

    # Print suspicious segments
    if explanation['suspicious_segments']:
        print("\n의심스러운 구간:")
        for i, seg in enumerate(explanation['suspicious_segments'], 1):
            print(f"\n[구간 {i}]")
            print(seg['explanation'])

    # Save report
    report_path = output_dir / f"{label}_explanation_report.txt"
    explainer.save_report(explanation, str(report_path))

    print(f"\n✅ Test completed!")
    print(f"   Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
```

---

## Expected Results

After completing this implementation:

### 1. Updated CLAUDE.md
- ✅ All MMMS-BA work now references official paper and code
- ✅ Clear implementation guidelines for tri-modal attention
- ✅ Localization strategy documented

### 2. Enhanced MMMSBA Model
- ✅ `model(audio, frames, lip, return_attention=True)` returns:
  - Logits for classification
  - Attention weights for all 3 pairs (V-L, L-A, A-V)
  - Per-sequence attention scores
  - Detected fake segments with timestamps

### 3. XAI Explanation Generator
- ✅ Korean-language explanations for detected segments
- ✅ Example output:
  ```
  ⚠️ 딥페이크 영상 (신뢰도: 87.3%)
  평균 Attention Score: 0.42 (임계값 0.5 미만)
  의심스러운 구간: 3개 발견

  [구간 1]
  시간: 1.2초 - 1.5초
  불일치 유형: 음성-입모양 (L-A Attention: 0.32)
  → 음성이 재생되는데 입이 거의 움직이지 않거나, 발음과 전혀 다른 입모양입니다.

  [구간 2]
  시간: 3.4초 - 3.7초
  불일치 유형: 음성-입모양 (L-A Attention: 0.41)
  → 음성과 입모양이 일치하지 않습니다.
  ```

### 4. Visualization
- ✅ Attention score plots over time
- ✅ Threshold visualization
- ✅ Highlighted suspicious segments

---

## Performance Expectations

Based on the paper's ablation study (Table 7):

| Attention Configuration | AUC Score |
|-------------------------|-----------|
| L-A only | 92.4% |
| V-L only | 89.7% |
| A-V only | 88.3% |
| **All three (V-L + L-A + A-V)** | **98.9%** |

**Key Insight**: Lip-Audio (L-A) attention alone achieves 92.4% AUC, validating its priority for Korean phoneme-based detection.

---

## Implementation Checklist

- [ ] Phase 1: Update CLAUDE.md with MMMS-BA references
- [ ] Phase 2: Modify `teacher.py` to extract attention weights
  - [ ] Add `return_attention` parameter to `forward()`
  - [ ] Extract attention from all 3 bi-modal attention layers
  - [ ] Compute per-sequence attention scores
  - [ ] Identify suspicious segments (threshold τ=0.5)
  - [ ] Return attention dictionary
- [ ] Phase 3: Create `DeepfakeExplainer` class
  - [ ] Implement `explain_video()` method
  - [ ] Implement Korean explanation generation
  - [ ] Implement report saving
- [ ] Phase 4: Create test script `test_attention_localization.py`
  - [ ] Model loading
  - [ ] Video preprocessing
  - [ ] Attention visualization
  - [ ] XAI report generation

---

## References

1. **Paper**: Kim et al., "Contextual Cross-Modal Attention for Audio-Visual Deepfake Detection and Localization"
   - File: `E:\capstone\Contextual Cross-Modal Attention for Audio-Visual Deepfake Detection and Localization.pdf`
   - Key sections: 3.2 (Attention), 3.3 (Localization), Table 7 (Ablation)

2. **Official Code**: `E:\capstone\audio-visual-deepfake-main\contextual-cross-modal-attention\`
   - `trimodal_attention_models.py` - Keras/TensorFlow implementation
   - `bi_modal_attention()` function (lines 112-138)

3. **Our Implementation**: `mobile_deepfake_detector/src/models/`
   - `attention.py` - PyTorch BiModalAttention (with `return_attention` parameter)
   - `teacher.py` - MMMSBA model

---

**Next Steps**: Follow the implementation checklist above, starting with Phase 1 (CLAUDE.md update), then Phase 2 (teacher.py modification).
