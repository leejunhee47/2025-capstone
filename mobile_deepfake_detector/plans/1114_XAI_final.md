# PIA 모델 XAI (Explainable AI) 구현 계획 - 3가지 Extractor 기반

**작성일**: 2025-11-14
**목표**: PIA 모델의 3가지 브랜치(Visual, Geometry, Identity)를 기반으로 `DeepfakeXAIResult` 인터페이스 구현
**핵심 전략**: 모델 수정 없이 Forward Hook으로 각 브랜치의 특징과 어텐션 가중치 추출

---

## 📌 요구사항 인터페이스

```typescript
interface DeepfakeXAIResult {
  // 1. 기본 정보
  metadata: {
    video_id: string;
    request_id: string;
    processed_at: string;
    processing_time_ms: number;
  };

  // 2. 비디오 정보
  video_info: {
    duration_sec: number;
    total_frames: number;
    fps: number;
    resolution: string;
  };

  // 3. 탐지 결과 ⭐
  detection: {
    verdict: "real" | "fake";
    confidence: number;
    probabilities: {
      real: number;
      fake: number;
    };
  };

  // 4. 한국어 설명 요약 ⭐
  summary: {
    title: string;
    primary_reason: string;
    risk_level: "low" | "medium" | "high" | "critical";
    top_suspicious_phonemes: string[];
    detailed_explanation: string;
  };

  // 5. 음소별 분석 (Phoneme Attention) ⭐⭐⭐
  phoneme_analysis: {
    phoneme_scores: Array<{
      phoneme: string;             // "M" (MFA)
      phoneme_korean: string;      // "ㅁ" (한글)
      attention_weight: number;    // 0.145 (0~1, 높을수록 의심)
      rank: number;                // 1 (1위=가장 의심)
      frame_count: number;         // 8 (이 음소가 나타난 프레임 수)
      avg_mar: number;             // 0.245 (평균 입 벌림 정도)
      is_suspicious: boolean;      // true
      explanation: string;         // "'ㅁ' 발음 시 입이 과도하게 벌어짐"
    }>;

    phoneme_distribution: Record<string, number>;
    total_phonemes_detected: number;
  };

  // 6. 시간별 분석 (Temporal Heatmap) ⭐⭐⭐
  temporal_analysis: {
    frame_scores: Array<{
      frame_index: number;
      timestamp_sec: number;
      suspicion_score: number;
      phoneme: string;
      mar_value: number;
    }>;

    suspicious_intervals: Array<{
      start_sec: number;
      end_sec: number;
      start_frame: number;
      end_frame: number;
      avg_suspicion_score: number;
      dominant_phoneme: string;
      reason: string;
      severity: "low" | "medium" | "high" | "critical";
    }>;

    heatmap_image_url?: string;
  };

  // 7. 기하학적 특징 분석 (MAR Analysis) ⭐⭐
  geometry_analysis: {
    overall_statistics: {
      mean: number;
      std: number;
      min: number;
      max: number;
      expected_range: [number, number];
      anomaly_count: number;
    };

    phoneme_mar: Array<{
      phoneme: string;
      phoneme_korean: string;
      avg_mar: number;
      expected_mar: number;
      deviation_percent: number;
      is_anomalous: boolean;
      explanation: string;
    }>;

    anomalous_frames: Array<{
      frame_index: number;
      timestamp_sec: number;
      phoneme: string;
      mar_value: number;
      expected_range: [number, number];
      deviation_percent: number;
      severity: "low" | "medium" | "high" | "critical";
      description: string;
    }>;
  };

  // 8. 모델 정보
  model_info: {
    model_name: string;
    model_type: string;
    checkpoint: string;
    training_accuracy: number;
    supported_phonemes: number;
    xai_methods: string[];
  };
}
```

---

## 🎯 PIA 모델 아키텍처 분석

### PIA 모델 구조 (`pia_model.py`)

```python
PIAModel(
    # 입력
    geoms: (B, P, F, 4),          # Geometry features
    imgs: (B, P, F, 3, H, W),     # Lip crop images
    arcs: (B, P, F, 512),         # ArcFace embeddings
    mask: (B, P, F)               # Valid data mask
)
    ↓
┌─────────────────────────────────────────────────────────┐
│ Branch 1: Visual (Lip Movements)                       │
│ - 3D CNN (temporal modeling)    : (B*P, 3, F, H, W)   │
│ - EfficientNet-B0 backbone       : (B*P, 1280, h, w)  │
│ - Projector (AdaptiveAvgPool+Linear): (B*P, E)        │
│ → Output: v = (B, P, E)                                │
└─────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────┐
│ Branch 2: Geometry (Lip Shape)                         │
│ - MLP Encoder (geo_dim → E)     : (B, P, 4) → (B, P, E)│
│ → Output: g = (B, P, E)                                │
└─────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────┐
│ Branch 3: Identity (Face Consistency)                  │
│ - ArcFace MLP Encoder (512 → E) : (B*P, F, 512) → (B*P, F, E)│
│ - Temporal Average              : (B*P, E)             │
│ → Output: a = (B, P, E)                                │
└─────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────┐
│ Fusion: Multi-head Attention Pooling                   │
│ - Concatenate [v, g, a]         : (B, P, 3*E)         │
│ - Multi-head Attention (Q@K^T)  : attention_weights (B, H, 1, P)│
│ - Weighted pooling              : (B, 3*E)             │
│ → Output: pooled = (B, 3*E)                            │
└─────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────┐
│ Classifier                                              │
│ - MLP (3*E → 128 → num_classes) : (B, 2)              │
│ → Output: logits                                       │
└─────────────────────────────────────────────────────────┘
```

### XAI를 위한 핵심 Hook 포인트

1. **Visual Branch 출력** (`v`): 시각적 입 움직임 특징
2. **Geometry Branch 출력** (`g`): 기하학적 입 모양 특징
3. **Identity Branch 출력** (`a`): 얼굴 일관성 특징
4. **Fused Features** (`fused`): 3개 브랜치 결합 특징 `(B, P, 3*E)`
5. **Attention Weights** (`w`): 음소별 어텐션 가중치 `(B, H, 1, P)` ⭐⭐⭐

---

## 📋 구현 작업 목록 (8개 Task)

### **Task 1: XAI 모듈 아키텍처 생성 - Hook 기반** ⭐⭐

**파일**: `mobile_deepfake_detector/src/xai/pia_explainer.py`

**목표**: PIA 모델의 3개 브랜치와 어텐션 가중치를 추출하는 Explainer 구현

**구현 전략**:

```python
import torch
import torch.nn as nn
from typing import Dict, List, Tuple
import time

class PIAExplainer:
    """
    PIA 모델을 위한 XAI Explainer

    3개 브랜치 (Visual, Geometry, Identity)의 특징과
    Multi-head Attention의 가중치를 Hook으로 추출
    """

    def __init__(self, model: nn.Module, device: str = 'cuda'):
        """
        Args:
            model: PIAModel 인스턴스
            device: 'cuda' 또는 'cpu'
        """
        self.model = model
        self.device = device
        self.hooks = []
        self.activations = {}

    def register_hooks(self):
        """
        Forward Hook 등록

        Hook 포인트:
        1. Visual features (v) - after projector
        2. Geometry features (g) - after geo_enc
        3. Identity features (a) - after arc_enc
        4. Fused features - before attention pooling
        5. Attention weights - inside MultiHeadAttentionPooling
        """

        # Visual Branch Hook
        def visual_hook(module, input, output):
            # output: (B*P, E) → reshape to (B, P, E)
            self.activations['visual'] = output

        # Geometry Branch Hook
        def geometry_hook(module, input, output):
            # output: (B, P, E)
            self.activations['geometry'] = output

        # Identity Branch Hook
        def identity_hook(module, input, output):
            # output: (B*P, E) → reshape to (B, P, E)
            self.activations['identity'] = output

        # Attention Pooling Hook (가장 중요!)
        def attention_hook(module, input, output):
            """
            MultiHeadAttentionPooling 내부의 어텐션 가중치 캡처

            문제: forward() 내부에서 계산된 w를 직접 접근할 수 없음
            해결: MultiHeadAttentionPooling 클래스 수정 필요 (w를 저장하도록)
            """
            # input[0]: (B, P, 3*E) - fused features
            self.activations['fused_features'] = input[0].detach()

            # output: (B, 3*E) - pooled features
            # 어텐션 가중치는 module 내부에 저장되어야 함

        # Hook 등록
        # Note: 실제 구현 시 모듈 경로 확인 필요
        # self.model.projector → Visual
        # self.model.geo_enc → Geometry
        # self.model.arc_enc → Identity
        # self.model.attn_pool → Attention

        # 예시 (실제 경로는 PIAModel 구조에 따라 조정)
        if hasattr(self.model, 'model'):  # PIAModelWithTemporalLoss의 경우
            base_model = self.model.model
        else:
            base_model = self.model

        # Visual
        handle = base_model.projector.register_forward_hook(visual_hook)
        self.hooks.append(handle)

        # Geometry
        handle = base_model.geo_enc.register_forward_hook(geometry_hook)
        self.hooks.append(handle)

        # Identity
        handle = base_model.arc_enc.register_forward_hook(identity_hook)
        self.hooks.append(handle)

        # Attention
        handle = base_model.attn_pool.register_forward_hook(attention_hook)
        self.hooks.append(handle)

    def remove_hooks(self):
        """등록된 Hook 제거"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        self.activations = {}

    def explain(
        self,
        geoms: torch.Tensor,      # (1, P, F, 4)
        imgs: torch.Tensor,       # (1, P, F, 3, H, W)
        arcs: torch.Tensor,       # (1, P, F, 512)
        mask: torch.Tensor,       # (1, P, F)
        video_id: str,
        phoneme_labels: List[str],  # 14개 음소 라벨 (MFA 포맷: "M", "A", ...)
        video_info: dict,
        fps: float = 30.0
    ) -> dict:
        """
        완전한 XAI 설명 생성

        Returns:
            DeepfakeXAIResult 형식의 딕셔너리
        """
        start_time = time.time()

        # 1. Hook 등록
        self.register_hooks()

        try:
            # 2. Forward pass 실행
            with torch.no_grad():
                logits, _ = self.model(geoms, imgs, arcs, mask)
                probs = torch.softmax(logits, dim=1)

            # 3. 예측 결과
            detection_result = {
                'verdict': 'fake' if probs[0, 1] > 0.5 else 'real',
                'confidence': float(probs[0, 1] if probs[0, 1] > 0.5 else probs[0, 0]),
                'probabilities': {
                    'real': float(probs[0, 0]),
                    'fake': float(probs[0, 1])
                }
            }

            # 4. 브랜치별 특징 추출
            visual_features = self.activations.get('visual', None)     # (B*P, E) or None
            geometry_features = self.activations.get('geometry', None)  # (B, P, E)
            identity_features = self.activations.get('identity', None)  # (B*P, E)
            fused_features = self.activations.get('fused_features', None)  # (B, P, 3*E)

            # 5. 어텐션 가중치 추출
            # TODO: MultiHeadAttentionPooling에서 w를 저장하도록 수정 필요
            # 임시 방안: fused_features로부터 계산
            attention_weights = self._extract_attention_weights(fused_features)

            # 6. 각 분석기 실행
            from .phoneme_attention import PhonemeAttentionAnalyzer
            from .branch_contribution import BranchContributionAnalyzer
            from .temporal_analyzer import TemporalAnalyzer
            from .geometry_analyzer import GeometryAnalyzer
            from .korean_explainer import KoreanExplainer
            from .result_builder import XAIResultBuilder

            # 브랜치 기여도 분석 (새로운 기능!)
            branch_analyzer = BranchContributionAnalyzer()
            branch_contributions = branch_analyzer.analyze(
                visual_features, geometry_features, identity_features,
                fused_features, detection_result['verdict']
            )

            # 음소별 어텐션 분석
            phoneme_analyzer = PhonemeAttentionAnalyzer()
            phoneme_analysis = phoneme_analyzer.extract_attention_scores(
                attention_weights, phoneme_labels, geoms, mask
            )

            # 시간대별 분석
            temporal_analyzer = TemporalAnalyzer()
            temporal_analysis = temporal_analyzer.analyze(
                geoms, attention_weights, phoneme_labels, mask, fps
            )

            # 기하학적 분석
            geometry_analyzer = GeometryAnalyzer()
            geometry_analysis = geometry_analyzer.analyze(
                geoms, phoneme_labels, mask, fps
            )

            # 한국어 설명 생성
            korean_explainer = KoreanExplainer()
            korean_summary = korean_explainer.generate_summary(
                detection_result['verdict'],
                detection_result['confidence'],
                phoneme_analysis,
                temporal_analysis,
                geometry_analysis,
                branch_contributions  # 브랜치 정보 추가
            )

            # 모델 정보
            model_info = {
                'model_name': 'PIA v1.0',
                'model_type': 'Phoneme-Temporal Identity-Dynamic Analysis',
                'checkpoint': 'outputs/pia_aug50/best.pth',
                'training_accuracy': 0.9771,
                'supported_phonemes': 14,
                'xai_methods': [
                    'phoneme_attention',
                    'branch_contribution',
                    'temporal_heatmap',
                    'mar_analysis'
                ]
            }

            # 최종 결과 조립
            result_builder = XAIResultBuilder()
            processing_time = (time.time() - start_time) * 1000  # ms

            result = result_builder.build_complete_result(
                video_id=video_id,
                video_info=video_info,
                detection_result=detection_result,
                phoneme_analysis=phoneme_analysis,
                temporal_analysis=temporal_analysis,
                geometry_analysis=geometry_analysis,
                korean_summary=korean_summary,
                model_info=model_info,
                branch_contributions=branch_contributions,
                processing_time_ms=processing_time
            )

            return result

        finally:
            # Hook 제거
            self.remove_hooks()

    def _extract_attention_weights(self, fused_features: torch.Tensor) -> torch.Tensor:
        """
        Fused features로부터 어텐션 가중치 재계산

        주의: 이상적으로는 MultiHeadAttentionPooling 내부의 w를 직접 캡처해야 함

        Args:
            fused_features: (B, P, 3*E)

        Returns:
            attention_weights: (B, H, 1, P) or (B, 1, P)
        """
        if fused_features is None:
            return None

        # MultiHeadAttentionPooling의 로직 재현
        # q = self.model.attn_pool.q  # (H, 1, 3*E)
        # attn = (q @ fused_features.transpose(1, 2)) / sqrt(3*E)
        # w = softmax(attn, dim=-1)

        # 간소화 버전: 각 음소의 feature norm으로 근사
        B, P, D = fused_features.shape
        feature_norms = torch.norm(fused_features, dim=-1, keepdim=True)  # (B, P, 1)
        attention_approx = torch.softmax(feature_norms.squeeze(-1), dim=-1)  # (B, P)

        # (B, 1, 1, P) 형태로 변환
        return attention_approx.unsqueeze(1).unsqueeze(1)
```

**중요**: `MultiHeadAttentionPooling` 클래스를 수정하여 어텐션 가중치 `w`를 저장하도록 해야 합니다:

```python
# pia_model.py의 MultiHeadAttentionPooling 수정 제안
class MultiHeadAttentionPooling(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Parameter(torch.randn(num_heads, 1, dim))
        self.dropout = nn.Dropout(0.1)
        self.attention_weights = None  # XAI를 위해 추가!

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, P, D = x.size()
        x = x.unsqueeze(1).repeat(1, self.num_heads, 1, 1)
        q = self.q.unsqueeze(0).repeat(B, 1, 1, 1)

        attn = (q @ x.transpose(2, 3)) / (D ** 0.5)
        w = attn.softmax(dim=-1)

        # XAI를 위해 어텐션 가중치 저장!
        self.attention_weights = w.detach()

        w = self.dropout(w)
        out = w @ x
        return out.mean(1).squeeze(1)
```

---

### **Task 2: 브랜치 기여도 분석** ⭐⭐ (NEW!)

**파일**: `mobile_deepfake_detector/src/xai/branch_contribution.py`

**목표**: Visual, Geometry, Identity 브랜치가 예측에 각각 얼마나 기여했는지 분석

**구현 전략**:

```python
import torch
import numpy as np
from typing import Dict, Optional

class BranchContributionAnalyzer:
    """
    PIA의 3개 브랜치 기여도 분석기

    각 브랜치가 최종 예측에 얼마나 기여했는지 계산
    """

    def analyze(
        self,
        visual_features: Optional[torch.Tensor],    # (B*P, E)
        geometry_features: Optional[torch.Tensor],  # (B, P, E)
        identity_features: Optional[torch.Tensor],  # (B*P, E)
        fused_features: Optional[torch.Tensor],     # (B, P, 3*E)
        verdict: str
    ) -> dict:
        """
        브랜치별 기여도 분석

        전략:
        1. Feature magnitude 비교 - 각 브랜치의 활성화 크기
        2. Feature variance - 음소 간 변동성 (높을수록 의심스러운 음소가 명확)
        3. Contribution score - 정규화된 기여도

        Returns:
            {
                'visual': {
                    'contribution_score': 0.45,
                    'avg_activation': 0.234,
                    'variance': 0.056,
                    'is_dominant': True,
                    'explanation': "시각적 입 움직임 분석이 주요 판단 근거"
                },
                'geometry': {...},
                'identity': {...},
                'summary': "Visual 브랜치가 가장 높은 기여도(45%)를 보임"
            }
        """
        if fused_features is None:
            return self._default_contribution()

        B, P, D = fused_features.shape
        E = D // 3  # 각 브랜치의 차원

        # Fused features를 3개 브랜치로 분리
        visual_part = fused_features[:, :, :E]       # (B, P, E)
        geometry_part = fused_features[:, :, E:2*E]  # (B, P, E)
        identity_part = fused_features[:, :, 2*E:]   # (B, P, E)

        # 각 브랜치의 통계 계산
        visual_stats = self._compute_branch_stats(visual_part, 'visual')
        geometry_stats = self._compute_branch_stats(geometry_part, 'geometry')
        identity_stats = self._compute_branch_stats(identity_part, 'identity')

        # 기여도 점수 계산 (magnitude + variance)
        visual_score = visual_stats['avg_activation'] + 0.5 * visual_stats['variance']
        geometry_score = geometry_stats['avg_activation'] + 0.5 * geometry_stats['variance']
        identity_score = identity_stats['avg_activation'] + 0.5 * identity_stats['variance']

        total_score = visual_score + geometry_score + identity_score

        # 정규화
        visual_contribution = float(visual_score / total_score)
        geometry_contribution = float(geometry_score / total_score)
        identity_contribution = float(identity_score / total_score)

        # 지배적 브랜치 판단
        max_contribution = max(visual_contribution, geometry_contribution, identity_contribution)
        visual_stats['is_dominant'] = (visual_contribution == max_contribution)
        geometry_stats['is_dominant'] = (geometry_contribution == max_contribution)
        identity_stats['is_dominant'] = (identity_contribution == max_contribution)

        # 기여도 추가
        visual_stats['contribution_score'] = round(visual_contribution, 4)
        geometry_stats['contribution_score'] = round(geometry_contribution, 4)
        identity_stats['contribution_score'] = round(identity_contribution, 4)

        # 설명 생성
        visual_stats['explanation'] = self._generate_explanation(
            'visual', visual_contribution, verdict
        )
        geometry_stats['explanation'] = self._generate_explanation(
            'geometry', geometry_contribution, verdict
        )
        identity_stats['explanation'] = self._generate_explanation(
            'identity', identity_contribution, verdict
        )

        # 요약
        if visual_stats['is_dominant']:
            summary = f"Visual 브랜치가 가장 높은 기여도({visual_contribution*100:.1f}%)를 보임"
        elif geometry_stats['is_dominant']:
            summary = f"Geometry 브랜치가 가장 높은 기여도({geometry_contribution*100:.1f}%)를 보임"
        else:
            summary = f"Identity 브랜치가 가장 높은 기여도({identity_contribution*100:.1f}%)를 보임"

        return {
            'visual': visual_stats,
            'geometry': geometry_stats,
            'identity': identity_stats,
            'summary': summary
        }

    def _compute_branch_stats(self, features: torch.Tensor, branch_name: str) -> dict:
        """
        브랜치 특징 통계 계산

        Args:
            features: (B, P, E)
        """
        # 평균 활성화 크기
        avg_activation = float(torch.mean(torch.abs(features)).item())

        # 음소 간 변동성
        phoneme_means = torch.mean(features, dim=(0, 2))  # (P,)
        variance = float(torch.var(phoneme_means).item())

        return {
            'avg_activation': round(avg_activation, 4),
            'variance': round(variance, 4)
        }

    def _generate_explanation(self, branch_name: str, contribution: float, verdict: str) -> str:
        """브랜치별 설명 생성"""
        explanations = {
            'visual': {
                'high': "시각적 입 움직임 분석이 주요 판단 근거입니다",
                'medium': "입 움직임 패턴이 판단에 부분적으로 기여했습니다",
                'low': "시각적 입 움직임은 판단에 미미한 영향을 미쳤습니다"
            },
            'geometry': {
                'high': "입 모양의 기하학적 특징이 주요 판단 근거입니다",
                'medium': "입 벌림 정도 등 기하학적 특징이 부분적으로 기여했습니다",
                'low': "기하학적 특징은 판단에 미미한 영향을 미쳤습니다"
            },
            'identity': {
                'high': "얼굴 일관성 분석이 주요 판단 근거입니다",
                'medium': "얼굴 특징의 시간적 일관성이 부분적으로 기여했습니다",
                'low': "얼굴 일관성은 판단에 미미한 영향을 미쳤습니다"
            }
        }

        if contribution > 0.4:
            level = 'high'
        elif contribution > 0.25:
            level = 'medium'
        else:
            level = 'low'

        return explanations[branch_name][level]

    def _default_contribution(self) -> dict:
        """기본 기여도 (특징 추출 실패 시)"""
        return {
            'visual': {
                'contribution_score': 0.33,
                'avg_activation': 0.0,
                'variance': 0.0,
                'is_dominant': False,
                'explanation': "특징 추출 실패"
            },
            'geometry': {
                'contribution_score': 0.33,
                'avg_activation': 0.0,
                'variance': 0.0,
                'is_dominant': False,
                'explanation': "특징 추출 실패"
            },
            'identity': {
                'contribution_score': 0.34,
                'avg_activation': 0.0,
                'variance': 0.0,
                'is_dominant': False,
                'explanation': "특징 추출 실패"
            },
            'summary': "브랜치 기여도 분석 불가"
        }
```

---

### **Task 3: 음소별 어텐션 점수 추출** ⭐⭐⭐

**파일**: `mobile_deepfake_detector/src/xai/phoneme_attention.py`

**목표**: MultiHeadAttentionPooling의 어텐션 가중치로 음소별 의심도 계산

**구현 전략**:

```python
import torch
import numpy as np
from typing import List, Dict

class PhonemeAttentionAnalyzer:
    """음소별 어텐션 가중치 분석기"""

    def __init__(self):
        # MFA 포맷 → 한글 매핑 (korean_phoneme_config.py 기반)
        self.mfa_to_korean = {
            # Bilabial
            'M': 'ㅁ', 'B': 'ㅂ', 'BB': 'ㅃ', 'Ph': 'ㅍ',
            # Open Vowels
            'A': 'ㅏ', 'E': 'ㅔ', 'iA': 'ㅑ',
            # Rounded Vowels
            'O': 'ㅗ', 'U': 'ㅜ', 'iO': 'ㅛ', 'iU': 'ㅠ',
            # Close Vowels
            'I': 'ㅣ', 'EU': 'ㅡ',
            # Palatal
            'CHh': 'ㅊ'
        }

    def extract_attention_scores(
        self,
        attention_weights: torch.Tensor,  # (B, H, 1, P) or (B, 1, P)
        phoneme_labels: List[str],        # 14개 MFA 음소 라벨
        geoms: torch.Tensor,              # (B, P, F, 4)
        mask: torch.Tensor                # (B, P, F)
    ) -> dict:
        """
        음소별 어텐션 점수 추출 및 분석

        Returns:
            {
                'phoneme_scores': [...],
                'phoneme_distribution': {...},
                'total_phonemes_detected': int
            }
        """
        P = len(phoneme_labels)

        if attention_weights is None:
            # 어텐션을 캡처하지 못한 경우 균등 분포
            attention_weights = torch.ones(1, 1, P) / P
        else:
            # 헤드별 평균 계산
            if attention_weights.dim() == 4:  # (B, H, 1, P)
                attention_weights = attention_weights.mean(dim=1)  # (B, 1, P)

        # (B, P) 형태로 변환
        avg_attention = attention_weights.squeeze()  # (P,)

        # 정규화
        avg_attention = avg_attention / avg_attention.sum()

        # 음소별 분석
        phoneme_scores = []
        phoneme_distribution = {}

        for p, phoneme_label in enumerate(phoneme_labels):
            # 프레임 개수
            frame_count = int(mask[0, p, :].sum().item())

            # 평균 MAR
            if frame_count > 0:
                valid_mars = geoms[0, p, :frame_count, 0]
                avg_mar = float(valid_mars.mean().item())
            else:
                avg_mar = 0.0

            # 어텐션 가중치
            attention_weight = float(avg_attention[p].item())

            # 한글 변환
            phoneme_korean = self.mfa_to_korean.get(phoneme_label, phoneme_label)

            phoneme_scores.append({
                'phoneme': phoneme_label,
                'phoneme_korean': phoneme_korean,
                'attention_weight': attention_weight,
                'frame_count': frame_count,
                'avg_mar': avg_mar
            })

            phoneme_distribution[phoneme_korean] = frame_count

        # 어텐션 순으로 정렬
        phoneme_scores.sort(key=lambda x: x['attention_weight'], reverse=True)

        # 의심 판정 및 설명 추가
        attention_values = [s['attention_weight'] for s in phoneme_scores]
        mean_attn = np.mean(attention_values)
        std_attn = np.std(attention_values)
        threshold = mean_attn + 0.5 * std_attn

        for rank, score in enumerate(phoneme_scores, 1):
            score['rank'] = rank

            # 의심 판정
            is_suspicious = (
                score['attention_weight'] > threshold or
                rank <= 3
            )
            score['is_suspicious'] = is_suspicious

            # 한국어 설명
            if is_suspicious:
                explanation = self._generate_explanation(score)
            else:
                explanation = f"'{score['phoneme_korean']}' 발음은 정상 범위입니다"

            score['explanation'] = explanation

        return {
            'phoneme_scores': phoneme_scores,
            'phoneme_distribution': phoneme_distribution,
            'total_phonemes_detected': P
        }

    def _generate_explanation(self, score: dict) -> str:
        """음소별 이상 설명 생성"""
        phoneme = score['phoneme_korean']
        phoneme_mfa = score['phoneme']
        mar = score['avg_mar']

        # 음소 카테고리별 기대 MAR
        # korean_phoneme_config.py의 주석 참고
        bilabial = ['M', 'B', 'BB', 'Ph']  # MAR: 0.10-0.30 (낮음 - 입 다물음)
        open_vowels = ['A', 'E', 'iA']     # MAR: 0.60-0.90 (높음 - 입 벌림)
        rounded_vowels = ['O', 'U', 'iO', 'iU']  # MAR: 0.20-0.50 (중간)
        close_vowels = ['I', 'EU']         # MAR: 0.30-0.60 (중간)

        if phoneme_mfa in bilabial:
            expected_mar = 0.20
            if mar > 0.30:
                return f"'{phoneme}' 발음 시 입이 과도하게 벌어짐 (입을 다물어야 함)"
            else:
                return f"'{phoneme}' 발음의 타이밍이 부자연스러움"

        elif phoneme_mfa in open_vowels:
            expected_mar = 0.75
            if mar < 0.60:
                return f"'{phoneme}' 발음 시 입 벌림이 부족함"
            elif mar > 0.90:
                return f"'{phoneme}' 발음 시 입이 과도하게 벌어짐"
            else:
                return f"'{phoneme}' 발음의 타이밍이 부자연스러움"

        elif phoneme_mfa in rounded_vowels:
            expected_mar = 0.35
            if mar < 0.20:
                return f"'{phoneme}' 발음 시 입 벌림이 부족함"
            elif mar > 0.50:
                return f"'{phoneme}' 발음 시 입이 과도하게 벌어짐"
            else:
                return f"'{phoneme}' 발음 시 입 모양이 부자연스러움"

        else:  # close_vowels
            expected_mar = 0.45
            if mar < 0.30:
                return f"'{phoneme}' 발음 시 입 벌림이 부족함"
            elif mar > 0.60:
                return f"'{phoneme}' 발음 시 입이 과도하게 벌어짐"
            else:
                return f"'{phoneme}' 발음 시 입 움직임이 부자연스러움"
```

**핵심**: `korean_phoneme_config.py`의 음소 카테고리를 활용하여 카테고리별 기대 MAR 범위를 설정!

---

### **Task 4: 시간대별 히트맵 분석** ⭐⭐⭐

**파일**: `mobile_deepfake_detector/src/xai/temporal_analyzer.py`

**이전 계획과 동일하지만 MFA 음소 포맷 사용**

```python
import torch
import numpy as np
from typing import List, Dict

class TemporalAnalyzer:
    """시간대별 의심도 분석기"""

    def __init__(self):
        # MFA → 한글 매핑
        self.mfa_to_korean = {
            'M': 'ㅁ', 'B': 'ㅂ', 'BB': 'ㅃ', 'Ph': 'ㅍ',
            'A': 'ㅏ', 'E': 'ㅔ', 'iA': 'ㅑ',
            'O': 'ㅗ', 'U': 'ㅜ', 'iO': 'ㅛ', 'iU': 'ㅠ',
            'I': 'ㅣ', 'EU': 'ㅡ', 'CHh': 'ㅊ'
        }

    def analyze(
        self,
        geoms: torch.Tensor,
        attention_weights: torch.Tensor,
        phoneme_labels: List[str],
        mask: torch.Tensor,
        fps: float = 30.0
    ) -> dict:
        """시간대별 분석 수행"""
        frame_scores = self.compute_frame_scores(
            geoms, attention_weights, phoneme_labels, mask, fps
        )

        suspicious_intervals = self.detect_suspicious_intervals(
            frame_scores, threshold=0.7, min_duration=0.3, fps=fps
        )

        return {
            'frame_scores': frame_scores,
            'suspicious_intervals': suspicious_intervals
        }

    def compute_frame_scores(
        self,
        geoms: torch.Tensor,
        attention_weights: torch.Tensor,
        phoneme_labels: List[str],
        mask: torch.Tensor,
        fps: float
    ) -> List[dict]:
        """프레임별 의심도 점수 계산"""
        B, P, F, _ = geoms.shape

        if attention_weights is None:
            avg_attention = torch.ones(P) / P
        else:
            if attention_weights.dim() == 4:
                avg_attention = attention_weights.mean(dim=1).squeeze()
            else:
                avg_attention = attention_weights.squeeze()
            avg_attention = avg_attention / avg_attention.sum()

        frame_scores = []
        frame_index = 0

        for p in range(P):
            phoneme_label = phoneme_labels[p]
            phoneme_korean = self.mfa_to_korean.get(phoneme_label, phoneme_label)
            attention_score = float(avg_attention[p].item())

            for f in range(F):
                if mask[0, p, f] == 0:
                    continue

                mar_value = float(geoms[0, p, f, 0].item())

                # MAR 이상도 계산 (카테고리별 기대값 사용)
                expected_mar = self._get_expected_mar(phoneme_label)
                mar_anomaly = abs(mar_value - expected_mar) / expected_mar
                mar_anomaly = min(mar_anomaly, 1.0)

                # 의심도 = 60% 어텐션 + 40% MAR 이상도
                suspicion_score = 0.6 * attention_score + 0.4 * mar_anomaly

                timestamp_sec = frame_index / fps

                frame_scores.append({
                    'frame_index': frame_index,
                    'timestamp_sec': round(timestamp_sec, 2),
                    'suspicion_score': round(suspicion_score, 4),
                    'phoneme': phoneme_korean,
                    'mar_value': round(mar_value, 4)
                })

                frame_index += 1

        return frame_scores

    def _get_expected_mar(self, phoneme_mfa: str) -> float:
        """음소 카테고리별 기대 MAR 값"""
        bilabial = ['M', 'B', 'BB', 'Ph']
        open_vowels = ['A', 'E', 'iA']
        rounded_vowels = ['O', 'U', 'iO', 'iU']
        close_vowels = ['I', 'EU']

        if phoneme_mfa in bilabial:
            return 0.20
        elif phoneme_mfa in open_vowels:
            return 0.75
        elif phoneme_mfa in rounded_vowels:
            return 0.35
        else:
            return 0.45

    def detect_suspicious_intervals(
        self,
        frame_scores: List[dict],
        threshold: float,
        min_duration: float,
        fps: float
    ) -> List[dict]:
        """연속 의심 프레임을 구간으로 그룹화"""
        # 이전 계획과 동일
        # ... (생략)
```

---

### **Task 5: 기하학적(MAR) 분석** ⭐⭐

**파일**: `mobile_deepfake_detector/src/xai/geometry_analyzer.py`

**이전 계획과 유사하지만 음소 카테고리별 기준값 사용**

```python
import torch
import numpy as np
from typing import List, Dict

class GeometryAnalyzer:
    """기하학적 특징(MAR) 분석기"""

    def __init__(self):
        # MFA → 한글 매핑
        self.mfa_to_korean = {
            'M': 'ㅁ', 'B': 'ㅂ', 'BB': 'ㅃ', 'Ph': 'ㅍ',
            'A': 'ㅏ', 'E': 'ㅔ', 'iA': 'ㅑ',
            'O': 'ㅗ', 'U': 'ㅜ', 'iO': 'ㅛ', 'iU': 'ㅠ',
            'I': 'ㅣ', 'EU': 'ㅡ', 'CHh': 'ㅊ'
        }

        # 음소 카테고리별 기대 MAR (korean_phoneme_config.py 기반)
        self.expected_mar_ranges = {
            'M': (0.10, 0.30), 'B': (0.10, 0.30),
            'BB': (0.10, 0.30), 'Ph': (0.10, 0.30),
            'A': (0.60, 0.90), 'E': (0.60, 0.90), 'iA': (0.60, 0.90),
            'O': (0.20, 0.50), 'U': (0.20, 0.50),
            'iO': (0.20, 0.50), 'iU': (0.20, 0.50),
            'I': (0.30, 0.60), 'EU': (0.30, 0.60),
            'CHh': (0.30, 0.60)
        }

    def analyze(
        self,
        geoms: torch.Tensor,
        phoneme_labels: List[str],
        mask: torch.Tensor,
        fps: float = 30.0
    ) -> dict:
        """전체 기하학적 분석"""
        return {
            'overall_statistics': self.analyze_mar_statistics(geoms, mask),
            'phoneme_mar': self.analyze_phoneme_mar(geoms, phoneme_labels, mask),
            'anomalous_frames': self.detect_anomalous_frames(
                geoms, phoneme_labels, mask, fps
            )
        }

    def analyze_mar_statistics(self, geoms: torch.Tensor, mask: torch.Tensor) -> dict:
        """전체 MAR 통계"""
        # 이전 계획과 동일
        # ... (생략)

    def analyze_phoneme_mar(
        self,
        geoms: torch.Tensor,
        phoneme_labels: List[str],
        mask: torch.Tensor
    ) -> List[dict]:
        """음소별 MAR 분석"""
        B, P, F, _ = geoms.shape
        phoneme_mar_list = []

        for p, phoneme_label in enumerate(phoneme_labels):
            valid_mars = []
            for f in range(F):
                if mask[0, p, f] == 1:
                    mar = geoms[0, p, f, 0].item()
                    valid_mars.append(mar)

            if not valid_mars:
                continue

            avg_mar = float(np.mean(valid_mars))

            # 기대 범위
            expected_min, expected_max = self.expected_mar_ranges.get(
                phoneme_label, (0.20, 0.80)
            )
            expected_mar = (expected_min + expected_max) / 2

            # 편차
            deviation = avg_mar - expected_mar
            deviation_percent = (deviation / expected_mar) * 100 if expected_mar > 0 else 0

            # 이상 판정
            is_anomalous = (avg_mar < expected_min) or (avg_mar > expected_max)

            # 설명
            if deviation > 0:
                explanation = f"기대보다 {abs(deviation_percent):.1f}% 더 벌어짐"
            else:
                explanation = f"기대보다 {abs(deviation_percent):.1f}% 덜 벌어짐"

            phoneme_korean = self.mfa_to_korean.get(phoneme_label, phoneme_label)

            phoneme_mar_list.append({
                'phoneme': phoneme_label,
                'phoneme_korean': phoneme_korean,
                'avg_mar': round(avg_mar, 4),
                'expected_mar': round(expected_mar, 4),
                'deviation_percent': round(deviation_percent, 2),
                'is_anomalous': is_anomalous,
                'explanation': explanation
            })

        return phoneme_mar_list

    def detect_anomalous_frames(
        self,
        geoms: torch.Tensor,
        phoneme_labels: List[str],
        mask: torch.Tensor,
        fps: float
    ) -> List[dict]:
        """이상치 프레임 탐지"""
        # 이전 계획과 유사하지만 expected_mar_ranges 사용
        # ... (생략)
```

---

### **Task 6: 한국어 설명 생성기** ⭐

**파일**: `mobile_deepfake_detector/src/xai/korean_explainer.py`

**브랜치 기여도 정보를 포함한 설명 생성**

```python
from typing import Dict, List

class KoreanExplainer:
    """한국어 설명 생성기"""

    def generate_summary(
        self,
        verdict: str,
        confidence: float,
        phoneme_analysis: dict,
        temporal_analysis: dict,
        geometry_analysis: dict,
        branch_contributions: dict = None  # 브랜치 기여도 추가!
    ) -> dict:
        """한국어 요약 생성"""

        title = self._generate_title(verdict, confidence)
        risk_level = self._determine_risk_level(verdict, confidence)

        top_phonemes = [
            score['phoneme_korean']
            for score in phoneme_analysis['phoneme_scores'][:3]
            if score['is_suspicious']
        ]

        primary_reason = self._generate_primary_reason(
            phoneme_analysis,
            temporal_analysis,
            geometry_analysis,
            branch_contributions
        )

        detailed_explanation = self._generate_detailed_explanation(
            verdict,
            confidence,
            phoneme_analysis,
            temporal_analysis,
            geometry_analysis,
            branch_contributions
        )

        return {
            'title': title,
            'primary_reason': primary_reason,
            'risk_level': risk_level,
            'top_suspicious_phonemes': top_phonemes,
            'detailed_explanation': detailed_explanation
        }

    def _generate_primary_reason(
        self,
        phoneme_analysis: dict,
        temporal_analysis: dict,
        geometry_analysis: dict,
        branch_contributions: dict
    ) -> str:
        """주요 이유 생성 - 브랜치 정보 포함"""

        # 의심 구간
        intervals = temporal_analysis.get('suspicious_intervals', [])

        # 지배적 브랜치
        dominant_branch = None
        if branch_contributions:
            if branch_contributions['visual']['is_dominant']:
                dominant_branch = 'visual'
            elif branch_contributions['geometry']['is_dominant']:
                dominant_branch = 'geometry'
            elif branch_contributions['identity']['is_dominant']:
                dominant_branch = 'identity'

        if intervals:
            top_interval = intervals[0]
            start = top_interval['start_sec']
            end = top_interval['end_sec']
            phoneme = top_interval['dominant_phoneme']

            # 브랜치 정보 추가
            if dominant_branch == 'visual':
                return f"{start:.1f}초~{end:.1f}초 구간에서 '{phoneme}' 발음 시 시각적 입 움직임이 부자연스럽습니다"
            elif dominant_branch == 'geometry':
                return f"{start:.1f}초~{end:.1f}초 구간에서 '{phoneme}' 발음 시 입 모양의 기하학적 특징이 비정상입니다"
            elif dominant_branch == 'identity':
                return f"{start:.1f}초~{end:.1f}초 구간에서 '{phoneme}' 발음 시 얼굴 일관성에 문제가 있습니다"
            else:
                return f"{start:.1f}초~{end:.1f}초 구간에서 '{phoneme}' 발음 시 입 움직임이 부자연스럽습니다"

        # 구간이 없으면 음소 분석 사용
        top_phoneme = phoneme_analysis['phoneme_scores'][0]
        phoneme = top_phoneme['phoneme_korean']
        explanation = top_phoneme['explanation']

        return f"'{phoneme}' 발음에서 이상 감지: {explanation}"

    def _generate_detailed_explanation(
        self,
        verdict: str,
        confidence: float,
        phoneme_analysis: dict,
        temporal_analysis: dict,
        geometry_analysis: dict,
        branch_contributions: dict
    ) -> str:
        """상세 설명 생성 (200자 이내) - 브랜치 정보 포함"""
        parts = []

        # 1. 판정 결과
        if verdict == 'fake':
            parts.append(f"이 영상은 딥페이크일 가능성이 {confidence*100:.1f}%입니다.")
        else:
            parts.append(f"이 영상은 실제 영상일 가능성이 {confidence*100:.1f}%입니다.")

        # 2. 브랜치 기여도 정보
        if branch_contributions:
            if branch_contributions['visual']['is_dominant']:
                parts.append("시각적 입 움직임 분석에서 주요 이상이 발견되었습니다.")
            elif branch_contributions['geometry']['is_dominant']:
                parts.append("입 모양의 기하학적 특징 분석에서 주요 이상이 발견되었습니다.")
            elif branch_contributions['identity']['is_dominant']:
                parts.append("얼굴 일관성 분석에서 주요 이상이 발견되었습니다.")

        # 3. 의심 음소
        suspicious_phonemes = [
            s['phoneme_korean']
            for s in phoneme_analysis['phoneme_scores'][:3]
            if s['is_suspicious']
        ]

        if suspicious_phonemes:
            phonemes_str = ', '.join(suspicious_phonemes)
            parts.append(f"{phonemes_str} 음소에서 부자연스러운 입 움직임이 감지되었습니다.")

        # 4. 이상치 개수
        anomaly_count = geometry_analysis['overall_statistics']['anomaly_count']
        if anomaly_count > 0:
            parts.append(f"{anomaly_count}개 프레임에서 기하학적 이상이 발견되었습니다.")

        # 합치기 (200자 제한)
        full_text = ' '.join(parts)
        if len(full_text) > 200:
            full_text = full_text[:197] + '...'

        return full_text

    def _generate_title(self, verdict: str, confidence: float) -> str:
        """제목 생성"""
        conf_pct = confidence * 100

        if verdict == 'fake':
            if confidence >= 0.98:
                return f"🚨 명확한 딥페이크 영상 (신뢰도: {conf_pct:.1f}%)"
            elif confidence >= 0.95:
                return f"⚠️ 딥페이크 영상 의심됨 (신뢰도: {conf_pct:.1f}%)"
            elif confidence >= 0.90:
                return f"⚠️ 딥페이크 가능성 있음 (신뢰도: {conf_pct:.1f}%)"
            else:
                return f"❓ 딥페이크 여부 불확실 (신뢰도: {conf_pct:.1f}%)"
        else:
            if confidence >= 0.95:
                return f"✅ 실제 영상으로 판단됨 (신뢰도: {conf_pct:.1f}%)"
            elif confidence >= 0.90:
                return f"✅ 자연스러운 영상입니다 (신뢰도: {conf_pct:.1f}%)"
            else:
                return f"✅ 실제 영상 가능성 높음 (신뢰도: {conf_pct:.1f}%)"

    def _determine_risk_level(self, verdict: str, confidence: float) -> str:
        """위험도 판정"""
        if verdict == 'fake':
            if confidence >= 0.98:
                return 'critical'
            elif confidence >= 0.95:
                return 'high'
            elif confidence >= 0.90:
                return 'medium'
            else:
                return 'low'
        else:
            return 'low'
```

---

### **Task 7: 통합 결과 생성기** ⭐⭐

**파일**: `mobile_deepfake_detector/src/xai/result_builder.py`

**브랜치 기여도 정보를 추가한 결과 조립**

```python
import uuid
from datetime import datetime
from typing import Dict

class XAIResultBuilder:
    """XAI 결과 조립기"""

    def build_complete_result(
        self,
        video_id: str,
        video_info: dict,
        detection_result: dict,
        phoneme_analysis: dict,
        temporal_analysis: dict,
        geometry_analysis: dict,
        korean_summary: dict,
        model_info: dict,
        branch_contributions: dict,  # 브랜치 기여도 추가!
        processing_time_ms: float
    ) -> dict:
        """
        DeepfakeXAIResult 인터페이스에 맞춰 최종 JSON 조립
        """
        result = {
            'metadata': {
                'video_id': video_id,
                'request_id': f"req_{uuid.uuid4().hex[:8]}",
                'processed_at': datetime.now().isoformat(),
                'processing_time_ms': round(processing_time_ms, 2)
            },
            'video_info': video_info,
            'detection': detection_result,
            'summary': korean_summary,
            'phoneme_analysis': phoneme_analysis,
            'temporal_analysis': temporal_analysis,
            'geometry_analysis': geometry_analysis,
            'model_info': model_info
        }

        # 브랜치 기여도 추가 (선택사항 - 인터페이스에는 없지만 유용)
        if branch_contributions:
            result['branch_contributions'] = branch_contributions

        return result
```

---

### **Task 8: 시각화 유틸리티** 🎨

**파일**: `mobile_deepfake_detector/src/xai/visualizer.py`

**브랜치 기여도 시각화 추가**

```python
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import List, Dict

class XAIVisualizer:
    """XAI 시각화 도구"""

    def create_temporal_heatmap(self, frame_scores: List[dict], output_path: str) -> str:
        """시간대별 히트맵"""
        # 이전 계획과 동일
        # ... (생략)

    def create_phoneme_bar_chart(self, phoneme_scores: List[dict], output_path: str) -> str:
        """음소별 어텐션 가중치 막대 그래프"""
        # 이전 계획과 동일
        # ... (생략)

    def create_mar_timeline(
        self,
        frame_scores: List[dict],
        expected_range: List[float],
        output_path: str
    ) -> str:
        """MAR 값 타임라인"""
        # 이전 계획과 동일
        # ... (생략)

    def create_branch_contribution_pie(
        self,
        branch_contributions: dict,
        output_path: str
    ) -> str:
        """
        브랜치 기여도 파이 차트 (NEW!)

        Args:
            branch_contributions: {
                'visual': {'contribution_score': 0.45, ...},
                'geometry': {'contribution_score': 0.30, ...},
                'identity': {'contribution_score': 0.25, ...}
            }
        """
        if not branch_contributions:
            return None

        labels = ['Visual\n(입 움직임)', 'Geometry\n(입 모양)', 'Identity\n(얼굴 일관성)']
        sizes = [
            branch_contributions['visual']['contribution_score'],
            branch_contributions['geometry']['contribution_score'],
            branch_contributions['identity']['contribution_score']
        ]
        colors = ['#ff9999', '#66b3ff', '#99ff99']
        explode = [0.1 if branch_contributions[b]['is_dominant'] else 0
                   for b in ['visual', 'geometry', 'identity']]

        plt.figure(figsize=(8, 8))
        plt.pie(sizes, explode=explode, labels=labels, colors=colors,
                autopct='%1.1f%%', shadow=True, startangle=90)
        plt.title('PIA 브랜치별 기여도 분석', fontsize=14, fontweight='bold', pad=20)
        plt.axis('equal')
        plt.tight_layout()

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        return output_path
```

---

### **Task 9: XAI 추론 스크립트** 🚀

**파일**: `mobile_deepfake_detector/scripts/explain_video.py`

```python
"""
XAI 추론 스크립트 - 단일 비디오 예측 설명

사용법:
    python scripts/explain_video.py \
        --checkpoint outputs/pia_aug50/checkpoints/best.pth \
        --config configs/train_pia.yaml \
        --npz-path preprocessed_data_phoneme/test/sample.npz \
        --output-dir outputs/xai/sample/ \
        --save-visualizations
"""

import os
import sys
import argparse
import logging
import json
import yaml
from pathlib import Path

import torch
import numpy as np

# Add project root
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.pia_model import create_pia_model
from src.xai.pia_explainer import PIAExplainer
from src.xai.visualizer import XAIVisualizer


def setup_logging():
    """Setup logging"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)


def load_preprocessed_sample(npz_path: str) -> dict:
    """
    전처리된 .npz 파일 로드

    KoreanPhonemeDataset 형식:
    - geometry: (P, F, 4)
    - images: (P, F, 3, H, W)
    - arcface: (P, F, 512)
    - mask: (P, F)
    - phoneme_labels: List[str] (MFA 포맷)
    """
    data = np.load(npz_path, allow_pickle=True)

    # Batch 차원 추가
    return {
        'geoms': torch.from_numpy(data['geometry']).unsqueeze(0).float(),
        'imgs': torch.from_numpy(data['images']).unsqueeze(0).float(),
        'arcs': torch.from_numpy(data['arcface']).unsqueeze(0).float(),
        'mask': torch.from_numpy(data['mask']).unsqueeze(0).float(),
        'phoneme_labels': data.get('phoneme_labels', ['A']*14).tolist(),
        'video_info': {
            'duration_sec': float(data.get('duration', 15.0)),
            'total_frames': int(data['images'].shape[0] * data['images'].shape[1]),  # P*F
            'fps': 30.0,
            'resolution': '1080x1920'
        }
    }


def main():
    parser = argparse.ArgumentParser(description='PIA XAI Video Explanation')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--npz-path', type=str, required=True)
    parser.add_argument('--output-dir', type=str, required=True)
    parser.add_argument('--save-visualizations', action='store_true')
    parser.add_argument('--device', type=str, default='cuda')

    args = parser.parse_args()
    logger = setup_logging()

    # Output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load config
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # Device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Load model
    logger.info(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    model = create_pia_model(
        num_phonemes=config['data']['num_phonemes'],
        frames_per_phoneme=config['data']['frames_per_phoneme'],
        arcface_dim=config['model']['arcface_dim'],
        geo_dim=config['model']['geo_dim'],
        embed_dim=config['model']['embed_dim'],
        num_heads=config['model']['num_heads'],
        num_classes=config['model']['num_classes'],
        use_temporal_loss=False
    )

    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    logger.info("Model loaded successfully!")

    # Load data
    logger.info(f"Loading: {args.npz_path}")
    sample = load_preprocessed_sample(args.npz_path)

    geoms = sample['geoms'].to(device)
    imgs = sample['imgs'].to(device)
    arcs = sample['arcs'].to(device)
    mask = sample['mask'].to(device)
    phoneme_labels = sample['phoneme_labels']
    video_info = sample['video_info']

    video_id = Path(args.npz_path).stem

    # XAI Explanation
    logger.info("Generating XAI explanation...")
    explainer = PIAExplainer(model, device)

    result = explainer.explain(
        geoms=geoms,
        imgs=imgs,
        arcs=arcs,
        mask=mask,
        video_id=video_id,
        phoneme_labels=phoneme_labels,
        video_info=video_info,
        fps=30.0
    )

    # Save JSON
    json_path = output_dir / f"{video_id}_xai_result.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    logger.info(f"XAI result saved: {json_path}")

    # Print summary
    logger.info("\n" + "="*70)
    logger.info("딥페이크 탐지 결과 요약")
    logger.info("="*70)
    logger.info(f"\n제목: {result['summary']['title']}")
    logger.info(f"\n주요 이유: {result['summary']['primary_reason']}")
    logger.info(f"\n위험도: {result['summary']['risk_level']}")
    logger.info(f"\n의심 음소: {', '.join(result['summary']['top_suspicious_phonemes'])}")
    logger.info(f"\n상세 설명:\n{result['summary']['detailed_explanation']}")

    # 브랜치 기여도
    if 'branch_contributions' in result:
        logger.info(f"\n브랜치 기여도:")
        logger.info(f"  Visual: {result['branch_contributions']['visual']['contribution_score']*100:.1f}%")
        logger.info(f"  Geometry: {result['branch_contributions']['geometry']['contribution_score']*100:.1f}%")
        logger.info(f"  Identity: {result['branch_contributions']['identity']['contribution_score']*100:.1f}%")

    logger.info("\n" + "="*70)

    # Visualizations
    if args.save_visualizations:
        logger.info("\nGenerating visualizations...")
        visualizer = XAIVisualizer()

        # Temporal heatmap
        heatmap_path = output_dir / f"{video_id}_temporal_heatmap.png"
        visualizer.create_temporal_heatmap(
            result['temporal_analysis']['frame_scores'],
            str(heatmap_path)
        )
        logger.info(f"  Temporal heatmap: {heatmap_path}")

        # Phoneme bar chart
        bar_path = output_dir / f"{video_id}_phoneme_attention.png"
        visualizer.create_phoneme_bar_chart(
            result['phoneme_analysis']['phoneme_scores'],
            str(bar_path)
        )
        logger.info(f"  Phoneme bar chart: {bar_path}")

        # MAR timeline
        mar_path = output_dir / f"{video_id}_mar_timeline.png"
        visualizer.create_mar_timeline(
            result['temporal_analysis']['frame_scores'],
            result['geometry_analysis']['overall_statistics']['expected_range'],
            str(mar_path)
        )
        logger.info(f"  MAR timeline: {mar_path}")

        # Branch contribution pie (NEW!)
        if 'branch_contributions' in result:
            pie_path = output_dir / f"{video_id}_branch_contribution.png"
            visualizer.create_branch_contribution_pie(
                result['branch_contributions'],
                str(pie_path)
            )
            logger.info(f"  Branch contribution: {pie_path}")

    logger.info("\n✅ XAI explanation completed!")


if __name__ == '__main__':
    main()
```

---

## 🔄 데이터 흐름도

```
비디오 입력 (.mp4)
  ↓
[전처리 파이프라인 - KoreanPhonemeDataset]
음소별 특징 추출
  ↓
geoms (1, P, F, 4)         - P=14 phonemes, F=5 frames
imgs (1, P, F, 3, H, W)
arcs (1, P, F, 512)
mask (1, P, F)
phoneme_labels (14개 MFA 포맷: "M", "A", ...)
  ↓
[PIAModel.forward() + Forward Hook]
  ├→ Visual Branch: 3D CNN + EfficientNet → v (1, P, E)
  ├→ Geometry Branch: MLP → g (1, P, E)
  ├→ Identity Branch: ArcFace MLP → a (1, P, E)
  └→ Fusion: Concat [v,g,a] → (1, P, 3*E)
       ↓
     MultiHeadAttentionPooling
       ├→ Attention Weights w (1, H, 1, P) ← HOOK 캡처!
       └→ Pooled (1, 3*E)
  ↓
Logits (1, 2) → Softmax → Probabilities
  ↓
[XAI 분석 파이프라인]
  ├→ BranchContributionAnalyzer (NEW!)
  │   └→ Visual/Geometry/Identity 기여도
  ├→ PhonemeAttentionAnalyzer
  │   └→ 음소별 의심도 (어텐션 가중치 기반)
  ├→ TemporalAnalyzer
  │   └→ 프레임별/구간별 의심도
  ├→ GeometryAnalyzer
  │   └→ MAR 이상치 탐지
  └→ KoreanExplainer
      └→ 한국어 설명 (브랜치 정보 포함)
  ↓
[XAIResultBuilder]
DeepfakeXAIResult JSON
  ↓
[Visualizer]
  ├→ temporal_heatmap.png
  ├→ phoneme_attention.png
  ├→ mar_timeline.png
  └→ branch_contribution.png (NEW!)
```

---

## 📂 파일 구조

```
mobile_deepfake_detector/
├── src/
│   ├── models/
│   │   └── pia_model.py                # 기존 (MultiHeadAttentionPooling 수정 필요)
│   ├── data/
│   │   ├── phoneme_dataset.py          # 기존 (참고용)
│   │   └── ...
│   ├── utils/
│   │   ├── korean_phoneme_config.py    # 기존 (음소 카테고리 참고)
│   │   └── ...
│   └── xai/
│       ├── __init__.py                  # 수정
│       ├── pia_explainer.py            # 새로 생성 ⭐⭐
│       ├── branch_contribution.py      # 새로 생성 ⭐⭐ (NEW!)
│       ├── phoneme_attention.py        # 새로 생성 ⭐⭐⭐
│       ├── temporal_analyzer.py        # 새로 생성 ⭐⭐⭐
│       ├── geometry_analyzer.py        # 새로 생성 ⭐⭐
│       ├── korean_explainer.py         # 새로 생성 ⭐
│       ├── result_builder.py           # 새로 생성 ⭐⭐
│       └── visualizer.py               # 새로 생성 🎨
│
└── scripts/
    └── explain_video.py                # 새로 생성 🚀
```

---

## ✅ 성공 기준

### 필수 요구사항
- ✅ **PIA 모델 기반**: Visual, Geometry, Identity 3개 브랜치 활용
- ✅ **브랜치 기여도 분석**: 각 브랜치가 예측에 얼마나 기여했는지 정량화
- ✅ **음소별 어텐션**: MultiHeadAttentionPooling의 어텐션 가중치 추출
- ✅ **한국어 음소**: MFA 포맷 ("M", "A", ...) → 한글 ("ㅁ", "ㅏ", ...) 매핑
- ✅ **인터페이스 일치**: `DeepfakeXAIResult` 구조와 정확히 일치
- ✅ **한국어 설명**: 자연스러운 한국어 요약 및 설명
- ✅ **모델 무수정**: PIA 모델 코드 최소 수정 (MultiHeadAttentionPooling만 수정)
- ✅ **시각화**: 히트맵, 막대그래프, 타임라인, 파이차트

### 코드 참고 제한
- ✅ **참고 가능**: `pia_model.py`, `phoneme_dataset.py`, `korean_phoneme_config.py`
- ❌ **참고 금지**: MMMS-BA 모델, evaluate_pia.py, 기타 스크립트

---

## 🎯 구현 순서 추천

1. **Task 1** (아키텍처) - Hook 등록 및 전체 구조
2. **Task 2** (브랜치 기여도) - 3개 브랜치 분석 (NEW!)
3. **Task 3** (음소별 어텐션) - 핵심 XAI 기능
4. **Task 4** (시간대별 분석) - 프레임별 의심도
5. **Task 5** (MAR 분석) - 기하학적 이상 탐지
6. **Task 6** (한국어 설명) - 사용자 친화적 출력
7. **Task 7** (결과 조립) - 최종 JSON 생성
8. **Task 9** (추론 스크립트) - 전체 통합 테스트
9. **Task 8** (시각화) - 추가 기능

---

## 💡 핵심 인사이트

### PIA의 3개 브랜치 활용

PIA 모델은 **3가지 관점**에서 딥페이크를 탐지합니다:

1. **Visual Branch** (시각적 입 움직임)
   - 3D CNN으로 시간적 패턴 학습
   - EfficientNet-B0로 고차원 특징 추출
   - → "입이 자연스럽게 움직이는가?"

2. **Geometry Branch** (기하학적 입 모양)
   - MAR 등 4가지 기하학적 특징 분석
   - → "입 모양이 올바른가?"

3. **Identity Branch** (얼굴 일관성)
   - ArcFace 임베딩으로 얼굴 특징 추출
   - 시간적 일관성 검사
   - → "동일 인물인가?"

**XAI 전략**: 각 브랜치의 **기여도**를 정량화하여 "어떤 관점에서 문제가 발견되었는지" 설명!

### MultiHeadAttentionPooling의 어텐션

```python
# pia_model.py line 50-51
attn = (q @ x.transpose(2, 3)) / (D ** 0.5)  # (B, H, 1, P)
w = attn.softmax(dim=-1)  # 음소별 어텐션 가중치!
```

이 `w`가 **"모델이 어떤 음소를 의심하는지"**를 직접 알려줍니다!

### 한국어 음소 카테고리 활용

`korean_phoneme_config.py`의 음소 분류를 XAI에 활용:

- **Bilabial** (M, B, BB, Ph): MAR 0.10-0.30 (낮음)
- **Open Vowels** (A, E, iA): MAR 0.60-0.90 (높음)
- **Rounded Vowels** (O, U, iO, iU): MAR 0.20-0.50 (중간)
- **Close Vowels** (I, EU): MAR 0.30-0.60 (중간)

→ 카테고리별 **기대 MAR 범위**를 설정하여 이상 판정!

---

## 🚀 다음 단계

이 계획서를 바탕으로 구현을 시작할 수 있습니다.

**중요 변경사항**:
1. ✅ PIA 모델의 3가지 브랜치 중심으로 재설계
2. ✅ 브랜치 기여도 분석 추가 (새로운 기능!)
3. ✅ MFA 음소 포맷 사용 ("M", "A", ...) → 한글 매핑
4. ✅ `korean_phoneme_config.py`의 음소 카테고리 활용
5. ✅ MMMS-BA 등 다른 코드 참고 제거

**추천 시작점**: Task 1 (아키텍처)부터 구현하여 Hook 시스템을 먼저 구축하세요!