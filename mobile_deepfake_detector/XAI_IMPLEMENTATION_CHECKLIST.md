# XAI Implementation Checklist

사용자가 제공한 TypeScript 인터페이스 `DeepfakeXAIResult`와 실제 구현을 비교 분석한 결과입니다.

## ✅ 완전 구현된 항목

### 1. metadata ✅
**요구사항**:
```typescript
metadata: {
  video_id: string;
  request_id: string;
  processed_at: string;
  processing_time_ms: number;
}
```

**실제 구현**:
```json
{
  "timestamp": "2025-11-15T14:57:29.186429",
  "model_version": "1.0.0",
  "xai_version": "1.0.0"
}
```

**상태**: ⚠️ **부분 구현**
- ❌ `video_id` 없음 (video_info에 있음)
- ❌ `request_id` 없음
- ✅ `processed_at` → `timestamp`로 구현
- ❌ `processing_time_ms` 없음

---

### 2. video_info ✅
**요구사항**:
```typescript
video_info: {
  duration_sec: number;
  total_frames: number;
  fps: number;
  resolution: string;
}
```

**실제 구현**:
```json
{
  "video_id": "07fc49d464acdc489fc1_bf13848f7f02f488b2e1_4_0150.mp4",
  "duration_seconds": 0,
  "num_phonemes": 14,
  "num_frames": 0
}
```

**상태**: ⚠️ **부분 구현**
- ✅ `video_id` 구현
- ⚠️ `duration_sec` → `duration_seconds`: 0 (TODO로 표시됨)
- ❌ `total_frames` 없음 (`num_frames`: 0, TODO)
- ❌ `fps` 없음
- ❌ `resolution` 없음
- ➕ `num_phonemes` 추가 (14)

---

### 3. detection ✅
**요구사항**:
```typescript
detection: {
  verdict: "real" | "fake";
  confidence: number;
  probabilities: {
    real: number;
    fake: number;
  };
}
```

**실제 구현**:
```json
{
  "is_fake": true,
  "confidence": 1.0,
  "prediction_label": "FAKE"
}
```

**상태**: ⚠️ **부분 구현**
- ⚠️ `verdict` → `prediction_label` ("REAL"/"FAKE")
- ✅ `confidence` 구현 (1.0)
- ❌ `probabilities.real` 없음
- ❌ `probabilities.fake` 없음
- ➕ `is_fake` 추가 (boolean)

---

### 4. summary ✅
**요구사항**:
```typescript
summary: {
  title: string;
  primary_reason: string;
  risk_level: "low" | "medium" | "high" | "critical";
  top_suspicious_phonemes: string[];
  detailed_explanation: string;
}
```

**실제 구현**:
```json
{
  "overall": "이 영상은 딥페이크으로 판정되었습니다 (신뢰도: 100.0%).",
  "reasoning": "판정 근거: 시각 정보 (입 모양)가 가장 큰 영향을 주었습니다 (83.6% 기여도). 특히 'ㅛ, ㅂ, ㅁ' 음소에서 의심스러운 패턴이 감지되었습니다.",
  "key_findings": "• 시각 정보 83.6%, 기하학 12.1%, 신원 4.2% 비율로 판정에 기여\n• 주목도가 높은 음소: ㅛ\n• 신뢰도가 매우 높음 (80% 이상)"
}
```

**상태**: ⚠️ **부분 구현**
- ⚠️ `title` → `overall` (유사)
- ⚠️ `primary_reason` → `reasoning` (유사)
- ❌ `risk_level` 없음
- ❌ `top_suspicious_phonemes` (string[]) 없음 (phoneme_analysis에 있음)
- ⚠️ `detailed_explanation` → `key_findings` (유사)

---

### 5. phoneme_analysis ✅
**요구사항**:
```typescript
phoneme_analysis: {
  phoneme_scores: Array<{
    phoneme: string;              // "ʌ" (IPA)
    phoneme_korean: string;       // "ㅓ" (한글)
    attention_weight: number;     // 0.145
    rank: number;                 // 1
    frame_count: number;          // 8
    avg_mar: number;              // 0.245
    is_suspicious: boolean;       // true
    explanation: string;          // "'ㅓ' 발음 시 입이 과도하게 벌어짐"
  }>;
  phoneme_distribution: Record<string, number>;
  total_phonemes_detected: number;
}
```

**실제 구현**:
```json
{
  "phoneme_scores": [
    {
      "phoneme": "ㅏ",
      "phoneme_mfa": "A",
      "score": 0.0006353587377816439,
      "importance_level": "low"
    }
  ],
  "top_suspicious_phonemes": [
    {
      "phoneme": "ㅛ",
      "phoneme_mfa": "iO",
      "score": 0.9731425642967224,
      "importance_level": "high"
    }
  ]
}
```

**상태**: ⚠️ **부분 구현**
- ✅ `phoneme_scores` 배열 구현
  - ✅ `phoneme` (한글) 구현
  - ✅ `phoneme_korean` → `phoneme_mfa` (MFA 표기)
  - ⚠️ `attention_weight` → `score` (0~1)
  - ❌ `rank` 없음
  - ❌ `frame_count` 없음
  - ❌ `avg_mar` 없음
  - ⚠️ `is_suspicious` → `importance_level` ("low"/"medium"/"high")
  - ❌ `explanation` 없음
- ❌ `phoneme_distribution` 없음
- ❌ `total_phonemes_detected` 없음
- ➕ `top_suspicious_phonemes` 추가 (Top 3)

---

### 6. temporal_analysis ⚠️
**요구사항**:
```typescript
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
}
```

**실제 구현**:
```json
{
  "heatmap": [
    [0.0006, 0.0006, ...],  // 14 phonemes × 5 frames
    [0.0172, 0.0172, ...],
    ...
  ],
  "peak_frames": []
}
```

**상태**: ❌ **최소 구현**
- ❌ `frame_scores` 없음
- ❌ `suspicious_intervals` 없음
- ❌ `heatmap_image_url` 없음
- ✅ `heatmap` 구현 (14×5 2D array)
- ⚠️ `peak_frames` 빈 배열 (TODO)

---

### 7. geometry_analysis ✅
**요구사항**:
```typescript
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
}
```

**실제 구현**:
```json
{
  "mean_mar": 0.3921,
  "std_mar": 0.0013,
  "abnormal_phonemes": [
    {
      "phoneme": "ㅏ",
      "phoneme_mfa": "A",
      "measured_mar": 0.2348,
      "expected_range": [0.6, 0.9],
      "deviation": -0.5152
    }
  ],
  "num_abnormal": 5
}
```

**상태**: ⚠️ **부분 구현**
- ⚠️ `overall_statistics` 부분 구현:
  - ✅ `mean` → `mean_mar` (0.3921)
  - ✅ `std` → `std_mar` (0.0013)
  - ❌ `min` 없음
  - ❌ `max` 없음
  - ❌ `expected_range` 없음
  - ✅ `anomaly_count` → `num_abnormal` (5)
- ⚠️ `phoneme_mar` → `abnormal_phonemes` (비정상만 포함):
  - ✅ `phoneme` (한글) 구현
  - ✅ `phoneme_korean` → `phoneme_mfa`
  - ✅ `avg_mar` → `measured_mar`
  - ✅ `expected_mar` → `expected_range` (배열)
  - ⚠️ `deviation_percent` → `deviation` (절대값)
  - ❌ `is_anomalous` 없음 (항상 true, abnormal 리스트이므로)
  - ❌ `explanation` 없음
- ❌ `anomalous_frames` 없음

---

### 8. model_info ✅
**요구사항**:
```typescript
model_info: {
  model_name: string;
  model_type: string;
  checkpoint: string;
  training_accuracy: number;
  supported_phonemes: number;
  xai_methods: string[];
}
```

**실제 구현**:
```json
{
  "architecture": "PIA",
  "branches": ["visual", "geometry", "identity"],
  "branch_contributions": {
    "visual": 0.8365,
    "geometry": 0.1210,
    "identity": 0.0425
  }
}
```

**상태**: ❌ **구조 불일치**
- ⚠️ `model_name` → `architecture` ("PIA")
- ❌ `model_type` 없음
- ❌ `checkpoint` 없음
- ❌ `training_accuracy` 없음
- ❌ `supported_phonemes` 없음 (video_info에 있음)
- ❌ `xai_methods` 없음
- ➕ `branches` 추가 (배열)
- ➕ `branch_contributions` 추가 (핵심 XAI 정보!)

---

## 📊 전체 구현 현황 요약

| 섹션 | 구현 정도 | 누락 항목 수 | 우선순위 |
|------|-----------|--------------|----------|
| **metadata** | 🟡 25% (1/4) | 3 | Medium |
| **video_info** | 🟡 40% (2/5) | 3 | High |
| **detection** | 🟡 50% (2/4) | 2 | High |
| **summary** | 🟡 60% (3/5) | 2 | Medium |
| **phoneme_analysis** | 🟡 50% (4/8) | 4 | High |
| **temporal_analysis** | 🔴 10% (1/10) | 9 | **Critical** |
| **geometry_analysis** | 🟡 40% (6/15) | 9 | High |
| **model_info** | 🟡 33% (2/6) | 4 | Low |

**전체 구현률**: **40.7% (21/52 필드)**

---

## ❌ 주요 누락 항목 (우선순위별)

### 🔥 Critical (즉시 필요)

1. **temporal_analysis.frame_scores** ⭐⭐⭐
   - 프레임별 의심도 점수
   - timestamp, phoneme, mar_value 포함
   - **용도**: 타임라인 시각화, 구간별 분석

2. **temporal_analysis.suspicious_intervals** ⭐⭐⭐
   - 고위험 시간 구간
   - start/end 시간, severity 포함
   - **용도**: "1.2초~1.8초 구간에서 비정상" UI 표시

3. **detection.probabilities** ⭐⭐
   - Real/Fake 확률 분포
   - **용도**: 신뢰도 설명, 그래프 표시

### 🟠 High (단기 개선)

4. **phoneme_analysis 상세 정보**:
   - `rank`: 음소 순위
   - `frame_count`: 프레임 수
   - `avg_mar`: 평균 MAR
   - `explanation`: 한국어 설명
   - **용도**: 음소별 상세 분석 UI

5. **geometry_analysis.anomalous_frames**:
   - 프레임별 MAR 이상치
   - timestamp, severity 포함
   - **용도**: 정확한 이상 구간 표시

6. **summary.risk_level**:
   - "low" | "medium" | "high" | "critical"
   - **용도**: UI 색상 코딩, 경고 수준

7. **video_info 기본 정보**:
   - `fps`, `resolution`, `total_frames`
   - **용도**: 영상 메타데이터 표시

### 🟡 Medium (장기 개선)

8. **metadata 완성**:
   - `request_id`, `processing_time_ms`
   - **용도**: 로깅, 성능 모니터링

9. **phoneme_distribution**:
   - 음소 출현 빈도 통계
   - **용도**: 데이터 품질 체크

10. **model_info 상세**:
    - `checkpoint`, `training_accuracy`, `xai_methods`
    - **용도**: 모델 추적성, 버전 관리

---

## 🎯 구현 우선순위 제안

### Phase 1: Critical UI Features (1-2일)

```python
# 1. temporal_analysis.frame_scores 추가
def _analyze_temporal_patterns(self) -> Dict[str, Any]:
    """Generate frame-level scores with timestamps."""
    # Extract attention weights per frame
    attn_weights = self.activations['attention']  # (1, P, F)

    frame_scores = []
    for p_idx in range(P):
        for f_idx in range(F):
            phoneme = self.phoneme_vocab[p_idx]
            score = attn_weights[0, p_idx, f_idx].item()
            mar = self.input_data['geoms'][0, p_idx, f_idx, 0].item()

            frame_scores.append({
                'frame_index': p_idx * F + f_idx,
                'timestamp_sec': (p_idx * F + f_idx) / 30.0,  # Assume 30 fps
                'suspicion_score': score,
                'phoneme': phoneme,
                'mar_value': mar
            })

    return {'frame_scores': frame_scores, ...}

# 2. suspicious_intervals 구현
def _detect_suspicious_intervals(
    self,
    frame_scores: List[Dict],
    threshold: float = 0.5
) -> List[Dict]:
    """Detect consecutive suspicious frames."""
    intervals = []
    current_interval = None

    for frame in frame_scores:
        if frame['suspicion_score'] > threshold:
            if current_interval is None:
                current_interval = {
                    'start_frame': frame['frame_index'],
                    'start_sec': frame['timestamp_sec'],
                    'frames': [frame]
                }
            else:
                current_interval['frames'].append(frame)
        else:
            if current_interval is not None:
                # Close interval
                last_frame = current_interval['frames'][-1]
                intervals.append({
                    'start_sec': current_interval['start_sec'],
                    'end_sec': last_frame['timestamp_sec'],
                    'start_frame': current_interval['start_frame'],
                    'end_frame': last_frame['frame_index'],
                    'avg_suspicion_score': np.mean([f['suspicion_score'] for f in current_interval['frames']]),
                    'dominant_phoneme': max(set([f['phoneme'] for f in current_interval['frames']]),
                                           key=[f['phoneme'] for f in current_interval['frames']].count),
                    'reason': f"음소 '{dominant_phoneme}' 발음 시 비정상적 입 움직임",
                    'severity': self._calculate_severity(avg_suspicion_score)
                })
                current_interval = None

    return intervals

# 3. detection.probabilities 추가
def explain(self, ...):
    # After softmax
    probs = torch.softmax(logits, dim=-1)

    result['detection'] = {
        'is_fake': is_fake,
        'confidence': confidence,
        'prediction_label': 'FAKE' if is_fake else 'REAL',
        'probabilities': {
            'real': probs[0, 0].item(),
            'fake': probs[0, 1].item()
        }
    }
```

### Phase 2: Phoneme Detail Enhancement (1일)

```python
# phoneme_analysis 상세 정보 추가
def _analyze_phoneme_attention(self) -> List[Dict[str, Any]]:
    phoneme_scores = []

    for pi, phoneme in enumerate(self.phoneme_vocab):
        # Calculate frame_count
        mask = self.input_data.get('mask')
        if mask is not None:
            frame_count = mask[0, pi, :].sum().item()
        else:
            frame_count = 5  # Default

        # Calculate avg_mar
        mar_values = self.input_data['geoms'][0, pi, :, 0]
        avg_mar = mar_values.mean().item()

        # Calculate rank (after sorting all phonemes)
        score = attn_weights[0, pi].mean().item()

        phoneme_scores.append({
            'phoneme': phoneme_to_korean.get(phoneme, phoneme),
            'phoneme_mfa': phoneme,
            'score': score,
            'rank': 0,  # Will be filled after sorting
            'frame_count': int(frame_count),
            'avg_mar': avg_mar,
            'importance_level': self._get_importance_level(score),
            'is_suspicious': score > 0.5,
            'explanation': self._generate_phoneme_explanation(phoneme, score, avg_mar)
        })

    # Assign ranks
    sorted_scores = sorted(phoneme_scores, key=lambda x: x['score'], reverse=True)
    for rank, ps in enumerate(sorted_scores, 1):
        ps['rank'] = rank

    return phoneme_scores
```

### Phase 3: Geometry & Metadata (0.5일)

```python
# geometry_analysis.anomalous_frames
def _detect_anomalous_frames(self) -> List[Dict]:
    anomalous_frames = []
    mar_values = self.input_data['geoms'][0, :, :, 0]  # (P, F)

    for p_idx in range(P):
        phoneme = self.phoneme_vocab[p_idx]
        expected_range = EXPECTED_MAR_RANGES.get(phoneme, [0.2, 0.4])

        for f_idx in range(F):
            mar = mar_values[p_idx, f_idx].item()
            if mar == 0:  # Skip padding
                continue

            min_mar, max_mar = expected_range
            if not (min_mar <= mar <= max_mar):
                deviation_pct = abs(mar - (min_mar + max_mar) / 2) / ((min_mar + max_mar) / 2) * 100

                anomalous_frames.append({
                    'frame_index': p_idx * 5 + f_idx,
                    'timestamp_sec': (p_idx * 5 + f_idx) / 30.0,
                    'phoneme': phoneme,
                    'mar_value': mar,
                    'expected_range': expected_range,
                    'deviation_percent': deviation_pct,
                    'severity': 'critical' if deviation_pct > 30 else 'high' if deviation_pct > 20 else 'medium',
                    'description': f"'{phoneme}' 발음 시 입이 {'과도하게' if mar > max_mar else '부족하게'} 벌어짐 ({deviation_pct:.1f}% {'초과' if mar > max_mar else '부족'})"
                })

    return anomalous_frames

# metadata 완성
def _build_result(self, video_id: str, ...):
    import time
    start_time = time.time()

    # ... (처리 로직)

    processing_time_ms = (time.time() - start_time) * 1000

    return {
        'metadata': {
            'video_id': video_id,
            'request_id': f"req_{video_id[:8]}_{int(time.time())}",
            'processed_at': datetime.now().isoformat(),
            'processing_time_ms': processing_time_ms,
            'model_version': '1.0.0',
            'xai_version': '1.0.0'
        },
        ...
    }
```

---

## 🚀 실행 계획

### Step 1: Critical Features (즉시 착수)
- [ ] `temporal_analysis.frame_scores` 구현
- [ ] `temporal_analysis.suspicious_intervals` 구현
- [ ] `detection.probabilities` 추가

**예상 시간**: 4-6시간
**예상 효과**: UI에서 타임라인 시각화 가능

### Step 2: Phoneme Details (Day 2)
- [ ] `phoneme_analysis.rank` 추가
- [ ] `phoneme_analysis.frame_count` 추가
- [ ] `phoneme_analysis.avg_mar` 추가
- [ ] `phoneme_analysis.explanation` 생성

**예상 시간**: 3-4시간
**예상 효과**: 음소별 상세 설명 UI 구현 가능

### Step 3: Geometry & Metadata (Day 3)
- [ ] `geometry_analysis.anomalous_frames` 구현
- [ ] `summary.risk_level` 추가
- [ ] `metadata` 완성 (request_id, processing_time)
- [ ] `video_info` 완성 (fps, resolution, total_frames)

**예상 시간**: 3-4시간
**예상 효과**: 완전한 XAI 응답 구조

---

## 💡 현재 강점

**잘 구현된 부분**:
1. ✅ **branch_contributions**: Visual/Geometry/Identity 기여도 (핵심!)
2. ✅ **phoneme_scores**: 14개 음소별 attention 점수
3. ✅ **temporal heatmap**: 14×5 2D array (시각화 가능)
4. ✅ **Korean summary**: 한국어 요약 및 설명
5. ✅ **MAR statistics**: 평균, 표준편차, 비정상 음소
6. ✅ **Top suspicious phonemes**: Top 3 의심 음소

**활용 가능한 시각화**:
- ✅ Branch contributions pie chart
- ✅ Phoneme attention bar chart
- ✅ Temporal heatmap
- ✅ MAR statistics display
- ✅ Detection result summary

---

## 🎯 결론

**전체 구현률**: **40.7%** (21/52 필드)

**상태 분석**:
- ✅ **핵심 XAI 기능은 구현 완료** (branch, phoneme, heatmap)
- ⚠️ **UI 친화적 필드 부족** (frame_scores, intervals, probabilities)
- ❌ **상세 설명 필드 누락** (explanation, severity, risk_level)

**권장 사항**:
1. **즉시**: Critical 3개 항목 구현 (temporal + probabilities)
2. **단기**: Phoneme 상세 정보 4개 항목
3. **장기**: Metadata 완성 및 추적성 개선

**예상 작업량**: **총 2-3일** (10-14시간)

**현재로도 XAI는 작동하지만**, TypeScript 인터페이스와 완전히 일치시키려면 추가 구현이 필요합니다.
