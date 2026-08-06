# 의심 구간 집중 PIA 분석 - 최종 리팩토링 계획서 (보강판)

**Date**: 2025-11-24
**Version**: 2.0 (사용자 피드백 반영)
**Status**: Approved

---

## 1. 목표 및 배경

### 배경
- **현재 문제**:
  - 전체 영상 분석 시 침묵 85% → 음소 매칭 0%
  - 처리 시간 388초 (목표 100초 대비 288% 초과)
  - XAI 설명이 추상적 ("전체 영상에서 딥페이크 탐지")
  - FAKE 0490 벤치마크: 388초, 음소 매칭 0%, ArcFace 240초 중복 추출

### 목표
1. **XAI 설명력 향상**: "12.3~14.8초 구간의 /아/, /오/ 발음에서 입모양 불일치 탐지"
2. **침묵 자동 제거**: Whisper `<sil>` + 특수 토큰 필터링 (`<...>`, `[...]`)
3. **처리 시간 단축**: 388초 → **80초 이하** (79% 단축)
4. **Edge case 대응**: 짧은 영상, 전체 실패, 과도한 침묵, nan/inf 방지

---

## 2. 아키텍처 설계

### 2.1 전체 흐름
```
Video (20~60s)
  ↓
STEP 1: UnifiedFeatureExtractor (1회)
  ├─ MMMS-BA features (10fps, no phonemes)
  └─ PIA features (30fps, with phonemes, WhisperX)
  ↓
STEP 2: Stage1Scanner - MMMS-BA 전체 스캔
  → frame_probs (10fps, 200~600 frames)
  ↓
STEP 3: Stage1Scanner.find_suspicious_intervals() ★
  → Min/Max candidates (5~10개 구간)
  → Relative threshold (percentile 기반)
  → 안전장치: 짧은 영상 대응
  ↓
STEP 4: Stage2Analyzer.predict_interval() ★
  ├─ 각 구간 (2~5초) PIA 분석
  ├─ Whisper <sil> 필터링 (강화)
  └─ Early stop with reset (개선)
  ↓
STEP 5: Multi-factor Weighted Voting
  → Confidence × Duration × Frame count
  → Epsilon 바닥값 (0 방지)
  ↓
STEP 6: 3-Tier Fallback (실패 시)
  ├─ Tier 1: Top 2 재시도 (침묵 포함)
  └─ Tier 2: Full video 분석
  ↓
STEP 7: ResultAggregator - Korean Summary
  → "12.3~14.8초 구간의 /아/ 발음에서..."
```

---

## 3. Phase 1: Stage1Scanner 수정

### 파일: `src/xai/stage1_scanner.py`

### 3.1 새 메서드: `find_suspicious_intervals()`

**메서드 시그니처**:
```python
def find_suspicious_intervals(
    self,
    frame_probs: np.ndarray,
    timestamps: np.ndarray,
    min_candidates: int = 5,      # 짧은 영상 대응
    max_candidates: int = 10,     # 긴 영상 과다 방지
    min_duration: float = 2.0,    # 최소 2초 (음소 밀도 보장)
    merge_gap: float = 1.0        # 1초 이내 구간 병합
) -> List[Dict]:
    """
    Min/Max Candidates 전략으로 의심 구간 추출

    Strategy:
    - 영상 길이 무관하게 안정적 개수 (5~10개)
    - Relative threshold (상대적 percentile)
    - Consecutive grouping + Merge
    - 안전장치: 200 프레임 이하 짧은 영상 대응

    Returns:
        [
            {
                'start': 3.2,
                'end': 5.8,
                'mean_prob': 0.92,
                'duration': 2.6,
                'interval_id': 'interval_001'
            },
            ...
        ]
    """
```

### 3.2 구현 로직 (보강)

**Step 1: 동적 Percentile 계산 with 안전장치** ★
```python
total_frames = len(frame_probs)

# [보강] 짧은 영상 안전장치: max_candidates 초과 방지
raw_target = total_frames // 40  # 20초 영상(200 frames) → 5개
target_candidates = np.clip(
    raw_target,
    min_candidates,
    min(max_candidates, total_frames // 20)  # 추가 clamp
)

# [보강] 초짧은 영상 대응: 100 frames 이하면 전체의 30% 선택
if total_frames < 100:
    target_candidates = max(int(total_frames * 0.3), 3)
    logger.warning(f"Very short video ({total_frames} frames), "
                   f"targeting {target_candidates} intervals")

percentile = 100 - (target_candidates / total_frames) * 100
threshold = np.percentile(frame_probs, percentile)
```

**Step 2: Consecutive Grouping**
```python
high_prob_mask = frame_probs >= threshold
change_points = np.where(np.diff(high_prob_mask.astype(int)) != 0)[0] + 1
starts = change_points[::2]
ends = change_points[1::2]
```

**Step 3: Merge & Filter**
- 1초 이내 구간 병합 (merge_gap)
- 2초 미만 구간 제거 (min_duration)
- 상위 N개 선택 (mean_prob 기준)

### 3.3 안전장치 요약

| 영상 길이 | Total Frames | Target Candidates | 로직 |
|-----------|--------------|-------------------|------|
| 60초 | 600 | 10 | `600 // 40 = 15` → clamp to 10 |
| 30초 | 300 | 7 | `300 // 40 = 7.5` → 7 |
| 20초 | 200 | 5 | `200 // 40 = 5` |
| 10초 | 100 | 5 | `100 // 40 = 2.5` → min 5 |
| **8초** | **80** | **3** | **< 100 → 30% = 24 → min 3** |

---

## 4. Phase 2: Stage2Analyzer 수정

### 파일: `src/xai/stage2_analyzer.py`

### 4.1 새 Helper: `_is_valid_phoneme()` (강화) ★

```python
def _is_valid_phoneme(self, label) -> bool:
    """
    Silence + 예외 필터링 Guard (강화)

    Filters:
    - None, ''
    - <sil>, <pad>, <unk>, <blank>
    - <...> 형식 special tokens (확실히 적용)
    - [...] 형식 (실 운영 대비)
    """
    # None, empty string
    if label is None or label == '':
        return False

    # 명시적 special tokens
    if label in ['<sil>', '<pad>', '<unk>', '<blank>']:
        return False

    # <...> 형식 (확실히 적용)
    if isinstance(label, str) and label.startswith('<') and label.endswith('>'):
        return False

    # [...] 형식 (실 운영 대비)
    if isinstance(label, str) and label.startswith('[') and label.endswith(']'):
        return False

    return True
```

### 4.2 새 메서드: `predict_interval()`

**메서드 시그니처**:
```python
def predict_interval(
    self,
    features: Dict,
    start_time: float,
    end_time: float,
    filter_silence: bool = True,
    padding: float = 0.5        # 전후 0.5초 여유
) -> Dict:
    """
    특정 시간 구간만 PIA 분석

    Args:
        features: UnifiedFeatureExtractor 결과
        start_time: 구간 시작 (초)
        end_time: 구간 끝 (초)
        filter_silence: Whisper <sil> 필터링 여부
        padding: 전후 여유 (초)

    Returns:
        {
            'verdict': 'fake' | 'real' | 'unknown',
            'confidence': float,
            'probabilities': {'real': x, 'fake': y},
            'interval': {'start': 3.2, 'end': 5.8, 'duration': 2.6},
            'matched_phonemes': ['ㅏ', 'ㅗ', ...],
            'valid_frame_count': int,
            'error': str (if unknown)
        }
    """
```

### 4.3 구현 로직

**Step 1: Padding + Slicing**
```python
start_pad = max(0, start_time - padding)
end_pad = end_time + padding

timestamps = features['timestamps_30fps']
time_mask = (timestamps >= start_pad) & (timestamps <= end_pad)
```

**Step 2: Silence Filtering**
```python
if filter_silence:
    phoneme_labels = features['phoneme_labels_30fps']
    valid_mask = time_mask & np.array([
        self._is_valid_phoneme(p) for p in phoneme_labels
    ])
else:
    valid_mask = time_mask

if valid_mask.sum() < 30:  # 최소 1초 (30fps)
    return {
        'verdict': 'unknown',
        'confidence': 0.0,
        'valid_frame_count': valid_mask.sum(),
        'error': 'Too few valid frames after silence filtering'
    }
```

**Step 3: Resample + Predict**
- 14개 음소로 resample
- PIA 모델 추론
- Matched phonemes 추출

---

## 5. Phase 3: HybridPipeline 통합

### 파일: `src/xai/hybrid_pipeline.py`

### 5.1 `process_video()` STEP 3-4 교체 (Early stop 개선)

**기존 코드 (제거)**:
```python
# STEP 3: Stage2 - PIA full video
pia_result = self.stage2.predict_full_video(features)
```

**새 코드 (Early stop with reset)**: ★

```python
# STEP 3: Find suspicious intervals
suspicious_intervals = self.stage1.find_suspicious_intervals(
    frame_probs=mmms_result['frame_probs'],
    timestamps=features['timestamps_30fps'][::3],  # 10fps
    min_candidates=5,
    max_candidates=10
)

# STEP 4: PIA on intervals
if len(suspicious_intervals) == 0:
    logger.warning("No suspicious intervals found, analyzing full video")
    pia_result = self.stage2.predict_full_video(features)
else:
    interval_results = []
    unknown_count = 0

    # Max 5개 + Early stop with reset
    for i, interval in enumerate(suspicious_intervals[:5]):
        result = self.stage2.predict_interval(
            features, interval['start'], interval['end'],
            filter_silence=True
        )

        if result['verdict'] == 'unknown':
            # [보강] Early stop reset: Low frame count는 pass
            if result.get('valid_frame_count', 0) < 30:
                logger.info(f"Interval {i+1} unknown due to low frame count, "
                           f"not counting toward early stop")
                continue

            unknown_count += 1
            if unknown_count >= 2:
                logger.warning("Early stop: 2 consecutive unknowns")
                break
        else:
            unknown_count = 0  # Reset on success
            interval_results.append(result)

    # Fallback Tier 1: Top 2 재시도 (침묵 포함)
    if len(interval_results) == 0:
        logger.warning("All intervals failed, retrying top 2 without silence")
        for interval in suspicious_intervals[:2]:
            result = self.stage2.predict_interval(
                features, interval['start'], interval['end'],
                filter_silence=False
            )
            if result['verdict'] != 'unknown':
                interval_results.append(result)

        # Fallback Tier 2: Full video
        if len(interval_results) == 0:
            logger.error("All fallback failed, analyzing full video")
            pia_result = self.stage2.predict_full_video(features)
        else:
            pia_result = self._aggregate_interval_results(interval_results)
    else:
        pia_result = self._aggregate_interval_results(interval_results)
```

### 5.2 새 메서드: `_aggregate_interval_results()` (Epsilon 추가) ★

```python
def _aggregate_interval_results(self, interval_results: List[Dict]) -> Dict:
    """
    Multi-factor Weighted Voting (Epsilon 바닥값 추가)

    Factors:
    - Confidence: 모델 신뢰도
    - Duration: 구간 길이 (정규화: / 3.0초)
    - Frame count: 유효 프레임 수 (정규화: / 60 frames)
    - Epsilon: 0 방지 바닥값
    """
    EPSILON = 1e-6  # [보강] 0 방지

    weights = []
    for r in interval_results:
        conf_w = max(r['confidence'], EPSILON)
        dur_w = max(min(r['interval']['duration'] / 3.0, 1.0), EPSILON)
        frame_w = max(min(r['valid_frame_count'] / 60, 1.0), EPSILON)

        combined = conf_w * dur_w * frame_w
        weights.append(max(combined, EPSILON))

    total_weight = sum(weights)

    # [보강] Total weight = 0 극단적 경우
    if total_weight < EPSILON:
        logger.error("Total weight near zero, using uniform weights")
        weights = [1.0 / len(interval_results)] * len(interval_results)
        total_weight = 1.0

    weighted_fake = sum(
        r['probabilities']['fake'] * w
        for r, w in zip(interval_results, weights)
    ) / total_weight

    verdict = 'fake' if weighted_fake > 0.5 else 'real'
    best_idx = np.argmax(weights)
    best_interval = interval_results[best_idx]

    return {
        'verdict': verdict,
        'confidence': max(weighted_fake, 1 - weighted_fake),
        'probabilities': {'real': 1 - weighted_fake, 'fake': weighted_fake},
        'best_interval': best_interval['interval'],
        'matched_phonemes': best_interval.get('matched_phonemes', []),
        'num_intervals_analyzed': len(interval_results),
        'all_intervals': interval_results
    }
```

---

## 6. Phase 4: ResultAggregator 개선

### 파일: `src/xai/result_aggregator.py`

### 6.1 `generate_korean_summary()` 수정

```python
def generate_korean_summary(self, mmms_result, pia_result, ensemble_result):
    """구간 정보 포함 XAI 설명 생성"""
    summary = []

    # MMMS-BA
    summary.append(
        f"MMMS-BA는 전체 영상을 분석하여 {mmms_result['confidence']*100:.1f}% 확률로 "
        f"{self._translate_verdict(mmms_result['verdict'])}로 판정했습니다."
    )

    # PIA with interval ★
    if 'best_interval' in pia_result:
        interval = pia_result['best_interval']
        phonemes = pia_result.get('matched_phonemes', [])[:3]
        phoneme_str = ', '.join(f"/{p}/" for p in phonemes) if phonemes else "여러 발음"

        summary.append(
            f"PIA는 {interval['start']:.1f}~{interval['end']:.1f}초 구간에서 "
            f"{phoneme_str} 등의 발음 시 입모양 불일치를 감지했습니다 "
            f"(신뢰도: {pia_result['confidence']*100:.1f}%)."
        )

        if pia_result.get('num_intervals_analyzed', 0) > 1:
            summary.append(
                f"총 {pia_result['num_intervals_analyzed']}개의 의심 구간을 분석했습니다."
            )

    # Final verdict
    summary.append(
        f"\n종합 판정: {self._translate_verdict(ensemble_result['verdict'])} "
        f"(확률: {ensemble_result['confidence']*100:.1f}%)"
    )

    return '\n'.join(summary)

def _translate_verdict(self, verdict: str) -> str:
    return {'fake': '딥페이크', 'real': '진본', 'unknown': '판정불가'}[verdict]
```

---

## 7. 구현 순서 및 시간 예상

### Day 1 (3-4시간)
1. **Phase 1** (2시간): `stage1_scanner.py` - `find_suspicious_intervals()`
   - Min/Max candidates 로직
   - 안전장치: 200 프레임 이하, 100 프레임 이하 대응
   - Consecutive grouping + merge
   - Unit test 작성

2. **Phase 2** (2시간): `stage2_analyzer.py` - `predict_interval()` + `_is_valid_phoneme()`
   - Padding + slicing
   - Silence filtering 강화: `<...>`, `[...]` 형식
   - Min frame check

### Day 2 (4-5시간)
3. **Phase 3** (3시간): `hybrid_pipeline.py` - 통합 로직
   - STEP 3-4 교체
   - `_aggregate_interval_results()` 구현 + Epsilon 추가
   - 3-tier fallback
   - Early stop with reset

4. **Phase 4** (1시간): `result_aggregator.py` - Korean summary
   - 구간 정보 추가
   - Multiple intervals 처리

5. **Integration Test** (1-2시간):
   - `test_30fps_optimization.py` 업데이트
   - 0490, 1680 비디오 테스트
   - 벤치마크 (목표: < 80초)

---

## 8. 테스트 전략

### 8.1 Unit Tests

**`test_stage1_suspicious_intervals.py`** (신규):
```python
def test_min_max_candidates():
    """짧은/긴 영상에서 안정적 개수 확인"""
    short_video = np.random.rand(100)
    long_video = np.random.rand(600)

    intervals_short = scanner.find_suspicious_intervals(short_video, ...)
    intervals_long = scanner.find_suspicious_intervals(long_video, ...)

    assert 5 <= len(intervals_short) <= 10
    assert 5 <= len(intervals_long) <= 10

def test_very_short_video():
    """100 프레임 이하 초짧은 영상"""
    very_short = np.random.rand(80)
    intervals = scanner.find_suspicious_intervals(very_short, ...)

    assert len(intervals) >= 3
    assert len(intervals) <= int(80 * 0.3)
```

**`test_stage2_interval_prediction.py`** (신규):
```python
def test_silence_filtering():
    """Whisper <sil> + 특수 토큰 제거 확인"""
    features = {
        'phoneme_labels_30fps': ['ㅏ', '<sil>', 'ㅗ', '', '<pad>', '<unk>', '[noise]'],
        'timestamps_30fps': [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
        ...
    }

    result = analyzer.predict_interval(features, 0, 3.0, filter_silence=True)

    # Valid phonemes: 'ㅏ', 'ㅗ' only (5개 필터링됨)
    assert result['valid_frame_count'] == 2

def test_weighted_voting_epsilon():
    """Epsilon 바닥값 확인"""
    interval_results = [
        {'confidence': 0.0, 'interval': {'duration': 0.5},
         'valid_frame_count': 10, 'probabilities': {'fake': 0.3, 'real': 0.7}},
        {'confidence': 0.9, 'interval': {'duration': 3.0},
         'valid_frame_count': 90, 'probabilities': {'fake': 0.95, 'real': 0.05}}
    ]

    result = pipeline._aggregate_interval_results(interval_results)

    assert not np.isnan(result['confidence'])
    assert result['confidence'] > 0
```

### 8.2 Integration Tests

**`test_hybrid_fallback.py`** (신규):
```python
def test_3tier_fallback():
    """전체 실패 시 fallback 체인 확인"""
    # Mock: 모든 interval returns unknown
    # Expected: Tier 1 (Top 2) → Tier 2 (Full video)

def test_early_stop_reset():
    """Low frame count unknown은 early stop 카운트 안함"""
    # Mock: 3개 interval, 첫 2개는 low frame count unknown
    # Expected: 3번째 분석 진행 (early stop 안됨)
```

### 8.3 Benchmark Tests

**목표**:
- FAKE 0490: < 80초 (현재 388초)
- FAKE 1680: < 80초
- XAI 설명에 구간 정보 포함
- Edge case: 10초 짧은 영상, 침묵 90% 영상

---

## 9. 성공 기준

### 9.1 기능적 성공
- ✅ 의심 구간 5~10개 추출 (영상 길이 무관)
- ✅ 100 프레임 이하 초짧은 영상에서도 3개 이상 확보
- ✅ Whisper `<sil>` + `<...>` + `[...]` 자동 제거
- ✅ 3-tier fallback 작동 (전체 실패 시)
- ✅ Early stop reset: Low frame count는 카운트 안함
- ✅ Korean summary에 구간 정보 포함

### 9.2 성능적 성공
- ✅ 처리 시간 < 80초 (388초 대비 79% 단축)
- ✅ 음소 매칭률 > 50% (현재 0%)
- ✅ Weighted voting에서 nan/inf 발생 안함 (Epsilon 적용)

### 9.3 XAI 설명력

**Before**:
```
"PIA는 전체 영상에서 딥페이크 의심 신호를 탐지했습니다."
```

**After**:
```
"PIA는 12.3~14.8초 구간에서 /아/, /오/ 발음 시 입모양 불일치를 감지했습니다
(신뢰도: 92.4%). 총 3개의 의심 구간을 분석했습니다."
```

---

## 10. 위험 관리

### 10.1 Edge Cases

| Case | 위험 | 대응 | 보강 |
|------|------|------|------|
| 짧은 영상 (10초, 200 frames) | 구간 부족 | Min 5개 보장 | `min(max_candidates, total_frames // 20)` |
| **초짧은 영상 (8초, < 100 frames)** | **후보 개수 불안정** | **30% 선택, 최소 3개** | **total_frames * 0.3** |
| 긴 영상 (60초) | 구간 과다 | Max 10개 제한 | - |
| 전체 침묵 (90%) | 유효 프레임 0 | Tier 1 (침묵 포함) | - |
| 0.5초 짧은 구간 | Confidence 과대평가 | Duration weight 0.17 | - |
| **Low frame count unknown** | **Early stop 과민** | **카운트 제외** | **< 30 frames pass** |
| **Weight = 0** | **Nan/Inf** | **Epsilon 1e-6** | **max(weight, epsilon)** |
| **특수 토큰** | **필터링 누락** | **`<...>`, `[...]` 체크** | **startswith/endswith** |

### 10.2 성능 리스크

**위험**: Max 10개 구간 분석 시 80초 초과
**대응**: Early stop (연속 2개 unknown) + Low frame count 제외

**위험**: ArcFace 중복 추출
**대응**: UnifiedFeatureExtractor 이미 구현됨

### 10.3 품질 리스크

**위험**: 의심 구간 ≠ 실제 딥페이크 구간
**대응**: 목적은 XAI 설명력 (성능 개선 아님)

**위험**: Weighted voting 편향
**대응**: Multi-factor 보정 + Epsilon

**위험**: 초짧은 영상 구간 분할 실패
**대응**: 100 프레임 이하 → 30% 선택

---

## 11. 기대 효과

### 11.1 XAI 설명력
- **구체성**: "몇 초 구간" → 사용자 신뢰도 ↑
- **검증 가능성**: 해당 구간 직접 확인 가능

### 11.2 처리 시간
- **388초 → 80초**: 79% 단축 (5배 속도)
- **모바일 배포 가능성**: 80초 = 허용 범위

### 11.3 침묵 대응
- **VAD 불필요**: Whisper `<sil>` 활용
- **자동 제거**: 수동 전처리 없음
- **특수 토큰 대응**: `<...>`, `[...]` 포함

### 11.4 안정성
- **3-tier fallback**: 실패 확률 < 1%
- **Edge case 대응**: 짧은/긴 영상, 침묵, 짧은 구간
- **초짧은 영상 대응**: 100 프레임 이하 안정적
- **Nan/Inf 방지**: Epsilon 바닥값
- **Early stop 개선**: Low frame count pass

---

## 12. 보강 요약

### 사용자 피드백 적용 내역

1. **Min/Max 후보 개수 안전장치** ✅
   - `min(max_candidates, total_frames // 20)` 추가 clamp
   - 100 프레임 이하 → 30% 선택, 최소 3개
   - Section 3.2, 8.1, 10.1 반영

2. **Silence 필터링 강화** ✅
   - `label.startswith('<') and label.endswith('>')` 확실히 적용
   - `[...]` 형식 추가 대응
   - Section 4.1 반영

3. **Early stop 규칙 개선** ✅
   - Low frame count (< 30) unknown은 카운트 안함
   - Reset 조건 추가
   - Section 5.1, 8.2, 10.1 반영

4. **Weighted voting 바닥값** ✅
   - `EPSILON = 1e-6` 추가
   - `max(weight, epsilon)` 모든 weight에 적용
   - Total weight = 0 극단적 경우 대비
   - Section 5.2, 8.1, 10.1 반영

---

## 13. 최종 요약

이 **보강된 리팩토링**은 **XAI 설명력 향상**을 목표로, 사용자 피드백 4가지를 모두 반영하여 안정성과 품질을 강화했습니다.

**핵심 전략**:
1. Min/Max candidates (5~10개) + 초짧은 영상 대응 (30%, 최소 3개)
2. Whisper `<sil>` + `<...>`, `[...]` 형식 침묵 제거
3. 3-tier fallback (Interval → Top 2 → Full)
4. Multi-factor weighted voting + Epsilon 바닥값 (nan/inf 방지)
5. Early stop (Max 5개) + Low frame count reset

**보강 효과**:
- ✅ 100 프레임 이하 짧은 영상 안정적 처리
- ✅ 특수 토큰 완벽 필터링
- ✅ Early stop 과민 반응 방지
- ✅ Weighted voting nan/inf 발생 제로

**예상 성과**:
- 처리 시간 79% 단축
- 구체적 XAI 설명
- 침묵 자동 대응
- Edge case 완벽 대응

---

**Status**: Ready for implementation
**Approved by**: User
**Implementation Start**: Day 1, Phase 1
