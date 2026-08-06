# Wav2Vec2-Korean + MediaPipe Blendshape 불일치 탐지 구현 계획

**날짜**: 2025-11-04
**목표**: MMMS-BA 없이 Wav2Vec2-Korean 음소 타임스탬프 + MediaPipe Blendshape만으로 딥페이크의 음성-입모양 불일치 구간 탐지

---

## 개요

**핵심 아이디어**:
- Real 영상에서 각 한국어 음소별 "정상 입모양(blendshape) 패턴" 수집
- 테스트 영상의 음소-blendshape를 정상 패턴과 비교
- 불일치 구간 식별 → Fake 판정 및 한국어 설명 생성

**장점**:
- ✅ 딥러닝 모델 불필요 (통계 기반)
- ✅ GPU 불필요 (경량 추론)
- ✅ 높은 설명 가능성 (XAI)
- ✅ 한국어 특화 (명확한 음소-viseme 대응)

**단점**:
- ❌ Voice-swap 딥페이크 탐지 불가 (음성 자체가 가짜)
- ❌ Perfect lip-sync 딥페이크 탐지 어려움
- ❌ Baseline 데이터 구축 필요 (최초 1회)

---

## 현재 구현된 컴포넌트

### 1. Wav2Vec2-Korean 음소 타임스탬프 추출 ✅

**파일**: `mobile_deepfake_detector/src/utils/wav2vec2_korean_phoneme_aligner.py`

**기능**:
```python
phoneme_data = aligner.align(video_path)
# 출력:
{
    'phonemes': ['ㅎ', 'ㅏ', 'ㄴ', 'ㄱ', 'ㅜ', 'ㄱ'],
    'intervals': [(0.12, 0.24), (0.24, 0.36), ...],  # 각 음소의 (시작, 끝) 초
    'vad_segments': [(0.0, 2.5), ...],
    'phoneme_confidence': 0.87
}
```

**특징**:
- 모델: `slplab/wav2vec2-xls-r-300m_phone-mfa_korean` (Hugging Face)
- 정밀도: 밀리초 단위 타임스탬프
- VAD 통합: Silero VAD로 음성/침묵 구간 자동 분리

---

### 2. MediaPipe Blendshape 추출 ✅

**파일**: `mobile_deepfake_detector/src/utils/blendshape_extractor.py`

**기능**:
```python
extractor = BlendshapeExtractor(model_path='face_landmarker.task')
mouth_blendshapes = extractor.extract_mouth_only(frames, fps=30)
# 출력: (T, 23) - 프레임별 입 관련 blendshape 23개
```

**입 관련 Blendshape 23개**:
- `jawOpen` ⭐ - 턱 벌림 (모음 'ㅏ', 'ㅐ' 등)
- `mouthClose` ⭐ - 입 다물기 ('ㅁ', 'ㅂ', 'ㅃ', 'ㅍ')
- `mouthPucker` ⭐ - 입술 모으기 ('ㅗ', 'ㅜ' 원순모음)
- `mouthStretch` ⭐ - 입 옆으로 늘리기 ('ㅣ')
- `mouthFunnel`, `mouthSmileLeft/Right`, `mouthFrownLeft/Right` 등

**특징**:
- 52개 ARKit 호환 blendshape (입 관련 23개 사용)
- 값 범위: 0.0 (비활성) ~ 1.0 (완전 활성)
- 5-frame 이동평균 smoothing 적용

---

### 3. 한국어 음소별 기대 입모양 (MAR만 있음) ⚠️

**파일**: `mobile_deepfake_detector/src/utils/phoneme_classifier.py`

**현재 상태**: MAR(Mouth Aspect Ratio) 기준만 정의됨

```python
# 예시
LABIAL_PHONEMES = {
    'phonemes': ['ㅁ', 'ㅂ', 'ㅃ', 'ㅍ'],
    'expected_mar_range': (0.10, 0.30),  # 낮음 = 입 닫힘
}

OPEN_VOWELS = {
    'phonemes': ['ㅏ', 'ㅐ', 'ㅑ', 'ㅒ'],
    'expected_mar_range': (0.60, 0.90),  # 높음 = 입 크게 벌림
}
```

**문제**: Blendshape 기준 범위가 없음!

**필요**: 각 음소별 **기대 blendshape 패턴**
```python
# 구현 필요
LABIAL_PHONEMES_BLENDSHAPE = {
    'phonemes': ['ㅁ', 'ㅂ', 'ㅃ', 'ㅍ'],
    'expected_blendshapes': {
        'jawOpen': (0.05, 0.25),
        'mouthClose': (0.70, 0.95),
    }
}
```

---

## Phase 1: Real 영상에서 음소별 Blendshape Baseline 수집

### 목표
682개 Real 학습 영상에서 각 한국어 음소별 정상 blendshape 분포 수집

### 생성 파일
`mobile_deepfake_detector/collect_korean_blendshape_baseline.py`

### 주요 로직

```python
"""
Real 영상에서 음소별 Blendshape Baseline 수집
"""

def collect_from_single_video(video_path, phoneme_aligner, blendshape_extractor):
    """
    단일 영상에서 음소-blendshape 쌍 수집

    Returns:
        phoneme_blendshapes: Dict[str, List[np.ndarray]]
    """
    # 1. 음소 추출
    phoneme_data = phoneme_aligner.align(video_path)

    # 2. Blendshape 추출
    frames, fps = load_frames_from_video(video_path)
    mouth_blendshapes = blendshape_extractor.extract_mouth_only(frames, fps)

    # 3. 음소별 매칭
    phoneme_blendshapes = defaultdict(list)

    for phoneme, (start_time, end_time) in zip(phoneme_data['phonemes'], phoneme_data['intervals']):
        start_frame = int(start_time * fps)
        end_frame = int(end_time * fps)

        blendshape_segment = mouth_blendshapes[start_frame:end_frame]
        phoneme_blendshapes[phoneme].append(blendshape_segment)

    return phoneme_blendshapes


def compute_statistics(blendshape_arrays):
    """
    통계량 계산: mean, std, percentiles
    """
    all_values = np.concatenate(blendshape_arrays, axis=0)  # (Total_T, 23)

    stats = {}
    for i, name in enumerate(BLENDSHAPE_NAMES):
        values = all_values[:, i]
        stats[name] = {
            'mean': float(np.mean(values)),
            'std': float(np.std(values)),
            'percentile_10': float(np.percentile(values, 10)),
            'percentile_90': float(np.percentile(values, 90)),
            'sample_count': int(len(values))
        }

    return stats


def main():
    # Real 영상 로드
    real_videos = [item for item in train_index if item['label'] == 0]

    # 음소별 blendshape 수집
    phoneme_data = defaultdict(list)

    for video_item in tqdm(real_videos):
        result = collect_from_single_video(video_item['video_path'], ...)
        for phoneme, blendshape_list in result.items():
            phoneme_data[phoneme].extend(blendshape_list)

    # 통계 계산 및 저장
    baseline = {}
    for phoneme, blendshape_arrays in phoneme_data.items():
        baseline[phoneme] = compute_statistics(blendshape_arrays)

    with open('phoneme_blendshape_baseline.json', 'w') as f:
        json.dump(baseline, f, ensure_ascii=False, indent=2)
```

### 출력 파일 형식

`mobile_deepfake_detector/phoneme_blendshape_baseline.json`

```json
{
  "ㅏ": {
    "jawOpen": {
      "mean": 0.752,
      "std": 0.124,
      "percentile_10": 0.601,
      "percentile_90": 0.873,
      "sample_count": 4523
    },
    "mouthStretchLeft": {
      "mean": 0.645,
      "std": 0.156,
      "percentile_10": 0.512,
      "percentile_90": 0.789,
      "sample_count": 4523
    },
    ...
  },
  "ㅁ": {
    "jawOpen": {
      "mean": 0.182,
      "std": 0.091,
      "percentile_10": 0.087,
      "percentile_90": 0.294,
      "sample_count": 3241
    },
    "mouthClose": {
      "mean": 0.824,
      "std": 0.112,
      "percentile_10": 0.712,
      "percentile_90": 0.934,
      "sample_count": 3241
    },
    ...
  }
}
```

### 예상 실행 시간
- 682개 영상 × ~15초/영상 = **약 2.5-4시간**
- 병렬 처리 시 단축 가능

---

## Phase 2: 음소-Blendshape 매칭 클래스 구현

### 목표
Baseline과 실제 blendshape를 비교하여 일치/불일치 판단

### 생성 파일
`mobile_deepfake_detector/src/utils/phoneme_blendshape_matcher.py`

### 주요 로직

```python
class PhonemeBlendshapeMatcher:
    """
    음소와 blendshape 매칭
    """

    # 음소 카테고리별 핵심 blendshape
    KEY_BLENDSHAPES = {
        'LABIAL': ['jawOpen', 'mouthClose'],  # ㅁ, ㅂ, ㅃ, ㅍ
        'OPEN_VOWEL': ['jawOpen', 'mouthStretchLeft', 'mouthStretchRight'],  # ㅏ, ㅐ
        'ROUNDED_VOWEL': ['jawOpen', 'mouthPucker', 'mouthFunnel'],  # ㅗ, ㅜ
        'CLOSE_VOWEL': ['jawOpen', 'mouthStretchLeft'],  # ㅣ
    }

    def __init__(self, baseline_path):
        with open(baseline_path, 'r') as f:
            self.baseline = json.load(f)

    def match_phoneme(self, phoneme, blendshape_values, threshold_percentile=10.0):
        """
        음소-blendshape 매칭

        Args:
            phoneme: 한국어 음소 (예: 'ㅏ')
            blendshape_values: (T, 23) 배열
            threshold_percentile: 10 = 10th~90th percentile 사용

        Returns:
            (is_match, confidence, details)
        """
        if phoneme not in self.baseline:
            return False, 0.0, {'reason': 'unknown_phoneme'}

        baseline = self.baseline[phoneme]
        key_blendshapes = self._get_key_blendshapes(phoneme)

        # 프레임별 매칭 확인
        frame_matches = []

        for frame in blendshape_values:
            blendshape_checks = []

            for bs_name in key_blendshapes:
                actual = frame[BLENDSHAPE_NAMES.index(bs_name)]
                expected_min = baseline[bs_name]['percentile_10']
                expected_max = baseline[bs_name]['percentile_90']

                is_within_range = expected_min <= actual <= expected_max
                blendshape_checks.append(is_within_range)

            # 프레임 매칭: 60% 이상의 blendshape가 범위 내
            frame_match_ratio = sum(blendshape_checks) / len(blendshape_checks)
            frame_matches.append(frame_match_ratio >= 0.6)

        # 전체 매칭: 60% 이상의 프레임이 매칭
        confidence = sum(frame_matches) / len(frame_matches)
        is_match = confidence >= 0.6

        return is_match, confidence, {...}

    def match_video(self, phonemes, intervals, blendshapes, fps=30):
        """
        영상 전체 매칭
        """
        mismatch_segments = []

        for phoneme, (start_time, end_time) in zip(phonemes, intervals):
            start_frame = int(start_time * fps)
            end_frame = int(end_time * fps)

            blendshape_segment = blendshapes[start_frame:end_frame]
            is_match, confidence, details = self.match_phoneme(phoneme, blendshape_segment)

            if not is_match:
                mismatch_segments.append({
                    'phoneme': phoneme,
                    'start_time': start_time,
                    'end_time': end_time,
                    'confidence': confidence,
                })

        return {
            'total_phonemes': len(phonemes),
            'mismatch_segments': mismatch_segments,
            'overall_confidence': ...
        }
```

### 핵심 로직

1. **음소 카테고리 판별**
   - 입술음 (ㅁ, ㅂ, ㅃ, ㅍ) → `jawOpen`, `mouthClose` 체크
   - 개방모음 (ㅏ, ㅐ) → `jawOpen`, `mouthStretch` 체크
   - 원순모음 (ㅗ, ㅜ) → `jawOpen`, `mouthPucker` 체크

2. **범위 체크**
   - Baseline 10th~90th percentile을 정상 범위로 사용
   - 각 blendshape가 범위 내 → 매칭

3. **다수결 원칙**
   - 프레임별: 60% 이상 blendshape 매칭 → 프레임 매칭
   - 전체: 60% 이상 프레임 매칭 → 음소 매칭

---

## Phase 3: 불일치 구간 탐지 스크립트

### 목표
임의의 영상에서 불일치 구간 탐지 및 한국어 보고서 생성

### 생성 파일
`mobile_deepfake_detector/detect_phoneme_blendshape_mismatch.py`

### 주요 로직

```python
def detect_mismatch(video_path, output_dir):
    """
    영상에서 음소-blendshape 불일치 탐지
    """
    # 1. 음소 추출
    phoneme_data = phoneme_aligner.align(video_path)

    # 2. Blendshape 추출
    frames, fps = load_frames_from_video(video_path)
    mouth_blendshapes = blendshape_extractor.extract_mouth_only(frames, fps)

    # 3. 매칭
    results = matcher.match_video(
        phoneme_data['phonemes'],
        phoneme_data['intervals'],
        mouth_blendshapes,
        fps
    )

    # 4. 판정
    mismatch_ratio = len(results['mismatch_segments']) / results['total_phonemes']

    if mismatch_ratio > 0.3:  # 30% 초과 불일치
        verdict = "Fake"
    else:
        verdict = "Real"

    # 5. 한국어 보고서 생성
    save_korean_report(results, output_dir)

    return verdict, results
```

### 한국어 보고서 형식

```
============================================================
음소-입모양 불일치 탐지 보고서
============================================================

비디오: fake_video_001.mp4
판정: Fake
전체 신뢰도: 58.3%
불일치 구간: 34 / 87 (39.1%)

------------------------------------------------------------
의심스러운 구간 상세 분석
------------------------------------------------------------

[구간 1]
시간: 0.24초 - 0.36초
음소: 'ㅏ'
매칭 신뢰도: 32.5%
→ 음소 'ㅏ'에 맞지 않는 입모양이 감지되었습니다.

[구간 2]
시간: 0.52초 - 0.68초
음소: 'ㅜ'
매칭 신뢰도: 41.2%
→ 음소 'ㅜ'에 맞지 않는 입모양이 감지되었습니다.

...
```

---

## Phase 4: 테스트 스크립트

### 목표
테스트 데이터셋에서 정확도 측정

### 생성 파일
`mobile_deepfake_detector/tests/test_phoneme_blendshape_detection.py`

### 테스트 시나리오

```python
def main():
    # 테스트 데이터 로드
    real_videos = [item for item in test_index if item['label'] == 0][:5]
    fake_videos = [item for item in test_index if item['label'] == 1][:5]

    # Real 영상 테스트
    real_results = []
    for video in real_videos:
        result = detect_mismatch(video['video_path'])
        real_results.append(result)

    # Fake 영상 테스트
    fake_results = []
    for video in fake_videos:
        result = detect_mismatch(video['video_path'])
        fake_results.append(result)

    # 정확도 계산
    real_correct = sum(1 for r in real_results if r['verdict'] == 'Real')
    fake_correct = sum(1 for r in fake_results if r['verdict'] == 'Fake')

    total_accuracy = (real_correct + fake_correct) / (len(real_results) + len(fake_results))

    print(f"Real 정확도: {real_correct}/{len(real_results)}")
    print(f"Fake 정확도: {fake_correct}/{len(fake_results)}")
    print(f"전체 정확도: {total_accuracy:.1%}")
```

### 예상 결과

```
============================================================
음소-Blendshape 탐지 시스템 테스트
============================================================

📊 테스트 데이터셋: 총 147개 영상
   테스트할 Real 영상: 5개
   테스트할 Fake 영상: 5개

============================================================
REAL 영상 테스트
============================================================
[진행 상황 출력...]

============================================================
FAKE 영상 테스트
============================================================
[진행 상황 출력...]

============================================================
📈 결과 요약
============================================================

✅ Real 영상:
   올바른 판정: 4 / 5
   정확도: 80.0%
   평균 신뢰도: 82.5%

⚠️  Fake 영상:
   올바른 판정: 4 / 5
   정확도: 80.0%
   평균 신뢰도: 61.3%

📊 전체:
   올바른 판정: 8 / 10
   전체 정확도: 80.0%

📍 불일치 구간 통계:
   Real 영상 평균 불일치 구간: 8.2개
   Fake 영상 평균 불일치 구간: 28.6개
```

---

## 구현 체크리스트

### Phase 1: Baseline 수집 ⏳
- [ ] `collect_korean_blendshape_baseline.py` 작성
- [ ] 682개 Real 영상에서 실행 (2-4시간)
- [ ] `phoneme_blendshape_baseline.json` 생성
- [ ] 주요 음소 baseline 통계 검증

### Phase 2: Matcher 구현 📝
- [ ] `src/utils/phoneme_blendshape_matcher.py` 작성
- [ ] `match_phoneme()` 메서드 구현
- [ ] `match_video()` 메서드 구현
- [ ] 음소 카테고리별 핵심 blendshape 정의

### Phase 3: 탐지 스크립트 🔍
- [ ] `detect_phoneme_blendshape_mismatch.py` 작성
- [ ] 음소 + blendshape 추출 통합
- [ ] 한국어 보고서 생성
- [ ] 판정 로직 구현

### Phase 4: 테스트 🧪
- [ ] `tests/test_phoneme_blendshape_detection.py` 작성
- [ ] Real/Fake 각 5개 영상 테스트
- [ ] 정확도 측정 및 분석
- [ ] 실패 케이스 분석

---

## 예상 성능

### 정확도 (Face-swap 딥페이크 기준)
- **예상**: 70-80%
- **근거**: 한국어의 명확한 음소-viseme 대응, MediaPipe의 높은 blendshape 정확도

### 처리 속도
- **Baseline 수집**: 682개 영상 → 2-4시간 (최초 1회만)
- **단일 영상 추론**: 2-3초 (GPU 불필요)

### 강점
- ✅ 경량 (딥러닝 모델 불필요)
- ✅ 높은 설명 가능성 (음소별 불일치 구간 명시)
- ✅ 한국어 특화 (입모양 변화 뚜렷)

### 약점
- ❌ Voice-swap 딥페이크 탐지 불가
- ❌ Perfect lip-sync 딥페이크 탐지 어려움
- ❌ 자연스러운 발음 변이에 민감 (False Positive 가능)

---

## 활용 방안

### 1. 독립 탐지 시스템
```
Video → Wav2Vec2 + Blendshape → 판정 (Real/Fake)
```

### 2. MMMS-BA 사전 필터
```
Video → Phoneme-Blendshape 체크
  ↓ (의심 구간 발견)
MMMS-BA Tri-modal 분석
  ↓
최종 판정
```

### 3. XAI 설명 생성기
```
MMMS-BA 탐지 결과 + Phoneme-Blendshape 불일치 구간
  ↓
"0:24-0:36초: 음소 'ㅏ' 발음인데 입이 거의 닫혀있음"
```

---

## 한계 및 개선 방향

### 현재 한계
1. **Voice-swap 탐지 불가**: 음성 자체가 TTS로 생성된 경우
2. **Perfect lip-sync 탐지 어려움**: 고품질 face-swap + lip-sync
3. **사람별 발음 변이**: 같은 음소도 사람마다 입모양 약간 다름

### 개선 방향
1. **Adaptive Threshold**: 사람별로 baseline 동적 조정
2. **Temporal Dynamics 활용**: Delta/Delta² 특징 추가 (DynamicFeatureExtractor)
3. **Ensemble**: MAR-based detection과 결합
4. **MMMS-BA 통합**: Attention 기반 탐지와 complementary 사용

---

## 실행 순서

### 1단계: Baseline 수집 (최초 1회)
```bash
cd mobile_deepfake_detector
python collect_korean_blendshape_baseline.py
# 예상 시간: 2-4시간
```

### 2단계: 단일 영상 테스트
```bash
python detect_phoneme_blendshape_mismatch.py
# 입력: 비디오 경로
# 출력: 판정 + 한국어 보고서
```

### 3단계: 테스트 세트 평가
```bash
python tests/test_phoneme_blendshape_detection.py
# 출력: 정확도 측정 결과
```

---

## 참고 자료

### 관련 논문
1. **Wav2Vec2**: "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations" (Baevski et al., 2020)
2. **MediaPipe**: "MediaPipe Face Mesh" (Google, 2020)
3. **Phoneme-Viseme Mapping**: "Audio-Visual Speech Recognition Using Deep Learning" (Petridis et al., 2018)

### 기존 구현
- `wav2vec2_korean_phoneme_aligner.py`: Wav2Vec2 + VAD 기반 음소 추출
- `blendshape_extractor.py`: MediaPipe Face Landmarker 기반 blendshape 추출
- `phoneme_classifier.py`: 한국어 음소 카테고리 정의 (MAR 기준)
- `phoneme_mar_matcher.py`: 음소-MAR 매칭 로직 (재사용 가능)

---

## 결론

Wav2Vec2-Korean 음소 타임스탬프 + MediaPipe Blendshape 조합으로 **딥러닝 모델 없이** 딥페이크의 음성-입모양 불일치 탐지가 가능합니다.

**핵심 강점**:
- 경량, 빠름, 설명 가능
- 한국어 특화 (명확한 음소-viseme 대응)
- GPU 불필요

**활용 시나리오**:
1. 독립 탐지 시스템 (경량 배포)
2. MMMS-BA 사전 필터 (계산 비용 절감)
3. XAI 설명 생성기 (사용자 신뢰도 향상)

**다음 단계**: Phase 1 Baseline 수집 스크립트 작성 및 실행
