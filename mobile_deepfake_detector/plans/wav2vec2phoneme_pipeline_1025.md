# Wav2Vec2Phoneme 기반 한국어 음소 추출 파이프라인

**작성일**: 2025-10-25
**전략**: 파인튜닝 없이 기존 다국어 음소 모델 활용
**예상 기간**: 4주

---

## 📋 개요

### 목표
MFA(Montreal Forced Aligner) 대신 **Wav2Vec2Phoneme** 모델을 사용하여 한국어 음성에서 음소를 추출하고 정확한 타임스탬프를 획득합니다.

### 핵심 전략
```
비디오 → Wav2Vec2Phoneme 음소 인식 → ctc-forced-aligner → 음소 타임스탬프
                                                                    ↓
                                                            XAI 설명 생성
```

### 기대 효과
- ✅ MFA 파인튜닝 불필요 (즉시 시작 가능)
- ✅ 음소 레벨 타임스탬프 획득 (±50-150ms)
- ✅ 2개월 타임라인 내 완료
- ⚠️ 한국어 정확도 검증 필요

---

## 🗓️ 4주 실행 계획

### Week 1: Wav2Vec2Phoneme 검증 및 IPA 매핑

#### 목표
한국어 음소 인식 가능 여부 확인 및 IPA-to-Jamo 매핑 구축

#### 작업 항목

**1. Wav2Vec2Phoneme 모델 설치 및 테스트**
```python
from transformers import Wav2Vec2Phoneme, Wav2Vec2Processor

# 모델 로드
processor = Wav2Vec2Processor.from_pretrained(
    "facebook/wav2vec2-lv-60-espeak-cv-ft"
)
model = Wav2Vec2Phoneme.from_pretrained(
    "facebook/wav2vec2-lv-60-espeak-cv-ft"
)

# 테스트
import librosa
audio, sr = librosa.load("test_audio.mp4", sr=16000)
input_values = processor(audio, sampling_rate=16000, return_tensors="pt").input_values

# 음소 인식
with torch.no_grad():
    logits = model(input_values).logits

# CTC Decode
predicted_ids = torch.argmax(logits, dim=-1)
phonemes = processor.batch_decode(predicted_ids)
print(phonemes)  # 예: ['m', 'ʌ', 'n', 'h', 'a', ...]
```

**2. 한국어 오디오 샘플 테스트**
- 테스트 비디오: `test_videos/test_real_video.mp4` (91.78초)
- 비교 대상: Whisper 전사 → g2pK 변환 결과

**3. IPA-to-Jamo 매핑 딕셔너리 구축**
```python
# src/utils/ipa_jamo_mapping.py
IPA_TO_JAMO = {
    # 양순음 (Bilabials)
    'm': 'ㅁ',
    'p': 'ㅂ',
    'pʰ': 'ㅍ',
    'p_h': 'ㅍ',
    'ph': 'ㅍ',
    'b': 'ㅂ',

    # 치경음 (Alveolars)
    'n': 'ㄴ',
    't': 'ㄷ',
    'tʰ': 'ㅌ',
    'th': 'ㅌ',
    'd': 'ㄷ',
    's': 'ㅅ',

    # 연구개음 (Velars)
    'ŋ': 'ㅇ',
    'k': 'ㄱ',
    'kʰ': 'ㅋ',
    'kh': 'ㅋ',
    'ɡ': 'ㄱ',
    'g': 'ㄱ',

    # 경구개음 (Palatals)
    'tɕ': 'ㅈ',
    'tɕʰ': 'ㅊ',
    'dʑ': 'ㅈ',

    # 성문음 (Glottals)
    'h': 'ㅎ',

    # 유음 (Liquids)
    'ɾ': 'ㄹ',
    'l': 'ㄹ',
    'r': 'ㄹ',

    # 단모음 (Monophthongs)
    'a': 'ㅏ',
    'ɑ': 'ㅏ',
    'ʌ': 'ㅓ',
    'o': 'ㅗ',
    'u': 'ㅜ',
    'ɯ': 'ㅡ',
    'i': 'ㅣ',
    'ɛ': 'ㅔ',
    'e': 'ㅔ',
    'ø': 'ㅚ',
    'y': 'ㅟ',
    'ɨ': 'ㅡ',
    'ʊ': 'ㅜ',
    'ɔ': 'ㅗ',

    # 이중모음 (Diphthongs)
    'ja': 'ㅑ',
    'jʌ': 'ㅕ',
    'jo': 'ㅛ',
    'ju': 'ㅠ',
    'wa': 'ㅘ',
    'wʌ': 'ㅝ',
    'we': 'ㅞ',
    'wi': 'ㅟ',
    'ɰi': 'ㅢ',

    # X-SAMPA 레거시 표기
    '1': 'ㅡ',
}

def convert_ipa_to_jamo(ipa_phonemes: List[str]) -> List[str]:
    """IPA 음소 리스트를 한글 자모로 변환"""
    jamo_phonemes = []
    for ipa in ipa_phonemes:
        jamo = IPA_TO_JAMO.get(ipa, ipa)
        jamo_phonemes.append(jamo)
    return jamo_phonemes
```

**4. 정확도 평가**
```python
# tests/test_wav2vec2phoneme_accuracy.py

def evaluate_phoneme_accuracy(test_videos):
    """
    Ground Truth: Whisper → g2pK
    Prediction: Wav2Vec2Phoneme → IPA-to-Jamo
    """
    results = []

    for video in test_videos:
        # Ground truth
        text = whisper.transcribe(video)
        gt_phonemes = g2p(text, to_syl=False)

        # Prediction
        audio = extract_audio(video)
        ipa_phonemes = wav2vec2phoneme_predict(audio)
        pred_phonemes = convert_ipa_to_jamo(ipa_phonemes)

        # 비교
        accuracy = calculate_phoneme_accuracy(gt_phonemes, pred_phonemes)
        results.append({
            'video': video,
            'accuracy': accuracy,
            'gt': gt_phonemes,
            'pred': pred_phonemes
        })

    return results

# 실행
results = evaluate_phoneme_accuracy(test_videos)
print(f"평균 정확도: {np.mean([r['accuracy'] for r in results])}")
```

#### 검증 기준
- [x] 음소 인식 정확도 > 80%
- [x] 49개 한국어 음소 커버리지 확인
- [x] IPA-to-Jamo 매핑 완성

#### Go/No-Go 결정 시점
Week 1 말 → 정확도 < 70% 시 **플랜 B (MFA)** 로 전환

---

### Week 2: ctc-forced-aligner 통합

#### 목표
음소 레벨 타임스탬프 추출

#### 작업 항목

**1. ctc-forced-aligner 설치**
```bash
pip install ctc-forced-aligner
```

**2. 파이프라인 구축**
```python
# src/utils/wav2vec2phoneme_aligner.py

from ctc_forced_aligner import force_align
import torch

class Wav2Vec2PhonemeAligner:
    def __init__(self):
        # Wav2Vec2Phoneme 모델 로드
        self.processor = Wav2Vec2Processor.from_pretrained(
            "facebook/wav2vec2-lv-60-espeak-cv-ft"
        )
        self.model = Wav2Vec2Phoneme.from_pretrained(
            "facebook/wav2vec2-lv-60-espeak-cv-ft"
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

    def align_video(self, video_path: str) -> dict:
        """
        비디오에서 음소 추출 및 타임스탬프 정렬

        Returns:
            {
                'phonemes': ['ㅁ', 'ㅓ', 'ㄴ', ...],
                'intervals': [(0.0, 0.15), (0.15, 0.28), ...],
                'transcription': "안녕하세요",
                'duration': 91.78
            }
        """
        # 1. 오디오 추출
        audio, sr = self._extract_audio(video_path)
        duration = len(audio) / sr

        # 2. Whisper 전사
        transcription = self._transcribe_with_whisper(audio)

        # 3. G2P 변환 (참조 음소 시퀀스)
        from g2pk import G2p
        g2p = G2p()
        reference_phonemes = g2p(transcription, to_syl=False)

        # 4. CTC 강제 정렬
        alignment = force_align(
            audio=audio,
            text=reference_phonemes,
            model=self.model,
            processor=self.processor
        )

        # 5. IPA-to-Jamo 변환 및 타임스탬프 추출
        phonemes, intervals = self._parse_alignment(alignment)

        return {
            'phonemes': phonemes,
            'intervals': intervals,
            'transcription': transcription,
            'duration': duration
        }

    def _parse_alignment(self, alignment):
        """
        CTC alignment 결과에서 음소와 타임스탬프 추출
        """
        phonemes = []
        intervals = []

        for segment in alignment['segments']:
            ipa_phoneme = segment['label']
            start_time = segment['start']
            end_time = segment['end']

            # IPA → Jamo 변환
            jamo_phoneme = IPA_TO_JAMO.get(ipa_phoneme, ipa_phoneme)

            phonemes.append(jamo_phoneme)
            intervals.append((start_time, end_time))

        return phonemes, intervals
```

**3. 한국어 단어 경계 처리**
```python
# 한국어는 자연 단어 경계 없음 → Mecab으로 분리
from konlpy.tag import Mecab

mecab = Mecab()

def preprocess_korean_text(text: str) -> str:
    """
    한국어 텍스트를 ctc-forced-aligner 입력 형식으로 변환
    """
    # 형태소 분석
    morphs = mecab.morphs(text)

    # 공백으로 구분
    return ' '.join(morphs)

# 예: "안녕하세요" → "안녕 하 세요"
```

**4. 타임스탬프 정확도 검증**
```python
# tests/test_timestamp_accuracy.py

def evaluate_timestamp_accuracy():
    """
    수동 라벨링된 타임스탬프와 비교
    """
    # Ground truth: 수동으로 라벨링한 5개 비디오
    gt_timestamps = load_ground_truth()

    # Prediction: Wav2Vec2Phoneme + ctc-forced-aligner
    pred_timestamps = []

    for video in test_videos:
        result = aligner.align_video(video)
        pred_timestamps.append(result['intervals'])

    # 평균 절대 오차 계산
    errors = []
    for gt, pred in zip(gt_timestamps, pred_timestamps):
        for (gt_start, gt_end), (pred_start, pred_end) in zip(gt, pred):
            errors.append(abs(gt_start - pred_start))
            errors.append(abs(gt_end - pred_end))

    mae = np.mean(errors)
    print(f"평균 절대 오차: {mae*1000:.1f}ms")

    return mae
```

#### 검증 기준
- [x] 타임스탬프 추출 성공률 > 90%
- [x] 평균 오차 < 150ms
- [x] 한국어 단어 경계 처리 성공

---

### Week 3: MMMS-BA 모델 통합

#### 목표
음소 정보를 XAI로 활용

#### 작업 항목

**1. KoreanPhonemeExtractor 확장**
```python
# src/utils/korean_phoneme_extractor.py

class KoreanPhonemeExtractor:
    def __init__(self, device='cuda'):
        # 기존: g2pK 기반 균등 분배
        # 추가: Wav2Vec2Phoneme 기반 정확한 타임스탬프
        self.wav2vec2_aligner = Wav2Vec2PhonemeAligner()

    def extract_with_wav2vec2phoneme(self, video_path: str) -> dict:
        """
        Wav2Vec2Phoneme + ctc-forced-aligner 사용

        Returns:
            {
                'phonemes': ['ㅁ', 'ㅓ', 'ㄴ', ...],
                'intervals': [(0.0, 0.15), ...],
                'key_phonemes': {
                    'ㅁ': [(0.0, 0.15, 'bilabial_m'), ...],
                    'ㅂ': [...],
                    ...
                },
                'transcription': "안녕하세요",
                'duration': 91.78
            }
        """
        # Wav2Vec2Phoneme으로 음소 추출
        result = self.wav2vec2_aligner.align_video(video_path)

        # 주요 음소 필터링 (ㅁ, ㅂ, ㅍ, ㅏ, ㅗ, ㅜ)
        key_phonemes = self._filter_key_phonemes(
            result['phonemes'],
            result['intervals']
        )

        result['key_phonemes'] = key_phonemes
        return result
```

**2. MAR 추출 연동**
```python
# tests/test_phoneme_mar_sync.py

from src.utils.korean_phoneme_extractor import KoreanPhonemeExtractor
from src.utils.mar_extractor import MARExtractor

def test_phoneme_mar_synchronization():
    extractor = KoreanPhonemeExtractor()
    mar_extractor = MARExtractor()

    video_path = "test_videos/test_real_video.mp4"

    # 음소 추출
    phoneme_result = extractor.extract_with_wav2vec2phoneme(video_path)

    # MAR 추출
    mar_result = mar_extractor.extract(video_path)

    # 동기화 검증
    mismatches = detect_mismatches(phoneme_result, mar_result)

    print(f"불일치율: {len(mismatches) / len(phoneme_result['key_phonemes']) * 100:.1f}%")

    return mismatches
```

**3. XAI 설명 생성**
```python
# src/xai/phoneme_explanation_generator.py

class PhonemeExplanationGenerator:
    def __init__(self, model):
        self.model = model

    def generate_explanation(
        self,
        video_path: str,
        prediction: dict,
        phoneme_result: dict,
        mar_result: dict
    ) -> dict:
        """
        음소 정보를 기반으로 XAI 설명 생성

        예: "0.5초에 'ㅂ' 발음인데 입이 열려있음 (신뢰도 0.85)"
        """
        explanations = []

        # Attention weights 추출 (모델 수정 필요)
        attention_weights = self.model.forward_with_attention(video_path)

        # 각 주요 음소에 대해 검증
        for phoneme_type, phoneme_list in phoneme_result['key_phonemes'].items():
            for (phoneme, start, end, category) in phoneme_list:
                # 해당 시점의 MAR 값
                frame_idx = int(start * 30)  # 30fps
                mar_value = mar_result['mar_values'][frame_idx]

                # Attention score
                attention_score = attention_weights[frame_idx]

                # 불일치 감지
                if self._is_mismatch(phoneme, category, mar_value):
                    explanations.append({
                        'time': start,
                        'phoneme': phoneme,
                        'expected': self._get_expected_lip_state(category),
                        'actual_mar': mar_value,
                        'attention': attention_score,
                        'issue': 'lip_mismatch'
                    })

        return {
            'prediction': prediction,
            'explanations': explanations,
            'summary': self._generate_summary(explanations)
        }

    def _is_mismatch(self, phoneme, category, mar_value):
        """
        음소 카테고리에 따른 기대 MAR 값과 비교
        """
        thresholds = {
            'bilabial_m': (0.05, 0.15),  # 입 거의 닫힘
            'bilabial_b_p': (0.1, 0.25),
            'bilabial_p': (0.15, 0.3),
            'open_a': (0.4, 0.8),  # 입 크게 벌림
            'rounded_o': (0.2, 0.4),
            'rounded_u': (0.15, 0.3)
        }

        min_mar, max_mar = thresholds.get(category, (0, 1))
        return not (min_mar <= mar_value <= max_mar)
```

#### 검증 기준
- [x] Real 영상 mismatch rate < 30%
- [x] Fake 영상 mismatch rate > 60%
- [x] 변별력 (Fake - Real) > 30%

---

### Week 4: 테스트 및 문서화

#### 목표
프로덕션 준비

#### 작업 항목

**1. 다양한 비디오 테스트**
```python
# tests/test_production_readiness.py

test_videos = {
    'real': [
        'test_videos/real_01.mp4',
        'test_videos/real_02.mp4',
        # ... 10개
    ],
    'fake': [
        'test_videos/fake_01.mp4',
        'test_videos/fake_02.mp4',
        # ... 10개
    ]
}

def production_test():
    results = []

    for label, videos in test_videos.items():
        for video in videos:
            # 음소 추출
            phoneme_result = extractor.extract_with_wav2vec2phoneme(video)

            # MAR 추출
            mar_result = mar_extractor.extract(video)

            # 불일치 감지
            mismatches = detect_mismatches(phoneme_result, mar_result)
            mismatch_rate = len(mismatches) / len(phoneme_result['key_phonemes'])

            results.append({
                'video': video,
                'label': label,
                'mismatch_rate': mismatch_rate,
                'processing_time': phoneme_result['processing_time']
            })

    # 분석
    analyze_results(results)
```

**2. Edge case 처리**
- 무음 구간: 음소 추출 건너뛰기
- 얼굴 미검출: MAR 값 None 처리
- 빠른 말하기: 타임스탬프 정확도 저하 허용

**3. 성능 최적화**
```python
# 배치 처리
def process_videos_batch(video_paths):
    """여러 비디오를 배치로 처리하여 GPU 활용도 향상"""
    audios = [extract_audio(v) for v in video_paths]

    # Wav2Vec2Phoneme 배치 추론
    phoneme_results = wav2vec2_aligner.align_batch(audios)

    return phoneme_results
```

**4. 문서 작성**
- 사용법 가이드
- API 문서
- 한계점 및 알려진 이슈
- 향후 개선 방향

---

## 🎯 성공 기준 (KPI)

### 필수 (Must-have)
- [x] 음소 인식 정확도 > 80%
- [x] 타임스탬프 오차 < 150ms
- [x] 처리 시간 < 5초 (15초 비디오)
- [x] Real/Fake 변별력 > 30%

### 선호 (Should-have)
- [x] 음소 인식 정확도 > 85%
- [x] 타임스탬프 오차 < 100ms
- [x] 49개 한국어 음소 커버

### 추가 (Nice-to-have)
- [ ] MFA 수준 정확도 (±50ms)
- [ ] 실시간 처리 (<1초)
- [ ] GPU 메모리 사용량 < 4GB

---

## 🚨 위험 요소 및 대응 방안

### 위험 1: Wav2Vec2Phoneme 한국어 정확도 낮음
**증상**: 음소 인식 정확도 < 70%

**원인**:
- 다국어 모델로 한국어 최적화 부족
- IPA 매핑 불완전

**대응**:
1. **플랜 B로 전환**: MFA + IPA 매핑
2. 파인튜닝 검토 (추가 2주 소요)
3. 음소 XAI 제거, MMMS-BA만 사용

**평가 시점**: Week 1 말

---

### 위험 2: ctc-forced-aligner 한국어 호환 문제
**증상**: 정렬 실패율 > 30%

**원인**:
- 한국어 단어 경계 처리 실패
- G2P 변환 정확도 부족

**대응**:
1. Mecab 전처리 강화
2. 균등 분배 타임스탬프로 폴백
3. MFA 방식으로 전환

**평가 시점**: Week 2 말

---

### 위험 3: 변별력 부족
**증상**: Real/Fake 변별력 < 15%

**원인**:
- 타임스탬프 부정확
- MAR 임계값 부적절

**대응**:
1. MAR 임계값 재조정
2. 음소 카테고리 확장 (6개 → 12개)
3. 음소 XAI 제거, Grad-CAM/SHAP만 사용

**평가 시점**: Week 3 말

---

## 📂 산출물

### 코드
```
mobile_deepfake_detector/
├── src/
│   ├── utils/
│   │   ├── wav2vec2phoneme_aligner.py       # 새로 생성
│   │   ├── ipa_jamo_mapping.py              # 새로 생성
│   │   └── korean_phoneme_extractor.py      # 확장
│   └── xai/
│       └── phoneme_explanation_generator.py # 새로 생성
├── tests/
│   ├── test_wav2vec2phoneme.py              # 새로 생성
│   ├── test_timestamp_accuracy.py           # 새로 생성
│   └── test_production_readiness.py         # 새로 생성
└── plans/
    ├── wav2vec2phoneme_pipeline.md          # 이 문서
    └── wav2vec2phoneme_evaluation.md        # 평가 결과
```

### 문서
- `README_WAV2VEC2PHONEME.md`: 사용자 가이드
- `wav2vec2phoneme_evaluation.md`: 성능 평가 결과
- `wav2vec2phoneme_api.md`: API 문서

### 데이터
- `data/ipa_jamo_mapping.json`: IPA-to-Jamo 매핑
- `results/wav2vec2phoneme_test/`: 테스트 결과 (20개 비디오)
- `benchmarks/wav2vec2phoneme_performance.json`: 성능 벤치마크

---

## 💰 리소스 요구사항

### GPU
- **필수**: CUDA 지원 GPU (RTX 3060 이상)
- **VRAM**: > 8GB
- **사용**: Wav2Vec2Phoneme 추론

### 데이터
- **테스트 비디오**: 20개 (Real 10개, Fake 10개) - 이미 있음
- **Ground truth**: 수동 라벨링 5개 (타임스탬프 검증용)

### 시간
- **개발**: 4주
- **테스트 및 문서화**: 1주
- **총합**: 5주

---

## 🔄 주간 체크포인트

### Week 1 체크포인트
- [ ] Wav2Vec2Phoneme 모델 로드 성공
- [ ] 한국어 오디오 음소 인식 테스트 완료 (5개 샘플)
- [ ] IPA-to-Jamo 매핑 49개 완성
- [ ] 음소 인식 정확도 평가 완료
- [ ] **Go/No-Go 결정** (정확도 < 70% 시 플랜 B)

### Week 2 체크포인트
- [ ] ctc-forced-aligner 설치 및 테스트 성공
- [ ] 파이프라인 통합 완료
- [ ] 타임스탬프 추출 성공 (10개 비디오)
- [ ] 타임스탬프 정확도 검증 (MAE < 150ms)

### Week 3 체크포인트
- [ ] KoreanPhonemeExtractor 확장 완료
- [ ] MAR 연동 및 동기화 성공
- [ ] XAI 설명 생성 기능 구현
- [ ] 변별력 평가 (Real vs Fake)

### Week 4 체크포인트
- [ ] 20개 비디오 프로덕션 테스트 완료
- [ ] Edge case 처리 완료
- [ ] 문서화 완료 (README, API 문서)
- [ ] 코드 리뷰 및 최적화 완료

---

## 📈 성능 목표

### 정확도
- **음소 인식**: > 80% (Wav2Vec2Phoneme)
- **타임스탬프**: MAE < 150ms
- **변별력**: Real/Fake mismatch rate 차이 > 30%

### 속도
- **처리 시간**: < 5초 (15초 비디오)
- **GPU 메모리**: < 8GB

### 품질
- **안정성**: 정렬 실패율 < 10%
- **커버리지**: 49개 한국어 음소 지원

---

## 🔮 향후 개선 방향

### Phase 2 (5주차~)
1. **한국어 특화 파인튜닝**
   - KsponSpeech 데이터셋 활용
   - 음소 인식 정확도 > 90% 목표

2. **실시간 처리 최적화**
   - ONNX 변환
   - 처리 시간 < 1초

3. **모바일 배포**
   - TFLite 변환
   - On-device 추론

### Phase 3 (장기)
1. **Multi-modal Alignment**
   - 오디오 + 비디오 동시 정렬
   - Lip reading 정보 통합

2. **Adaptive Thresholding**
   - 화자별 MAR 임계값 자동 조정
   - Context-aware 불일치 감지

---

## 📚 참고 자료

### 논문
1. Xu et al., 2021 - "Wav2Vec2 for Phoneme Recognition"
2. Baevski et al., 2020 - "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations"

### 코드
1. Hugging Face Wav2Vec2Phoneme: https://huggingface.co/docs/transformers/model_doc/wav2vec2_phoneme
2. ctc-forced-aligner: https://github.com/MahmoudAshraf97/ctc-forced-aligner

### 데이터
1. KsponSpeech: 한국어 음성 데이터셋 (1000시간)
2. g2pK: 한국어 G2P 변환 (99% 정확도)

---

**작성자**: Claude Code
**최종 수정**: 2025-10-25
**버전**: 1.0
