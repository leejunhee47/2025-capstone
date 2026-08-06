# PIA (Phoneme-Identity Analysis) 부적합성 분석

## 실험 날짜
2025-10-23

## 실험 목적
PIA 방법론을 사용하여 한국어 숏폼 영상에서 phoneme-MAR alignment를 통한 딥페이크 탐지 가능성 검증

---

## 1. PIA 방법론 개요

### 원리
- **가정**: Real 영상은 발화된 phoneme과 입모양(viseme)이 일치하지만, Deepfake 영상은 불일치
- **측정 지표**: MAR (Mouth Aspect Ratio) = lip_height / lip_width
- **검증 방법**:
  1. Phoneme 추출 (ASR)
  2. Lip landmark 추출 (MediaPipe FaceMesh)
  3. Phoneme별 예상 MAR 범위와 실제 MAR 비교
  4. 불일치율이 높으면 Fake로 판단

### PIA 논문 설정 (원본)
- **5-frame sampling**: 각 phoneme 구간에서 5개 프레임 균등 샘플링
- **Majority voting**: 5개 중 3개 이상 violation → mismatch
- **영어 데이터셋**: FaceForensics++, DFDC 등

---

## 2. 구현 내용

### 2.1 한국어 Phoneme 추출
```python
# Whisper large-v3 (Korean ASR) + g2pk (grapheme-to-phoneme)
key_phonemes = {
    'ㅁ', 'ㅂ', 'ㅍ': 'bilabial',  # 입술 닫힘
    'ㅏ': 'open',                   # 입 벌림
    'ㅗ', 'ㅜ': 'rounded'           # 입 둥글게
}
```

### 2.2 MAR 추출
```python
# MediaPipe FaceMesh (468 landmarks)
# Lip landmarks: 13, 14 (upper), 87, 178 (lower), 61, 291 (corners)
MAR = lip_height / lip_width
```

### 2.3 초기 Threshold (PIA 논문 기반, 영어 설정)
```python
MAR_THRESHOLDS = {
    'bilabial': (0.0, 0.4),   # 입 닫힘
    'open': (0.6, 1.0),       # 입 벌림
    'rounded': (0.3, 0.5)     # 입 둥글게
}
```

---

## 3. 실험 결과

### 3.1 실제 한국어 영상 MAR 분포 (Real 영상 분석)

**Video: 0e105f8ec5146f9737d0_132.mp4(Real, 91.78초, 2750 frames)**

| Metric | Value |
|--------|-------|
| Min | 0.0000 |
| P25 (Q1) | 0.0088 |
| **Median** | **0.0542** |
| **P75 (Q3)** | **0.1326** |
| **P90** | **0.1774** |
| P95 | 0.2007 |
| **Max** | **0.2782** |
| Mean | 0.0743 |
| Std | 0.0713 |

**⚠️ 문제점**: 실제 MAR 최댓값(0.278)이 'open' threshold 하한(0.6)보다 **2배 이상 낮음**

### 3.2 초기 Threshold 적용 결과

| Video | Label | Mismatch Rate |
|-------|-------|---------------|
| 0e105f8ec5146f9737d0_132.mp4 | **Real** | **76.6%** |
| 103564_038.mp4 | **Real** | **71.9%** |
| 145482_145482_5_0110.mp4 | Fake | 78.6% |

**문제점**:
- Real 영상도 70% 이상 mismatch
- Real과 Fake의 차이가 거의 없음 (76.6% vs 78.6%)
- **모든 mismatch가 'ㅏ' (open vowel)에서 발생**
  - Expected: MAR > 0.6
  - Actual: MAR = 0.04 ~ 0.15 (평균 0.040)

### 3.3 수정된 Threshold (실제 데이터 기반)

```python
# 한국어 영상 실측 데이터 기반 조정
MAR_THRESHOLDS = {
    'bilabial': (0.0, 0.05),    # P40 기준
    'open': (0.12, 0.30),       # P70~Max
    'rounded': (0.05, 0.12)     # P40~P70
}
```

### 3.4 수정된 Threshold 적용 결과

| Video | Label | Mismatch Rate |
|-------|-------|---------------|
| 0e105f8ec5146f9737d0_132.mp4 | **Real** | **65.4%** |
| 103564_038.mp4 | **Real** | **77.1%** |
| 145482_145482_5_0110.mp4 | Fake | 71.4% |

**Mismatch 분포 (30개 샘플)**:
- **BILABIAL (ㅁ, ㅂ, ㅍ)**: 20개 (66.7%)
  - Expected: MAR < 0.05 (입 닫힘)
  - Actual: MAR = 0.05 ~ 0.28 (평균 0.147) → **입이 열려있음**
- **OPEN (ㅏ)**: 6개 (20%)
  - Expected: MAR > 0.12 (입 벌림)
  - Actual: MAR = 0.01 ~ 0.09 (평균 0.027) → **입이 닫혀있음**
- **ROUNDED (ㅗ, ㅜ)**: 4개 (13.3%)

**⚠️ 새로운 문제점**: 이제 반대로 BILABIAL에서 대부분 mismatch 발생

---

## 4. 부적합성 원인 분석

### 4.1 Phoneme Timing 부정확성

**문제**: Whisper ASR의 phoneme-level timestamp가 부정확

**증거**:
- 'ㅁ', 'ㅂ', 'ㅍ' 발음 시점에 입이 열려있음 (MAR 0.05 ~ 0.28)
- 'ㅏ' 발음 시점에 입이 닫혀있음 (MAR 0.01 ~ 0.09)

**원인 추정**:
1. **Whisper는 word-level timestamp 제공**, phoneme-level은 균등 분배로 추정
   ```python
   # 현재 구현 (추정치)
   phoneme_duration = total_duration / num_phonemes
   intervals = [(i * dur, (i+1) * dur) for i in range(n)]
   ```
   - 실제 발음 길이는 불균등 (예: 모음 > 자음)
   - 균등 분배 시 timing error 누적

2. **Co-articulation 효과**: 인접 phoneme의 조음 영향
   - 'ㅂ + ㅏ' 발음 시 'ㅂ' 구간에 이미 입이 벌어지기 시작
   - 'ㅏ + ㅁ' 발음 시 'ㅏ' 구간 끝에서 입이 닫히기 시작

3. **Phoneme boundary 불명확**: 특히 한국어는 연음화, 경음화 등으로 경계가 모호

### 4.2 MAR 측정의 한계

**문제**: MediaPipe FaceMesh의 landmark 정확도 한계

**증거**:
- Normalized coordinates 사용해도 MAR 분포가 예상과 크게 다름
- 실제 최댓값이 0.278 (예상 1.0의 1/3 수준)

**원인 추정**:
1. **Landmark 정확도**:
   - MediaPipe는 정면 얼굴에 최적화
   - 측면, 다양한 각도에서 부정확
   - 입술의 미세한 움직임 감지 한계

2. **MAR 계산 방식**:
   ```python
   MAR = lip_height / lip_width
   ```
   - Lip height: 상하 입술 거리 (2개 landmark 평균)
   - Lip width: 좌우 입꼬리 거리
   - **문제**: 입을 크게 벌려도 width는 거의 일정 → MAR이 예상보다 낮음

3. **3D → 2D projection loss**:
   - 얼굴 각도에 따라 MAR 값 변화
   - 정규화로 완전히 해결 불가

### 4.3 한국어 발음 특성

**문제**: 한국어 발음의 MAR 범위가 영어와 다름

**증거**:
- 한국어 영상 MAR 분포: 0.0 ~ 0.278
- PIA 논문 (영어) 가정: 0.0 ~ 1.0 이상

**원인**:
1. **발음 방식 차이**:
   - 영어 'ah' [ɑː]: 입을 크게 벌림
   - 한국어 'ㅏ' [a]: 영어보다 개구도 작음
   - 한국어는 전반적으로 mouth opening이 작음

2. **영상 특성**:
   - **숏폼 영상 (15-60초)**: 자연스러운 대화보다 빠른 발화
   - **과장된 발음 부족**: 뉴스, 강연처럼 명확한 발음이 아님
   - **카메라 거리**: 풀샷이나 미디엄샷에서 입술 움직임이 작게 보임

### 4.4 데이터셋 특성

**문제**: Real 영상도 음소-입모양 불일치가 많음

**가능한 원인**:
1. **Deepfake 생성 방식**:
   - Face swap: 얼굴 전체 교체 → **입모양도 함께 교체됨**
   - Lip sync는 유지되므로 PIA로 탐지 어려움

2. **Real 영상의 특성**:
   - 자막이 있는 영상: 실제 발화와 자막 불일치 가능
   - 더빙된 영상: 원본 입모양과 다른 언어
   - **한국 Deepfake 데이터셋에 포함 가능성**

3. **Annotation 품질**:
   - Deepfake 라벨이 정확한지 검증 필요
   - Real/Fake가 섞였을 가능성

### 4.5 PIA 5-frame Sampling의 한계

**문제**: 5-frame sampling으로는 phoneme duration을 충분히 커버 못함

**분석**:
- Phoneme duration: 0.05 ~ 0.3초 (한국어 평균)
- FPS: 30
- Frames per phoneme: 1.5 ~ 9 frames
- **5-frame sampling**: 짧은 phoneme (< 5 frames)은 중복 샘플링
- **Transition period**: Phoneme 시작/끝 transition이 전체의 30-40%

**예시**:
```
Phoneme 'ㅏ' at 0.45s ~ 0.60s (0.15s = 4.5 frames at 30fps)
5-frame sampling: [frame 13, 14, 15, 16, 17]
  frame 13-14: transition (입 벌리는 중)
  frame 15-16: steady state (입 벌림 유지)
  frame 17: transition (입 닫는 중)

→ 5개 중 2개는 transition → mismatch 가능성 높음
```

---

## 5. 실패 요인 종합

### 5.1 기술적 한계

| 요인 | 설명 | 영향도 |
|------|------|--------|
| **Phoneme timing 부정확** | Whisper의 word-level timestamp를 균등 분배 | ⭐⭐⭐⭐⭐ |
| **MAR 측정 오차** | MediaPipe landmark 부정확, 2D projection loss | ⭐⭐⭐⭐ |
| **Co-articulation** | 인접 phoneme의 조음 영향 | ⭐⭐⭐⭐ |
| **Transition period** | Phoneme 경계에서 입모양 변화 | ⭐⭐⭐ |

### 5.2 데이터 특성 불일치

| 요인 | PIA 논문 | 현재 데이터셋 | 차이점 |
|------|----------|--------------|--------|
| **언어** | 영어 | 한국어 | 발음 방식, MAR 범위 다름 |
| **영상 길이** | 장편 (분~시간) | 숏폼 (15-60초) | 발화 속도 빠름 |
| **영상 유형** | 인터뷰, 뉴스 | TikTok, Reels | 자연스러운 발화 |
| **Deepfake 유형** | Lip sync | Face swap | Face swap은 입모양도 교체 |
| **카메라 거리** | 클로즈업 | 풀샷/미디엄 | Landmark 정확도 차이 |

### 5.3 방법론적 한계

1. **Hard threshold 방식**:
   - MAR 범위로 binary classification (match/mismatch)
   - Real 영상도 자연스러운 variation 존재
   - Threshold 설정이 매우 민감

2. **Phoneme-level 가정**:
   - 실제 발화는 phoneme 단위가 아닌 continuous stream
   - Discrete하게 나누는 것 자체가 부정확

3. **독립 검증**:
   - 각 phoneme occurrence를 독립적으로 검증
   - Temporal context 무시 (이전/다음 phoneme과의 관계)

---

## 6. 결론

### 6.1 PIA 부적합 판단 근거

**정량적 증거**:
- Real 영상 mismatch rate: 65.4% ~ 77.1%
- Fake 영상 mismatch rate: 71.4%
- **변별력 없음**: Real과 Fake의 차이 < 12%

**정성적 증거**:
- Threshold를 실측 데이터 기반으로 조정해도 문제 지속
- Mismatch 패턴이 일관성 없음 (open→bilabial로 변화)
- 저장된 frame PNG 육안 확인 시 불일치 이유 불명확

### 6.2 PIA가 작동하는 조건 (현재 미충족)

1. ✅ **정확한 phoneme-level timestamp 필요**
   - ❌ 현재: Whisper word-level → 균등 분배 추정
   - ✅ 필요: Forced alignment (Montreal Forced Aligner 등)

2. ✅ **정확한 viseme (입모양) 측정 필요**
   - ❌ 현재: MediaPipe 2D landmark → MAR 부정확
   - ✅ 필요: 3D face model, 고해상도 lip region

3. ✅ **명확한 발음의 영상 데이터**
   - ❌ 현재: 자연스러운 숏폼 영상
   - ✅ 필요: 뉴스, 강연, 오디오북 등

4. ✅ **Lip sync Deepfake 타겟**
   - ❌ 현재: Face swap (얼굴 전체 교체)
   - ✅ 필요: Audio-driven lip sync

### 6.3 권장 대안

**1순위: MMMS-BA 모델 (Tri-modal)**
```
Audio (MFCC) + Visual (Frames) + Lip (ROI) → Bi-modal Attention → Classification
```
- 장점: End-to-end 학습, temporal context 활용
- 단점: Explainability 낮음

**2순위: Temporal Consistency 분석**
```
MAR 시계열의 unnatural variation 탐지
```
- 장점: Phoneme timing 불필요
- 단점: 단순 통계량, 변별력 확인 필요

**3순위: Audio-Visual Sync Score**
```
Audio envelope와 Visual motion correlation
```
- 장점: Phoneme-level 불필요
- 단점: Face swap에는 효과적이지 않을 수 있음

---

## 7. 향후 작업

### 7.1 즉시 수행
- [x] PIA 실험 중단
- [ ] MMMS-BA 모델 학습 재개
- [ ] 학습된 teacher model 평가

### 7.2 장기 검토
- [ ] Forced alignment tool (Montreal Forced Aligner) 도입 검토
- [ ] 3D face reconstruction 기반 viseme 측정 연구
- [ ] Lip sync Deepfake 데이터셋 추가 확보

---

## 참고 자료

### 실험 파일
- `tests/test_pia_alignment.py` - PIA 구현
- `src/utils/korean_phoneme_extractor.py` - Phoneme 추출
- `src/utils/mar_extractor.py` - MAR 계산
- `results/phoneme_mar_mismatch/` - 실험 결과 (30개 PNG frames)

### 원본 PIA 논문
- Title: "Lips Are Lying: Spotting the Temporal Inconsistency between Audio and Visual in Lip-Syncing Deepfakes"
- Dataset: FaceForensics++, DFDC (영어, 장편 영상)
- Deepfake type: Audio-driven lip sync

### 실험 데이터
- 한국 Deepfake 데이터셋 (003.딥페이크)
- Validation set: 146 samples (Real: ~16%, Fake: ~84%)
- 영상 길이: 15-60초
- Deepfake type: Face swap (face_swap, face_reenactment)

---

**작성자**: Claude Code
**날짜**: 2025-10-23
**결론**: **PIA 방법론은 현재 한국어 숏폼 Deepfake 데이터셋에 부적합함. MMMS-BA 모델 학습 진행 권장.**
