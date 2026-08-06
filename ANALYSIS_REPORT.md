# 타임스탬프 비정상 및 음소 추출 오류 분석

## 1. 타임스탬프 비정상 문제

### 문제 현상
```
Got: H     [11.12-38.13]  # 단일 음소가 27초를 차지
Got: Ph    [11.06-36.37]  # 25초 길이
Got: A     [14.04-25.25]  # 11초 길이
```

### 원인 분석

#### 1.1 forced_align 함수 반환값 오류
```python
# hybrid_phoneme_aligner_v2.py 줄 300-309
alignment_result = forced_align(
    log_probs[0],  # Shape: (T, V)
    tokens,         # Shape: (1, N) <- 잘못된 차원
    input_lengths=torch.tensor([log_probs.size(1)], device=self.device),
    target_lengths=torch.tensor([tokens.size(1)], device=self.device),
    blank=self.pad_token_id,
)

# Extract frame indices
frame_indices = alignment_result[0]  # <- 잘못된 인덱싱
```

**문제점**:
1. `tokens`의 차원이 `(1, N)` 대신 `(N,)`이어야 함
2. `alignment_result[0]`이 예상과 다른 형식을 반환
3. `input_lengths`와 `target_lengths` 파라미터가 잘못 설정됨

#### 1.2 Frame-to-Time 변환 오류
```python
frame_duration = len(audio_segment) / 16000 / logits.shape[1]
```
- `logits.shape[1]`은 시간 차원(frames)이어야 하는데 잘못된 값 참조
- 28초 세그먼트가 수백 프레임으로 나뉘어야 하는데 잘못 계산됨

### 해결 방안
1. **Forced alignment 제거**: 현재 구현이 불안정하므로 uniform distribution 사용
2. **프레임 계산 수정**: 정확한 프레임 수와 duration 계산
3. **예외 처리 강화**: 비정상 타임스탬프 감지 및 fallback

## 2. Segment 2, 3 음소 추출 오류 분석

### 2.1 WhisperX 전사 오류

| Segment | 예상 텍스트 | 실제 WhisperX 출력 |
|---------|------------|-------------------|
| 2 | "양롱원은 노붕한 노인들에게는 고마운 장소였다" | "살빛이 희고 말끔하게 과실이나 곡식..." |
| 3 | "충성스러운 말을 임금에게 아렴" | "베풀어주신 은혜에 어떻게 감사를..." |

### 2.2 음소 불일치 원인

#### Segment 2 분석
```
예상 음소: iA NG N O NG uEO N EU N... (양롱원은...)
실제 음소: S A L B I CHh I H I G O... (살빛이...)
```

**원인**:
1. WhisperX가 완전히 다른 텍스트를 전사
2. 오디오 품질 문제 또는 모델의 한국어 인식 오류
3. 배경 잡음이나 음질 저하로 인한 오인식

#### Segment 3 분석
```
예상 음소: CHh U NG S EO NG S EU R EO U N... (충성스러운...)
실제 음소: B E Ph U R EO J U S I N EU N... (베풀어주신...)
```

### 2.3 정확도가 낮은 이유

1. **텍스트 불일치**: WhisperX 전사가 실제 오디오와 다름
2. **음소 매칭 실패**: 잘못된 텍스트에서 생성된 음소가 오디오와 매치되지 않음
3. **Forced alignment 불가능**: 음소와 오디오가 일치하지 않아 정렬 실패

## 3. 개선 방안

### 3.1 WhisperX 개선
```python
# 옵션 1: 다른 모델 크기 시도
model = whisperx.load_model("medium", device, language="ko")

# 옵션 2: 음질 개선 전처리
# - 노이즈 제거
# - 볼륨 정규화
# - VAD 조정
```

### 3.2 Forced Alignment 대체
```python
def uniform_distribution(phonemes, duration, offset):
    """균등 분포로 음소 타임스탬프 생성"""
    phoneme_duration = duration / len(phonemes)
    intervals = []

    for i in range(len(phonemes)):
        start = offset + i * phoneme_duration
        end = offset + (i + 1) * phoneme_duration

        # 정상 범위 검증
        if end - start > 1.0:  # 1초 이상이면 이상
            print(f"Warning: Abnormal duration {end-start:.2f}s")

        intervals.append((round(start, 3), round(end, 3)))

    return intervals
```

### 3.3 텍스트 수정 접근법
```python
# 수동으로 올바른 텍스트 제공
correct_transcriptions = {
    "segment_2": "양롱원은 노붕한 노인들에게는 고마운 장소였다",
    "segment_3": "충성스러운 말을 임금에게 아렴"
}

# 올바른 텍스트로 음소 생성
if segment_idx in [1, 2]:  # Segment 2, 3
    text = correct_transcriptions[f"segment_{segment_idx+1}"]
```

## 4. 결론

1. **타임스탬프 비정상**: forced_align 구현 오류로 인한 잘못된 프레임 인덱싱
2. **음소 추출 오류**: WhisperX 전사 부정확으로 인한 연쇄 오류
3. **해결책**:
   - Forced alignment 대신 uniform distribution 사용
   - WhisperX 전사 정확도 개선 또는 수동 텍스트 제공
   - 타임스탬프 검증 로직 추가

## 5. 권장 사항

1. **단기 해결책**: Uniform distribution + 수동 텍스트 수정
2. **장기 해결책**:
   - 더 나은 한국어 ASR 모델 사용 (예: OpenAI Whisper large-v3)
   - CTC 디코딩 직접 구현
   - 한국어 forced alignment 전용 라이브러리 사용