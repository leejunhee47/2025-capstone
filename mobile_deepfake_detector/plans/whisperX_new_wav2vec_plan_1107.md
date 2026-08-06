# WhisperX + Wav2Vec2 강제 정렬 구현 계획

**작성일**: 2025-11-07
**목적**: PIA 논문 기반 정확한 음소 타임스탬프 추출

## 1. 문제 진단

### 현재 문제점
- WhisperX align() 함수에 전체 음소를 하나의 거대한 단어로 전달
- 200개 이상의 음소가 28초 오디오에 하나의 단위로 정렬 시도
- 결과: 첫 음소만 10초, 나머지는 의미없는 타임스탬프

### 근본 원인
```python
# 잘못된 구현
segments = [{
    "text": "ㅎㅘㄷㅏㅍㅏㅇㅕㅇㅡㅇ...",  # 200+ 음소 연결
    "words": [{"word": "ㅎㅘㄷㅏㅍㅏ..."}]  # 하나의 거대한 단어
}]
```

## 2. PIA 논문 방식 (올바른 구현)

### 3단계 파이프라인

#### 1단계: 오디오 추출 및 전사
- 비디오에서 16kHz 모노 오디오 추출
- WhisperX로 전사 및 세그먼트 분할 (VAD 내장)

#### 2단계: 음소 변환
- 각 세그먼트의 텍스트를 G2PK + Jamo로 음소 시퀀스 변환
- 세그먼트별 음소 transcript 생성

#### 3단계: 강제 정렬 (Forced Alignment)
- **각 세그먼트별로 개별 정렬 수행**
- 입력: 세그먼트 오디오 파형 + 해당 음소 시퀀스
- 출력: 음소별 정확한 타임스탬프

## 3. 구현 상세

### 3.1 모델 변경
```python
# 기존 (WhisperX 내장 모델)
self.align_model, self.align_metadata = whisperx.load_align_model(
    language_code="ko",
    device=self.device
)

# 변경 (한국어 전용 Wav2Vec2)
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

model_name = "slplab/wav2vec2-xls-r-300m_phoneme-mfa_korean_nia13-asia-9634_001"
self.processor = Wav2Vec2Processor.from_pretrained(model_name)
self.model = Wav2Vec2ForCTC.from_pretrained(model_name).to(device)
```

### 3.2 세그먼트별 처리
```python
def align_video(self, video_path: str):
    # 1. WhisperX 전사
    audio = whisperx.load_audio(video_path)
    result = self.whisper_model.transcribe(audio)
    segments = result.get("segments", [])

    all_phonemes = []
    all_intervals = []

    # 2. 각 세그먼트별 처리
    for segment in segments:
        # 세그먼트 오디오 추출
        start_sample = int(segment['start'] * 16000)
        end_sample = int(segment['end'] * 16000)
        segment_audio = audio[start_sample:end_sample]

        # 텍스트 → 음소 변환
        phonemes = self._text_to_phonemes(segment['text'])

        # Wav2Vec2 강제 정렬
        phoneme_timestamps = self._forced_align(
            segment_audio,
            phonemes,
            segment['start']  # 오프셋
        )

        all_phonemes.extend(phonemes)
        all_intervals.extend(phoneme_timestamps)

    return {
        'phonemes': all_phonemes,
        'intervals': all_intervals,
        'transcription': result.get('text', ''),
        'method': 'whisperx_wav2vec2_forced_segment'
    }
```

### 3.3 강제 정렬 함수
```python
def _forced_align(self, audio_segment, phonemes, time_offset):
    """
    Wav2Vec2를 사용한 강제 정렬

    Args:
        audio_segment: 세그먼트 오디오 (numpy array)
        phonemes: 음소 리스트 ['ㅎ', 'ㅘ', 'ㄷ', ...]
        time_offset: 전체 오디오에서의 시작 시간

    Returns:
        List of (start, end) tuples
    """
    # 1. 오디오 전처리
    inputs = self.processor(
        audio_segment,
        sampling_rate=16000,
        return_tensors="pt"
    ).to(self.device)

    # 2. Wav2Vec2 추론
    with torch.no_grad():
        logits = self.model(**inputs).logits

    # 3. 강제 정렬 수행
    # phonemes를 토큰 ID로 변환
    phoneme_ids = [self.processor.tokenizer.encode(p)[0] for p in phonemes]

    # CTC 강제 정렬 알고리즘
    timestamps = self._ctc_forced_alignment(
        logits[0].cpu().numpy(),
        phoneme_ids,
        audio_segment.shape[0] / 16000  # 세그먼트 duration
    )

    # 4. 시간 오프셋 적용
    adjusted_timestamps = [
        (start + time_offset, end + time_offset)
        for start, end in timestamps
    ]

    return adjusted_timestamps
```

## 4. 핵심 차이점

### 기존 구현 (잘못됨)
- 전체 음소를 하나의 세그먼트로 처리
- WhisperX align에 거대한 단일 "단어" 전달
- Wav2Vec2가 200+ 음소를 한번에 정렬 시도

### 수정 구현 (PIA 논문 방식)
- **세그먼트별 개별 처리**
- 각 세그먼트의 오디오와 음소 시퀀스 매칭
- 세그먼트 단위로 강제 정렬 수행

## 5. 예상 결과

### Before (현재)
```
10-17s 구간: 1개 음소만 추출
- ㅎ [10.862-20.792s]  # 10초!
```

### After (수정 후)
```
10-17s 구간: 21개 음소 정확히 추출
- ㅎ [10.862-10.932s]
- ㅘ [10.932-11.045s]
- ㄷ [11.045-11.123s]
- ㅏ [11.123-11.234s]
... (정확한 음소별 타임스탬프)
```

## 6. 구현 우선순위

1. **[높음]** Wav2Vec2 모델 교체 및 로드
2. **[높음]** 세그먼트별 오디오 슬라이싱 구현
3. **[높음]** CTC 강제 정렬 알고리즘 구현
4. **[중간]** 106792_036.mp4로 테스트 및 검증
5. **[낮음]** 전체 데이터셋 처리

## 7. 테스트 계획

### 단위 테스트
1. 단일 세그먼트 정렬 테스트
2. 음소 시퀀스 변환 정확도 검증
3. 타임스탬프 연속성 확인

### 통합 테스트
1. 106792_036.mp4 10-17초 구간 검증
2. 예상 음소: "ㅎㅘㄷㅏㅂㅎㅏㅇㅕㅇㅡㅇㅎㅏㄷㅏㄷㅗㄴㅡㄴ"
3. 전체 975개 비디오 처리

## 8. 참고 자료

- PIA 논문: "Phoneme-Temporal and Identity-Dynamic Analysis"
- WhisperX: https://github.com/m-bain/whisperX
- Wav2Vec2 한국어 모델: slplab/wav2vec2-xls-r-300m_phoneme-mfa_korean_nia13-asia-9634_001
- CTC Forced Alignment: torchaudio.functional.forced_align()

## 9. 주의사항

- WhisperX의 VAD가 이미 세그먼트를 분할하므로 추가 VAD 불필요
- 각 세그먼트는 독립적으로 처리되어야 함
- 음소 토큰화 시 한국어 Jamo 문자 처리 주의
- GPU 메모리 관리 (세그먼트별 처리로 메모리 효율적)