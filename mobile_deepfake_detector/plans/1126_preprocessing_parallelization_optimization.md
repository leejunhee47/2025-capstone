# 전처리 파이프라인 병렬 최적화 계획

**작성일**: 2025-11-26
**대상 파일**: `unified_feature_extractor.py`, `hybrid_pipeline.py`
**참조**: `preprocess_parallel_optimized.py`

---

## 목표

`UnifiedFeatureExtractor`의 전처리 속도를 **30-60초 → 15-25초** (50% 단축)로 개선

---

## 현재 병목점 분석

### UnifiedFeatureExtractor 처리 흐름 (순차 실행)

```
Video Input
  ↓ [10-15s] Frame 추출 (30fps, cv2 순차)
  ↓ [10-15s] WhisperX 음성인식 (GPU)
  ↓ [2-3s]   Phoneme 정렬
  ↓ [3-5s]   Audio MFCC 추출 (별도 FFmpeg)
  ↓ [5-10s]  MAR 추출 (프레임별 MediaPipe)
  ↓ [5-10s]  ArcFace 추출 (프레임별 insightface)
  ↓ [2-3s]   Lip 영역 추출
  ↓
Total: 30-60초
```

**핵심 문제**: 모든 작업이 순차 실행, 리소스 재사용 없음

---

## 최적화 방안

### Phase 1: 프레임·오디오 재사용 (High ROI)

#### 1-1. Frame Reuse Architecture

```python
# 비디오 1회 디코딩 → 두 버전 캐시
def _extract_frames_once(self, video_path):
    frames_bgr_384 = []   # MAR/ArcFace용 (384x384, BGR)
    frames_rgb_224 = []   # 학습/Lip용 (224x224, RGB normalized)

    cap = cv2.VideoCapture(video_path)
    for idx in frame_indices:
        ret, frame = cap.read()
        frames_bgr_384.append(cv2.resize(frame, (384, 384)))
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames_rgb_224.append(cv2.resize(frame_rgb, (224, 224)) / 255.0)

    return frames_bgr_384, np.array(frames_rgb_224)
```

#### 1-2. Audio Reuse

```python
# WAV 1회 추출 → MFCC + WhisperX 공유
audio_wav_path = self.audio_processor.extract_audio_file(video_path)

# MFCC 추출
mfcc = self.audio_processor.extract_audio(video_path, audio_file=audio_wav_path)

# WhisperX도 동일 WAV 사용
whisper_result = self.phoneme_aligner.transcribe_only(video_path, audio_path=audio_wav_path)
```

**예상 절감**: FFmpeg 호출 1회 → **5-8초 절약**

---

### Phase 2: CPU 병렬화 + GPU 단독화 (High ROI)

#### 2-1. ThreadPoolExecutor 병렬 실행

```python
from concurrent.futures import ThreadPoolExecutor

def extract_all(self, video_path):
    # Step 1: 프레임/오디오 1회 추출
    frames_bgr, frames_rgb = self._extract_frames_once(video_path)
    audio_wav_path = self._extract_audio_wav(video_path)

    # Step 2: CPU 작업 병렬화
    with ThreadPoolExecutor(max_workers=3) as executor:
        future_mar = executor.submit(self._extract_mar, frames_bgr)
        future_mfcc = executor.submit(self._extract_mfcc, audio_wav_path)
        future_lip = executor.submit(self._extract_lip, frames_rgb)

        mar_result = future_mar.result()
        mfcc_result = future_mfcc.result()
        lip_result = future_lip.result()

    # Step 3: GPU 작업 순차 (VRAM 충돌 방지)
    whisper_result = self._transcribe(audio_wav_path)  # GPU
    arcface_result = self._extract_arcface(frames_bgr)  # GPU
    phoneme_result = self._align_phonemes(whisper_result)
```

**예상 절감**: MAR+MFCC+Lip 병렬 → **8-12초 절약**

#### 2-2. GPU 작업 분리

| 작업 | 리소스 | 실행 순서 |
|------|--------|----------|
| MAR | CPU (MediaPipe) | 병렬 |
| MFCC | CPU (librosa) | 병렬 |
| Lip crop | CPU | 병렬 |
| WhisperX | GPU | 순차 1 |
| ArcFace | GPU | 순차 2 |

---

### Phase 3: Whisper 경량화·캐시 (Medium ROI)

#### 3-1. 경량 모델 옵션

```python
class UnifiedFeatureExtractor:
    def __init__(self, whisper_model="base"):  # large-v3 → base
        self.phoneme_aligner = HybridPhonemeAligner(
            whisper_model=whisper_model,  # "base" = 10x 빠름, -1.5GB VRAM
            device="cuda"
        )
```

#### 3-2. 해시 기반 캐시

```python
import hashlib

def _get_video_hash(self, video_path):
    """영상 파일 해시 생성"""
    with open(video_path, 'rb') as f:
        return hashlib.md5(f.read(1024*1024)).hexdigest()[:16]

def _transcribe_with_cache(self, video_path, audio_wav_path):
    cache_key = self._get_video_hash(video_path)
    cache_path = self.cache_dir / f"whisper_{cache_key}.json"

    if cache_path.exists():
        return json.load(open(cache_path))

    result = self.phoneme_aligner.transcribe_only(audio_wav_path)
    json.dump(result, open(cache_path, 'w'))
    return result
```

**예상 절감**: 반복 분석 시 **10-15초 절약**

---

### Phase 4: 프레임 디코딩 개선 (Medium ROI)

#### 4-1. PyAV 직접 디코딩 (선택사항)

```python
import av

def _extract_frames_pyav(self, video_path, target_fps=30):
    """PyAV로 목표 FPS만 직접 디코딩"""
    container = av.open(video_path)
    stream = container.streams.video[0]

    original_fps = float(stream.average_rate)
    frame_interval = original_fps / target_fps

    frames = []
    for i, frame in enumerate(container.decode(video=0)):
        if i % int(frame_interval) == 0:
            img = frame.to_ndarray(format='rgb24')
            frames.append(cv2.resize(img, (224, 224)))

    return np.array(frames)
```

**장점**: OpenCV `cap.set()` seek 비용 제거
**예상 절감**: **2-5초 절약**

---

### Phase 5: ArcFace 배치 처리 (Medium ROI)

```python
def _extract_arcface_batched(self, frames_bgr, batch_size=16):
    """배치 단위 ArcFace 추출"""
    embeddings = []

    for i in range(0, len(frames_bgr), batch_size):
        batch = frames_bgr[i:i+batch_size]
        # 배치 단위 face detection + embedding
        batch_embeddings = self.arcface_extractor.extract_batch(batch)
        embeddings.extend(batch_embeddings)

    return np.array(embeddings)
```

**예상 절감**: GPU 커널 호출 감소 → **3-5초 절약**

---

### Phase 6: NaN 보간 벡터화 (Low ROI)

```python
def _interpolate_nans_vectorized(self, data):
    """벡터화된 NaN 보간 (기존 대비 10x 빠름)"""
    if data.ndim == 1:
        nans = np.isnan(data)
        if not nans.any():
            return data
        data[nans] = np.interp(
            np.flatnonzero(nans),
            np.flatnonzero(~nans),
            data[~nans]
        )
        return data

    # 2D: 각 열에 대해 벡터화 적용
    for col in range(data.shape[1]):
        data[:, col] = self._interpolate_nans_vectorized(data[:, col])
    return data
```

---

### Phase 7: 운영 편의 기능 (Nice-to-have)

#### 7-1. 스텝별 타이밍 로그

```python
import time

def extract_all(self, video_path):
    timings = {}

    t0 = time.time()
    frames_bgr, frames_rgb = self._extract_frames_once(video_path)
    timings['frame_extraction'] = time.time() - t0

    # ... 각 스텝별 시간 측정 ...

    logger.info(f"Timing breakdown: {timings}")
    return features
```

#### 7-2. 실패 시 재시도

```python
def _extract_with_retry(self, func, *args, max_retries=2):
    for attempt in range(max_retries + 1):
        try:
            return func(*args)
        except Exception as e:
            if attempt == max_retries:
                logger.error(f"Failed after {max_retries} retries: {e}")
                return None
            logger.warning(f"Retry {attempt + 1}: {e}")
```

---

## 구현 우선순위

| 우선순위 | 작업 | 예상 효과 | 난이도 |
|----------|------|----------|--------|
| 🔴 High | Frame/Audio Reuse | 5-8초 절약 | 낮음 |
| 🔴 High | ThreadPool 병렬화 | 8-12초 절약 | 중간 |
| 🔴 High | Whisper 해시 캐시 | 10-15초 (반복 시) | 낮음 |
| 🟡 Medium | PyAV 디코딩 | 2-5초 절약 | 중간 |
| 🟡 Medium | ArcFace 배치 처리 | 3-5초 절약 | 중간 |
| 🟢 Low | NaN 보간 벡터화 | 0.5-1초 절약 | 낮음 |
| 🟢 Low | 타이밍 로그 | 디버깅 용이 | 낮음 |
| 🟢 Low | 재시도 로직 | 안정성 향상 | 낮음 |

---

## 수정 대상 파일

| 파일 | 수정 내용 |
|------|----------|
| `unified_feature_extractor.py` | Frame/Audio Reuse, ThreadPool, 캐시 |
| `hybrid_pipeline.py` | 캐시 경로 설정 |
| `enhanced_mar_extractor.py` | 배치 처리 옵션 (선택) |
| `arcface_extractor.py` | 배치 처리 메서드 추가 |

---

## 예상 결과

```
Before: 30-60초/비디오
After:  15-25초/비디오 (첫 실행)
        5-10초/비디오 (캐시 히트 시)

개선율: 50-80%
```

---

## 테스트 계획

1. `test_hybrid_pipeline.py`로 기존 기능 정상 동작 확인
2. 5개 샘플 비디오로 처리 시간 비교 (Before/After)
3. GPU 메모리 사용량 모니터링 (nvidia-smi)
4. 캐시 히트/미스 로그 확인