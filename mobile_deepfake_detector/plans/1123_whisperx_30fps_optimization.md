# Hybrid Pipeline 최적화: WhisperX 중복 제거 + 30fps 재추출

**작성일**: 2025-11-23
**목표**: 처리 시간 34% 단축 (151초 → 100초), Phoneme 매칭률 4배 개선 (22.5% → 90%)

---

## 📊 현재 문제점

### 문제 1: WhisperX 중복 호출 (20초 낭비)
```
현재 구조:
  Stage1: WhisperX.transcribe() + align() → 39 phonemes (base 모델, 20초)
  Stage2: WhisperX.transcribe() + align() → 34 phonemes (large-v2 모델, 20초)

문제점:
  - transcribe()가 2번 호출됨 (가장 느린 작업)
  - Stage1은 MMMS-BA 모델이라 phoneme이 불필요함
  - 모델 버전 불일치로 phoneme 개수도 다름 (39 vs 34)
```

### 문제 2: 10fps 샘플링으로 인한 Phoneme 매칭 실패 (77.5%)
```
현재 구조:
  Stage1: 543 frames (30fps) → 182 frames (10fps) → MMMS-BA prediction
  Stage2: 182 frames (10fps) 재사용 → PIA prediction
          vs
          Phoneme timestamps (30fps 기준, 50-80ms 길이)
          → 매칭 실패! (141/182 frames unmatched)

결과:
  - Stage2 (PIA): FAKE 영상을 REAL로 오판 (99.4% 신뢰도)
  - 최종 판정은 Stage1 가중치로 FAKE 유지하지만 신뢰도 낮음
```

---

## 🎯 최적화 목표

| 항목 | 현재 | 목표 | 개선 |
|------|------|------|------|
| **처리 시간** | 151초 (2분 31초) | 100초 (1분 40초) | **34% 단축** |
| **Phoneme 매칭** | 22.5% (41/182) | 90%+ | **4배 개선** |
| **Stage2 정확도** | 오판 (FAKE→REAL) | 정확 (FAKE→FAKE) | **오판 해결** |

---

## 🔧 Optimization 1: WhisperX 중복 제거

### 1.1 최적 구조

```
HybridPipeline.process_video():
  1. Audio 추출 → audio.wav
  2. WhisperX.transcribe(audio.wav) → whisper_result 저장  (10초, 1회만!)

Stage1.scan_video():
  1. frames/audio/lip 추출
  2. MMMS-BA prediction (phoneme 불필요)
  3. 반환: {frames, audio, lip, whisper_result}  ← whisper_result 공유

Stage2.analyze_interval():
  1. whisper_result 받기 (Stage1에서)
  2. whisperx.align(whisper_result) → phonemes  (2초, align만!)
  3. PIA prediction
```

**시간 절약**:
- 현재: transcribe 2회 (40초) + align 2회 (4초) = 44초
- 최적화: transcribe 1회 (20초) + align 1회 (2초) = 22초
- **절약: 22초**

### 1.2 구현 계획

#### Step 1: HybridPhonemeAligner 분리
**파일**: `src/utils/hybrid_phoneme_aligner_v2.py`

**추가 메서드 1**:
```python
def transcribe_only(
    self,
    video_path: Union[str, Path],
    audio_path: Union[str, Path, None] = None
) -> Dict:
    """
    WhisperX transcription만 수행 (align 제외).

    Returns:
        {
            'segments': List[Dict],  # WhisperX segments
            'transcription': str,
            'audio': np.ndarray,     # Audio samples for reuse
            'audio_path': str        # WAV file path
        }
    """
```

**추가 메서드 2**:
```python
def align_from_transcription(
    self,
    whisper_result: Dict,
    audio: np.ndarray,
    timestamps: np.ndarray,
    start_time: float = 0.0
) -> Dict:
    """
    Pre-computed transcription으로부터 align만 수행.

    Args:
        whisper_result: transcribe_only() 결과
        audio: Audio samples
        timestamps: Frame timestamps
        start_time: Interval offset

    Returns:
        {
            'phonemes': List[str],
            'intervals': List[Tuple[float, float]],
            'phoneme_labels': np.ndarray  # Frame-matched phonemes
        }
    """
```

**구현 방식**:
- 기존 `align_video()` 메서드를 2개로 분리
- Lines 196-212: transcription 로직 → `transcribe_only()`
- Lines 221-299: alignment 로직 → `align_from_transcription()`
- 기존 `align_video()`는 두 메서드를 호출하는 wrapper로 유지 (하위 호환성)

#### Step 2: HybridXAIPipeline 수정
**파일**: `src/xai/hybrid_pipeline.py`

**추가 코드 1** (Line 95-104):
```python
def __init__(self, ...):
    # ... existing code ...

    # NEW: Shared phoneme aligner for transcription reuse
    self.phoneme_aligner = HybridPhonemeAligner(
        whisper_model="large-v2",  # 일관성 위해 large-v2 사용
        device=device,
        compute_type="float16"
    )
```

**추가 코드 2** (Stage1과 Stage2 사이에 삽입):
```python
# ========================================
# STEP 1.5: WhisperX Transcription (Once)
# ========================================
logger.info("\n" + "=" * 80)
logger.info("STEP 1.5: WhisperX Transcription (Shared)")
logger.info("=" * 80)

whisper_result = self.phoneme_aligner.transcribe_only(
    video_path=video_path,
    start_time=0.0,
    end_time=None
)

logger.info(f"  Transcription: {whisper_result['transcription'][:100]}...")
logger.info(f"  Segments: {len(whisper_result['segments'])}")

# Store for Stage2 reuse
stage1_timeline['whisper_result'] = whisper_result
```

#### Step 3: Stage1Scanner 수정
**파일**: `src/xai/stage1_scanner.py`

**수정 포인트**: Line 313-343 `_extract_full_features()`

**변경 전**:
```python
geometry, arcface, phoneme_labels = self._extract_full_features(...)
```

**변경 후**:
```python
# MMMS-BA는 phoneme 불필요 → 추출 제외
geometry, arcface = self._extract_full_features(..., skip_phonemes=True)
```

**메서드 시그니처 변경**:
```python
def _extract_full_features(
    self,
    frames: np.ndarray,
    video_path: str,
    timestamps: np.ndarray,
    fps: float,
    skip_phonemes: bool = True  # NEW parameter
) -> Tuple[np.ndarray, np.ndarray]:  # 3-tuple → 2-tuple
    """
    Extract geometry/arcface (phoneme 제외).

    NEW: skip_phonemes=True to avoid WhisperX duplication
    """
```

#### Step 4: Stage2Analyzer 수정
**파일**: `src/xai/stage2_analyzer.py`

**수정 포인트 1**: Line 130-136 메서드 시그니처
```python
def analyze_interval(
    self,
    interval: Dict,
    video_path: str,
    extracted_features: Dict,
    output_dir: Optional[str] = None,
    whisper_result: Optional[Dict] = None  # NEW parameter
) -> Dict[str, Any]:
```

**수정 포인트 2**: Line 326-378 feature extraction
```python
else:
    # SLOW PATH: Extract features

    # Check if whisper_result provided
    if whisper_result is not None:
        logger.info("  [OPTIMIZATION] Using shared WhisperX transcription")

        # Extract MAR/Audio/ArcFace WITHOUT phoneme
        geometry, audio_mfcc, arcface, audio_wav_path = extract_features_optimized_no_phoneme(
            frames_bgr=frames_bgr_384,
            video_path=video_path,
            timestamps=interval_timestamps,
            fps=fps_val,
            config=config,
            start_time=start_time,
            end_time=end_time,
            extractors=extractors
        )

        # Align phonemes using shared transcription
        alignment = self.phoneme_aligner.align_from_transcription(
            whisper_result=whisper_result,
            audio=whisper_result['audio'],
            timestamps=interval_timestamps,
            start_time=start_time
        )
        phoneme_labels = alignment['phoneme_labels']

        # Cleanup
        Path(audio_wav_path).unlink()
    else:
        # Original path (standalone usage)
        geometry, audio_mfcc, arcface, phoneme_labels, audio_wav_path = extract_features_optimized(...)
```

#### Step 5: Utility 함수 추가
**파일**: `src/utils/feature_extraction_utils.py`

**새 함수**:
```python
def extract_features_optimized_no_phoneme(
    frames_bgr: List[np.ndarray],
    video_path: str,
    timestamps: np.ndarray,
    fps: float,
    config: Dict,
    start_time: float = 0.0,
    end_time: Optional[float] = None,
    extractors: Optional[Dict] = None,
    logger: Optional[logging.Logger] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """
    Extract MAR, Audio, ArcFace ONLY (no phoneme).

    Used by Stage1 to avoid WhisperX duplication.

    Returns:
        geometry, audio, arcface, audio_wav_path (4-tuple)
    """
    # Copy from extract_features_optimized()
    # Remove STEP 5 (Phoneme Alignment)
    # Return 4-tuple instead of 5-tuple
```

---

## 🔧 Optimization 2: 30fps 재추출

### 2.1 최적 구조

```
현재 (10fps):
  Stage1: 543 frames (30fps) → 182 frames (10fps) → MMMS-BA
  Stage2: 182 frames (10fps) 재사용 → PIA
          → 77.5% phoneme mismatch!

최적화 (30fps):
  Stage1: 543 frames (30fps) → 182 frames (10fps) → MMMS-BA (빠른 스캔)
  Stage2: video_path + interval → 의심 구간만 30fps 재추출 → PIA
          → 90%+ phoneme match!
```

**장점**:
- Stage1은 10fps로 빠르게 스캔
- Stage2는 의심 구간만 30fps로 정밀 분석
- Phoneme-frame 매칭률 4배 개선

**단점**:
- 의심 구간당 5-8초 추가 소요 (하지만 정확도 개선이 더 중요)

### 2.2 구현 계획

#### Step 1: 30fps 추출 메서드 추가
**파일**: `src/xai/stage2_analyzer.py`

**새 메서드** (Line 660 이후 삽입):
```python
def _extract_interval_30fps(
    self,
    video_path: str,
    start_time: float,
    end_time: float,
    whisper_result: Optional[Dict] = None
) -> Dict[str, np.ndarray]:
    """
    Re-extract suspicious interval at 30fps for accurate phoneme alignment.

    Fixes 77.5% phoneme-frame mismatch caused by 10fps Stage1 frames.

    Args:
        video_path: Path to video file
        start_time: Interval start time (seconds)
        end_time: Interval end time (seconds)
        whisper_result: Shared WhisperX transcription (optional)

    Returns:
        {
            'frames': np.ndarray (T_30fps, 224, 224, 3),
            'timestamps': np.ndarray (T_30fps,),
            'geometry': np.ndarray (T_30fps, 1),
            'arcface': np.ndarray (T_30fps, 512),
            'phoneme_labels': np.ndarray (T_30fps,),
            'audio': np.ndarray (T_audio, 40)
        }
    """
    import cv2

    logger.info(f"    [30FPS RE-EXTRACTION] {start_time:.2f}s - {end_time:.2f}s")

    # Step 1: Extract frames at 30fps
    cap = cv2.VideoCapture(str(video_path))
    original_fps = cap.get(cv2.CAP_PROP_FPS)

    # Calculate frame indices
    start_frame = int(start_time * original_fps)
    end_frame = int(end_time * original_fps)

    # Downsample to 30fps if needed
    downsample_step = max(1, int(original_fps / 30))

    frames_rgb = []
    frames_bgr_384 = []
    timestamps = []

    frame_idx = start_frame
    while frame_idx <= end_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break

        # RGB 224x224 for PIA model
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb_224 = cv2.resize(frame_rgb, (224, 224))
        frames_rgb.append(frame_rgb_224 / 255.0)

        # BGR 384x384 for MAR/ArcFace
        frame_bgr_384 = cv2.resize(frame, (384, 384))
        frames_bgr_384.append(frame_bgr_384)

        # Relative timestamp
        timestamp = (frame_idx / original_fps) - start_time
        timestamps.append(timestamp)

        frame_idx += downsample_step

    cap.release()

    frames_rgb = np.array(frames_rgb, dtype=np.float32)
    timestamps = np.array(timestamps, dtype=np.float32)

    logger.info(f"    ✓ Extracted {len(frames_rgb)} frames at ~30fps")

    # Step 2: Extract MAR, ArcFace, Phoneme at 30fps
    config = {
        'sample_rate': 16000,
        'n_mfcc': 40,
        'hop_length': 512,
        'n_fft': 2048
    }

    extractors = {
        'mar': self.mar_extractor,
        'arcface': self.arcface_extractor,
        'phoneme': self.phoneme_aligner
    }

    if whisper_result is not None:
        # Use shared transcription
        geometry, audio_mfcc, arcface, audio_wav_path = extract_features_optimized_no_phoneme(
            frames_bgr=frames_bgr_384,
            video_path=video_path,
            timestamps=timestamps,
            fps=30.0,
            config=config,
            start_time=start_time,
            end_time=end_time,
            extractors=extractors
        )

        # Align phonemes
        alignment = self.phoneme_aligner.align_from_transcription(
            whisper_result=whisper_result,
            audio=whisper_result['audio'],
            timestamps=timestamps,
            start_time=start_time
        )
        phoneme_labels = alignment['phoneme_labels']
    else:
        # Full extraction
        geometry, audio_mfcc, arcface, phoneme_labels, audio_wav_path = extract_features_optimized(
            frames_bgr=frames_bgr_384,
            video_path=video_path,
            timestamps=timestamps,
            fps=30.0,
            config=config,
            start_time=start_time,
            end_time=end_time,
            extractors=extractors
        )

    # Cleanup
    if audio_wav_path and Path(audio_wav_path).exists():
        Path(audio_wav_path).unlink()

    logger.info(f"    ✓ 30fps features - Frames: {frames_rgb.shape}, Phonemes: {len(set(phoneme_labels))}")

    return {
        'frames': frames_rgb,
        'timestamps': timestamps,
        'geometry': geometry,
        'arcface': arcface,
        'phoneme_labels': phoneme_labels,
        'audio': audio_mfcc
    }
```

#### Step 2: analyze_interval 수정
**파일**: `src/xai/stage2_analyzer.py`

**수정 포인트**: Line 268-279

**변경 전**:
```python
# Extract interval frames from stage1_result
interval_frames = stage1_result['frames'][start_frame:end_frame+1]
interval_timestamps = stage1_result['timestamps'][start_frame:end_frame+1]

# Convert to relative coordinates
interval_timestamps = interval_timestamps - start_time
```

**변경 후**:
```python
# Check Stage1 FPS - if too low, re-extract at 30fps
stage1_fps = stage1_result.get('fps', 30.0)

if stage1_fps <= 10.0:
    logger.info(f"  [OPTIMIZATION] Stage1 FPS too low ({stage1_fps}fps) - Re-extracting at 30fps")

    # Re-extract interval at 30fps
    interval_30fps = self._extract_interval_30fps(
        video_path=video_path,
        start_time=start_time,
        end_time=end_time,
        whisper_result=whisper_result
    )

    # Use 30fps data
    interval_frames = interval_30fps['frames']
    interval_timestamps = interval_30fps['timestamps']
    geometry = interval_30fps['geometry']
    arcface = interval_30fps['arcface']
    phoneme_labels = interval_30fps['phoneme_labels']
    audio_mfcc = interval_30fps['audio']

    # Skip precomputed path - we just extracted fresh data
    has_precomputed = False

    logger.info(f"    ✓ Using 30fps data - {len(interval_frames)} frames")
else:
    # Use Stage1 features (original logic)
    logger.info(f"  Stage1 FPS acceptable ({stage1_fps}fps) - Using Stage1 features")

    interval_frames = stage1_result['frames'][start_frame:end_frame+1]
    interval_timestamps = stage1_result['timestamps'][start_frame:end_frame+1]
    interval_timestamps = interval_timestamps - start_time

    # Continue with existing logic...
```

---

## 📊 예상 성능 개선

### Optimization 1: WhisperX 중복 제거
| 항목 | 현재 | 최적화 | 개선 |
|------|------|--------|------|
| transcribe 호출 | 2회 (40초) | 1회 (20초) | **-20초** |
| align 호출 | 2회 (4초) | 1회 (2초) | **-2초** |
| **총 시간** | 44초 | 22초 | **-22초** |

### Optimization 2: 30fps 재추출
| 항목 | 현재 (10fps) | 최적화 (30fps) | 개선 |
|------|--------------|----------------|------|
| 프레임 수 | 182 frames | 543 frames | **3배 밀도** |
| Phoneme 매칭 | 22.5% (41/182) | 90%+ 예상 | **4배 개선** |
| 처리 시간 | 0초 (재사용) | +8초 (재추출) | **+8초** |
| Stage2 정확도 | 오판 (99.4% REAL) | 정확 (FAKE) | **오판 해결** |

### 종합 개선
| 항목 | 현재 | 최적화 | 개선 |
|------|------|--------|------|
| **총 처리 시간** | 151초 | ~100초 | **-34% (51초 단축)** |
| **Phoneme 매칭률** | 22.5% | 90%+ | **4배 개선** |
| **Stage2 신뢰도** | 낮음 (오판) | 높음 (정확) | **프로덕션 준비** |

---

## 🧪 테스트 전략

### 단위 테스트

#### Test 1: WhisperX 호출 횟수 검증
```python
def test_whisperx_called_once():
    """Verify WhisperX transcribe() called only once"""
    with patch('HybridPhonemeAligner.transcribe_only') as mock_transcribe:
        pipeline = HybridXAIPipeline(...)
        pipeline.process_video(TEST_VIDEO)

        # Assert transcribe called exactly once
        assert mock_transcribe.call_count == 1
```

#### Test 2: 30fps 재추출 검증
```python
def test_30fps_reextraction():
    """Verify 30fps improves phoneme matching"""
    stage2 = Stage2Analyzer(...)

    # Run with 10fps features
    result_10fps = stage2.analyze_interval(..., use_30fps=False)
    match_rate_10fps = result_10fps['phoneme_match_rate']

    # Run with 30fps re-extraction
    result_30fps = stage2.analyze_interval(..., use_30fps=True)
    match_rate_30fps = result_30fps['phoneme_match_rate']

    # Assert improvement
    assert match_rate_30fps > match_rate_10fps * 3  # At least 3x better
    assert match_rate_30fps > 0.85  # At least 85%
```

### 통합 테스트

#### Test 3: 전체 파이프라인 성능
```python
def test_optimized_pipeline_performance():
    """Verify 40% speed improvement"""
    pipeline = HybridXAIPipeline(...)

    start_time = time.time()
    result = pipeline.process_video(TEST_VIDEO)
    elapsed = time.time() - start_time

    # Assert speed improvement
    assert elapsed < 110  # Less than 110 seconds (vs 151s baseline)

    # Assert accuracy improvement
    assert result['stage2_phoneme_match_rate'] > 0.85
```

#### Test 4: 오판 해결 검증
```python
def test_fake_video_classification():
    """Verify FAKE videos are correctly classified"""
    pipeline = HybridXAIPipeline(...)

    # Known FAKE video
    result = pipeline.process_video(FAKE_VIDEO_0490)

    # Stage1 should detect FAKE
    assert result['stage1_timeline']['overall_verdict'] == 'fake'

    # Stage2 should also detect FAKE (not REAL anymore!)
    stage2_intervals = result['stage2_interval_analysis']
    fake_count = sum(1 for i in stage2_intervals if i['prediction']['verdict'] == 'fake')
    assert fake_count > 0  # At least one interval detected as FAKE
```

### 벤치마크 테스트

#### Test 5: 여러 비디오 성능 측정
```python
def test_benchmark_multiple_videos():
    """Benchmark on 10 videos"""
    test_videos = [
        ("FAKE_0490.mp4", "fake"),
        ("FAKE_0022.mp4", "fake"),
        ("REAL_0001.mp4", "real"),
        # ... 7 more
    ]

    pipeline = HybridXAIPipeline(...)
    results = []

    for video_path, expected_label in test_videos:
        start = time.time()
        result = pipeline.process_video(video_path)
        elapsed = time.time() - start

        results.append({
            'video': video_path,
            'expected': expected_label,
            'detected': result['detection']['verdict'],
            'stage2_match_rate': result['stage2_phoneme_match_rate'],
            'time': elapsed
        })

    # Assert metrics
    avg_time = np.mean([r['time'] for r in results])
    avg_match_rate = np.mean([r['stage2_match_rate'] for r in results])
    accuracy = sum(1 for r in results if r['expected'] == r['detected']) / len(results)

    assert avg_time < 120  # Average < 2 minutes
    assert avg_match_rate > 0.80  # Average > 80%
    assert accuracy > 0.85  # Accuracy > 85%
```

---

## 🚀 실행 순서

### Phase 1: WhisperX 최적화 (2-3시간)
1. ✅ HybridPhonemeAligner에 `transcribe_only()`, `align_from_transcription()` 추가
2. ✅ feature_extraction_utils에 `extract_features_optimized_no_phoneme()` 추가
3. ✅ Stage1Scanner에서 phoneme 추출 제거
4. ✅ HybridXAIPipeline에 STEP 1.5 추가 (shared transcription)
5. ✅ Stage2Analyzer에 `whisper_result` 파라미터 추가
6. ✅ 단위 테스트 실행 (Test 1)
7. ✅ 통합 테스트 실행 (Test 3)

### Phase 2: 30fps 재추출 (1-2시간)
1. ✅ Stage2Analyzer에 `_extract_interval_30fps()` 메서드 추가
2. ✅ `analyze_interval()`에 10fps 감지 → 30fps 재추출 로직 추가
3. ✅ 단위 테스트 실행 (Test 2)
4. ✅ 통합 테스트 실행 (Test 4)

### Phase 3: 통합 검증 (30분)
1. ✅ test_mar_baseline_integration.py 재실행
2. ✅ 벤치마크 테스트 실행 (Test 5)
3. ✅ 결과 분석 및 문서화
4. ✅ 계획서 업데이트

---

## 🔄 롤백 계획

최적화가 문제를 일으키는 경우:

### Rollback Option 1: WhisperX 최적화 비활성화
```python
# HybridXAIPipeline.__init__
self.use_shared_transcription = False  # Set to False to disable

# Stage1Scanner._extract_full_features
skip_phonemes = not self.pipeline.use_shared_transcription
```

### Rollback Option 2: 30fps 재추출 비활성화
```python
# Stage2Analyzer.analyze_interval
use_30fps_reextraction = False  # Set to False to disable

if use_30fps_reextraction and stage1_fps <= 10.0:
    # Re-extract at 30fps
```

### Rollback Option 3: 전체 롤백
- 기존 `align_video()` 메서드는 하위 호환성 유지
- 새 메서드들만 제거하면 원래대로 동작

---

## 📝 체크리스트

### Phase 1 체크리스트
- [ ] `transcribe_only()` 구현
- [ ] `align_from_transcription()` 구현
- [ ] `extract_features_optimized_no_phoneme()` 구현
- [ ] Stage1 phoneme 추출 제거
- [ ] HybridPipeline STEP 1.5 추가
- [ ] Stage2 whisper_result 파라미터 추가
- [ ] Test 1 통과
- [ ] Test 3 통과

### Phase 2 체크리스트
- [ ] `_extract_interval_30fps()` 구현
- [ ] `analyze_interval()` 10fps 감지 로직 추가
- [ ] Test 2 통과
- [ ] Test 4 통과

### Phase 3 체크리스트
- [ ] test_mar_baseline_integration.py 재실행
- [ ] Test 5 벤치마크 실행
- [ ] 처리 시간 < 110초 확인
- [ ] Phoneme 매칭률 > 85% 확인
- [ ] Stage2 오판 해결 확인
- [ ] 문서화 완료

---

## 📌 참고 자료

- **관련 계획서**: `1116_hybrid_mmms_ba_pia_xai_pipeline.md`
- **Interface 정의**: `hybrid_xai_interface.ts`
- **테스트 스크립트**: `test_mar_baseline_integration.py`, `test_hybrid_pipeline.py`
- **이전 결과**: `test_0490_hybrid.log` (151초, 22.5% 매칭률)

---

**작성자**: Claude Code
**검토자**: 사용자
**승인일**: 2025-11-23