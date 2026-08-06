"""
Optimized Parallel Preprocessing for Korean Deepfake Detection (PIA Full-Frame)

OPTIMIZATIONS:
1. Frame Reuse Architecture (비디오 디코딩 1회만)
2. Audio Reuse (MFCC + Phoneme alignment에 동일 WAV 재사용, ~8초 절약)
3. Whisper base 모델 (large-v3 → base, ~25초 절약, -1.5GB VRAM)
4. MAR + Audio 병렬 실행 (CPU ThreadPool)
5. ArcFace 단독 실행 (GPU 안전)

Expected Speed:
- Baseline: 128s/video (98s preprocessing + 70s phoneme alignment)
- After Frame Reuse: 45-50s/video (50% faster)
- After Audio Reuse + Whisper base: ~72-87s/video (33% faster)
- Total Improvement: ~31-44% faster than baseline

Author: Deepfake Detection Team
Created: 2025-11-20 (Optimized)
"""

import sys
import gc
import json
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, List
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

# Setup paths
sys.path.insert(0, str(Path(__file__).parent / "mobile_deepfake_detector"))

from src.data.preprocessing import (
    AudioPreprocessor,
    VideoPreprocessor,
    match_phoneme_to_frames
)
from src.utils.hybrid_phoneme_aligner_v2 import HybridPhonemeAligner

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


def process_single_video_optimized(args):
    """
    OPTIMIZED: Frame Reuse Architecture

    비디오를 한 번만 디코딩하고 메모리에 캐싱하여 모든 추출기가 공유

    Architecture:
    ┌─────────────────────────────────────────────────────────┐
    │ STEP 1: Decode Video ONCE                               │
    │   - Read frames at frame_indices                        │
    │   - raw_frames_384: (T, 384, 384, 3) for MAR/ArcFace   │
    │   - processed_frames_224: (T, 224, 224, 3) for training│
    │   Memory: ~132MB per video                              │
    └─────────────────────────────────────────────────────────┘
              ↓
    ┌─────────────────────────────────────────────────────────┐
    │ STEP 2: Parallel Execution (ThreadPool)                │
    │   Thread A: MAR(raw_frames_384)       [CPU]            │
    │   Thread B: Audio(video_path)         [CPU]            │
    │   → No GPU conflict, full CPU utilization              │
    └─────────────────────────────────────────────────────────┘
              ↓
    ┌─────────────────────────────────────────────────────────┐
    │ STEP 3: ArcFace Extraction (Isolated)                  │
    │   ArcFace(raw_frames_384)              [GPU]           │
    │   → Single GPU user, no VRAM conflict                  │
    └─────────────────────────────────────────────────────────┘
              ↓
    ┌─────────────────────────────────────────────────────────┐
    │ STEP 4: Lip + Phoneme (Sequential)                     │
    │   Lip(processed_frames_224)            [CPU]           │
    │   Phoneme(video_path)                  [CPU/GPU]       │
    └─────────────────────────────────────────────────────────┘

    Expected Speedup:
    - Before: 98s/video (비디오 디코딩 3회)
    - After: 45-50s/video (비디오 디코딩 1회)
    - Improvement: 40-50%

    Args:
        args: (idx, sample, base_path, config, output_dir)

    Returns:
        (success_dict, fail_dict): 성공/실패 정보
    """
    idx, sample, base_path, config, output_dir = args

    logger = logging.getLogger(__name__)
    video_id = sample['video_id']

    try:
        # ===== STEP 0: Video Validation =====
        # video_path is already complete in index JSON (includes full relative path)
        video_path = Path(sample['video_path'])

        if not video_path.exists():
            return None, {
                'idx': idx,
                'video_id': video_id,
                'reason': 'File not found'
            }

        # ===== STEP 1: Decode Video ONCE (Frame Reuse) =====
        logger.info(f"[OPTIMIZED] Processing {video_id}")
        logger.info(f"[STEP 1/5] Video decoding (1회만)...")

        import cv2
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            return None, {
                'idx': idx,
                'video_id': video_id,
                'reason': 'Cannot open video'
            }

        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames_in_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames_in_video / fps

        # Apply 60s max duration limit
        max_duration = config.get('max_duration', 60)
        if duration > max_duration:
            total_frames_in_video = int(max_duration * fps)
            duration = total_frames_in_video / fps  # Recalculate duration

        # Calculate target frames based on target_fps
        target_fps = config.get('target_fps', 5)
        target_frames = int(duration * target_fps)

        # Calculate uniform sampling indices
        if total_frames_in_video <= target_frames:
            frame_indices = list(range(total_frames_in_video))
        else:
            step = total_frames_in_video / target_frames
            frame_indices = [int(i * step) for i in range(target_frames)]

        num_frames = len(frame_indices)
        logger.info(f"  Video: {original_width}x{original_height}, {duration:.1f}s @ {fps:.1f} FPS")
        logger.info(f"  Sampling: {total_frames_in_video} → {num_frames} frames @ {target_fps} FPS")

        # Read frames ONCE (TWO versions for different purposes)
        raw_frames_384 = []  # 384×384 for MAR/ArcFace (optimal size, memory-efficient)
        processed_frames_224 = []  # 224×224 for training (normalized)

        for idx_frame in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx_frame)
            ret, frame = cap.read()

            if ret:
                # Center-crop to square (prevent aspect ratio distortion)
                crop_size = min(original_width, original_height)
                x_offset = (original_width - crop_size) // 2
                y_offset = (original_height - crop_size) // 2
                frame_cropped = frame[y_offset:y_offset+crop_size, x_offset:x_offset+crop_size]

                # Version 1: 384×384 for MAR/ArcFace (BGR format for cv2 compatibility)
                frame_384 = cv2.resize(frame_cropped, (384, 384))
                raw_frames_384.append(frame_384)

                # Version 2: 224×224 for training (RGB, normalized)
                frame_224_rgb = cv2.cvtColor(frame_cropped, cv2.COLOR_BGR2RGB)
                frame_224_resized = cv2.resize(frame_224_rgb, (224, 224))
                frame_224_normalized = frame_224_resized.astype(np.float32) / 255.0
                processed_frames_224.append(frame_224_normalized)
            else:
                # Frame read failed - use blank frame
                raw_frames_384.append(np.zeros((384, 384, 3), dtype=np.uint8))
                processed_frames_224.append(np.zeros((224, 224, 3), dtype=np.float32))

        cap.release()

        # Convert to numpy arrays
        raw_frames_384 = raw_frames_384  # Keep as list for extract_from_frames
        processed_frames_224 = np.array(processed_frames_224)  # (T, 224, 224, 3) float32

        memory_mb = sum(f.nbytes for f in raw_frames_384) / 1024 / 1024 + processed_frames_224.nbytes / 1024 / 1024
        logger.info(f"  ✓ Frames loaded: {num_frames} frames, memory: ~{memory_mb:.1f} MB")

        # Validation: Check minimum length
        if num_frames < 5:
            return None, {
                'idx': idx,
                'video_id': video_id,
                'reason': f'Too short (frames={num_frames})'
            }

        # ===== STEP 2: Parallel Execution (CPU tasks) =====
        logger.info(f"[STEP 2/5] Parallel execution (MAR + Audio)...")

        from src.utils.enhanced_mar_extractor import EnhancedMARExtractor

        # Initialize extractors (singleton pattern to avoid re-initialization)
        if not hasattr(process_single_video_optimized, 'mar_extractor'):
            process_single_video_optimized.mar_extractor = EnhancedMARExtractor()

        # Audio processor initialization
        audio_processor = AudioPreprocessor(
            sample_rate=config.get('sample_rate', 16000),
            n_mfcc=config.get('n_mfcc', 40),
            hop_length=config.get('hop_length', 512),
            n_fft=config.get('n_fft', 2048)
        )

        # ===== Audio Reuse Optimization: Extract WAV file once =====
        # This WAV file will be reused for both MFCC extraction and phoneme alignment
        # Savings: ~8 seconds per video (eliminates redundant FFmpeg call)
        logger.info(f"  → Extracting audio WAV (reusable)...")
        audio_wav_path = audio_processor.extract_audio_file(
            str(video_path),
            max_duration=max_duration
        )

        if audio_wav_path is None:
            return None, {
                'idx': idx,
                'video_id': video_id,
                'reason': 'Audio WAV extraction failed'
            }

        def extract_mar():
            """Thread A: MAR from pre-loaded frames"""
            try:
                mar_result = process_single_video_optimized.mar_extractor.extract_from_frames(
                    raw_frames_384,
                    fps=target_fps,
                    show_progress=False
                )
                geometry = np.array(mar_result['mar_vertical']).reshape(-1, 1)
                return geometry
            except Exception as e:
                logger.warning(f"MAR extraction failed: {e}")
                return np.zeros((num_frames, 1), dtype=np.float32)

        def extract_audio():
            """Thread B: Audio extraction with reused WAV"""
            try:
                audio = audio_processor.extract_audio(
                    str(video_path),
                    feature_type='mfcc',
                    max_duration=max_duration,
                    audio_file=audio_wav_path  # Audio Reuse: Pass pre-extracted WAV
                )
                if audio is None or audio.shape[0] < 10:
                    return None
                return audio
            except Exception as e:
                logger.warning(f"Audio extraction failed: {e}")
                return None

        # Execute in parallel (MAR + Audio simultaneously)
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_mar = executor.submit(extract_mar)
            future_audio = executor.submit(extract_audio)

            geometry = future_mar.result()
            audio = future_audio.result()

        # Validation
        if audio is None:
            return None, {
                'idx': idx,
                'video_id': video_id,
                'reason': 'Audio extraction failed'
            }

        logger.info(f"  ✓ MAR: shape={geometry.shape}, range=[{np.nanmin(geometry):.4f}, {np.nanmax(geometry):.4f}]")
        logger.info(f"  ✓ Audio: shape={audio.shape}")

        # ===== STEP 3: ArcFace Extraction (GPU - isolated) =====
        logger.info(f"[STEP 3/5] ArcFace extraction (GPU isolated)...")

        from src.utils.arcface_extractor import ArcFaceExtractor

        if not hasattr(process_single_video_optimized, 'arcface_extractor'):
            process_single_video_optimized.arcface_extractor = ArcFaceExtractor(
                device="cuda",
                model_name="buffalo_l",
                det_size=(320, 320)  # Smaller detection size for speed (640→320)
            )

        try:
            arcface = process_single_video_optimized.arcface_extractor.extract_from_frames(
                raw_frames_384,
                show_progress=False
            )

            zero_frames = np.sum(np.all(arcface == 0, axis=1))
            valid_frames = num_frames - zero_frames
            logger.info(f"  ✓ ArcFace: shape={arcface.shape}, valid={valid_frames}/{num_frames} ({valid_frames/num_frames:.1%})")
        except Exception as e:
            logger.warning(f"ArcFace extraction failed: {e}, using zeros")
            arcface = np.zeros((num_frames, 512), dtype=np.float32)

        # ===== STEP 4: Lip Extraction (CPU) =====
        logger.info(f"[STEP 4/5] Lip extraction from cached frames...")

        video_processor = VideoPreprocessor(
            target_fps=target_fps,
            max_frames=None,
            frame_size=tuple(config.get('frame_size', [224, 224])),
            max_duration=max_duration,
            min_duration=config.get('min_duration', 15)
        )

        try:
            lip_size = tuple(config.get('lip_size', [112, 112]))
            lip = video_processor.extract_lip_region(processed_frames_224, lip_size)
            logger.info(f"  ✓ Lip: shape={lip.shape}")
        except Exception as e:
            logger.warning(f"Lip extraction failed: {e}, using blank frames")
            lip = np.zeros((num_frames, 112, 112, 3), dtype=np.float32)

        # ===== STEP 5: Phoneme Alignment =====
        logger.info(f"[STEP 5/5] Phoneme alignment...")

        if not hasattr(process_single_video_optimized, 'aligner'):
            process_single_video_optimized.aligner = HybridPhonemeAligner(
                whisper_model="base",  # Optimized: large-v3 → base (10x faster, -1.5GB VRAM)
                device="cuda",
                compute_type="float16"
            )

        timestamps = np.array(frame_indices, dtype=np.float32) / fps

        try:
            # Audio Reuse: Pass pre-extracted WAV file to phoneme alignment
            alignment = process_single_video_optimized.aligner.align_video(
                str(video_path),
                audio_path=audio_wav_path  # Reuse the same WAV file
            )
            phoneme_intervals = [
                {'phoneme': p, 'start': s, 'end': e}
                for p, (s, e) in zip(alignment['phonemes'], alignment['intervals'])
            ]
            phoneme_labels = match_phoneme_to_frames(phoneme_intervals, timestamps)
            logger.info(f"  ✓ Phoneme: shape={phoneme_labels.shape}, unique={len(set(phoneme_labels))}")
        except Exception as e:
            logger.warning(f"Phoneme alignment failed: {e}")
            phoneme_labels = np.array(['<sil>'] * num_frames, dtype=object)

        # ===== STEP 6: Save Results =====
        output_path = output_dir / f"{idx:05d}.npz"

        np.savez_compressed(
            output_path,
            frames=processed_frames_224,
            audio=audio,
            lip=lip,
            arcface=arcface,
            geometry=geometry,
            phoneme_labels=phoneme_labels,
            timestamps=timestamps,
            label=1 if sample['label'] == 'fake' else 0,
            video_id=video_id
        )

        # Cleanup: Delete temporary audio WAV file
        if audio_wav_path and Path(audio_wav_path).exists():
            Path(audio_wav_path).unlink()

        success_dict = {
            'idx': idx,
            'output_path': str(output_path.relative_to(output_dir.parent)),
            'video_id': video_id,
            'label': sample['label'],
            'frames_count': processed_frames_224.shape[0],
            'audio_count': audio.shape[0]
        }

        logger.info(f"✅ Completed: {video_id}")

        # Force garbage collection
        gc.collect()

        return success_dict, None

    except Exception as e:
        logger.error(f"❌ Failed: {video_id} - {e}")
        return None, {
            'idx': idx,
            'video_id': sample.get('video_id', 'unknown'),
            'reason': str(e)
        }


def load_checkpoint(checkpoint_path: Path) -> Tuple[List, List, set]:
    """체크포인트 로드"""
    if checkpoint_path.exists():
        with open(checkpoint_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        successful = data.get('successful', [])
        failed = data.get('failed', [])
        processed_indices = set(data.get('processed_indices', []))

        return successful, failed, processed_indices

    return [], [], set()


def save_checkpoint(
    checkpoint_path: Path,
    successful: List,
    failed: List,
    processed_indices: set
):
    """체크포인트 저장"""
    with open(checkpoint_path, 'w', encoding='utf-8') as f:
        json.dump({
            'successful': successful,
            'failed': failed,
            'processed_indices': list(processed_indices)
        }, f, indent=2, ensure_ascii=False)


def preprocess_dataset_parallel(
    split: str = 'train',
    num_workers: int = None,
    resume: bool = True,
    max_videos: int = None
):
    """
    병렬 처리로 데이터셋 전처리 (OPTIMIZED with Frame Reuse)

    Args:
        split: 'train', 'val', 'test'
        num_workers: 병렬 작업 수 (None = CPU 코어 수 - 1, 권장: 2)
        resume: 이전 작업 재개 여부
        max_videos: 테스트용 최대 비디오 수 (None = 전체 처리)
    """
    print(f"\n{'='*80}")
    print(f"[OPTIMIZED] 병렬 전처리: {split.upper()} SPLIT")
    print(f"{'='*80}\n")

    # 워커 수 결정 (GPU 작업이 많으므로 2개 권장)
    if num_workers is None:
        num_workers = 2  # GPU bottleneck이므로 2개가 최적

    print(f"설정:")
    print(f"  - CPU 코어: {cpu_count()}개")
    print(f"  - 병렬 작업자: {num_workers}개 (GPU 최적화)")
    print(f"  - 최적화: Frame Reuse (비디오 디코딩 1회)")
    print(f"  - 예상 속도: 40-50s/video (기존 대비 50% 개선)")
    print()

    # 경로 설정
    base_path = Path("real_deepfake_dataset/003.딥페이크/1.Training")
    index_file = Path(f"preprocessed_data_real/{split}_index.json")
    output_dir = Path(f"F:/preprocessed_data_pia_optimized/{split}")  # 최적화 버전 전용 경로
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = Path(f"F:/preprocessed_data_pia_optimized/{split}_checkpoint.json")

    # 인덱스 로드
    print(f"[1/5] 인덱스 로드: {index_file}")
    with open(index_file, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    print(f"  - 총 샘플: {len(samples)}개")

    # 체크포인트 로드
    successful, failed, processed_indices = [], [], set()
    if resume and checkpoint_path.exists():
        successful, failed, processed_indices = load_checkpoint(checkpoint_path)
        print(f"\n[체크포인트 복구]")
        print(f"  - 이미 처리됨: {len(processed_indices)}개")
        print(f"  - 성공: {len(successful)}개")
        print(f"  - 실패: {len(failed)}개")

    # 처리할 샘플 필터링
    samples_to_process = [
        (idx, sample) for idx, sample in enumerate(samples)
        if idx not in processed_indices
    ]

    # 테스트용 최대 개수 제한
    if max_videos is not None and len(samples_to_process) > max_videos:
        print(f"  [TEST] 테스트 모드: {len(samples_to_process)}개 중 {max_videos}개만 처리")
        samples_to_process = samples_to_process[:max_videos]

    if not samples_to_process:
        print("\n모든 샘플이 이미 처리되었습니다!")
        return successful, failed

    print(f"  - 처리 대기: {len(samples_to_process)}개")

    # Config 설정
    config = {
        'target_fps': 5,  # 5 FPS sampling
        'max_frames': None,  # Full-frame extraction
        'frame_size': [224, 224],
        'max_duration': 60,
        'min_duration': 15,
        'sample_rate': 16000,
        'n_mfcc': 40,
        'hop_length': 512,
        'n_fft': 2048,
        'lip_size': [112, 112]
    }

    # 작업 목록 생성
    tasks = [
        (idx, sample, str(base_path), config, output_dir)
        for idx, sample in samples_to_process
    ]

    print(f"\n[2/5] 병렬 처리 시작...")
    print(f"  - Workers: {num_workers}개")
    print(f"  - 처리할 샘플: {len(tasks)}개")
    print()

    # 병렬 처리
    try:
        with Pool(processes=num_workers) as pool:
            results = []

            with tqdm(total=len(tasks), desc="Processing", unit="video") as pbar:
                for result in pool.imap_unordered(process_single_video_optimized, tasks):
                    results.append(result)

                    success, fail = result
                    if success:
                        successful.append(success)
                        processed_indices.add(success['idx'])
                    if fail:
                        failed.append(fail)
                        processed_indices.add(fail['idx'])

                    # 매 비디오마다 체크포인트 저장
                    save_checkpoint(checkpoint_path, successful, failed, processed_indices)

                    pbar.update(1)

        print(f"\n[3/5] 처리 완료!")
        print(f"  - 성공: {len(successful)}개")
        print(f"  - 실패: {len(failed)}개")

        if failed:
            print(f"\n실패한 샘플:")
            for fail in failed:
                print(f"  - {fail['video_id']}: {fail['reason']}")

        return successful, failed

    except KeyboardInterrupt:
        print("\n\n[중단됨] 체크포인트가 저장되었습니다.")
        print(f"  - 처리 완료: {len(processed_indices)}개")
        print(f"  - 재시작 시 이어서 진행됩니다.")
        return successful, failed


def main():
    """메인 함수"""
    import argparse

    parser = argparse.ArgumentParser(description='Optimized Parallel Preprocessing')
    parser.add_argument('--split', type=str, default='train',
                        choices=['train', 'val', 'test', 'all'],
                        help='Split to preprocess')
    parser.add_argument('--workers', type=int, default=2,
                        help='Number of parallel workers (default: 2, optimal for GPU)')
    parser.add_argument('--no-resume', action='store_true',
                        help='Start fresh (ignore checkpoint)')
    parser.add_argument('--max-videos', type=int, default=None,
                        help='Max videos for testing')
    parser.add_argument('--status', action='store_true',
                        help='Show preprocessing status')

    args = parser.parse_args()

    # Status check
    if args.status:
        for split in ['train', 'val', 'test']:
            checkpoint_path = Path(f"F:/preprocessed_data_pia_optimized/{split}_checkpoint.json")
            if checkpoint_path.exists():
                successful, failed, processed_indices = load_checkpoint(checkpoint_path)
                print(f"\n{split.upper()}:")
                print(f"  처리 완료: {len(processed_indices)}개")
                print(f"  성공: {len(successful)}개")
                print(f"  실패: {len(failed)}개")
            else:
                print(f"\n{split.upper()}: 아직 시작 안 함")
        return

    # Process splits
    if args.split == 'all':
        splits = ['train', 'val', 'test']
    else:
        splits = [args.split]

    for split in splits:
        print(f"\n{'='*80}")
        print(f"Processing: {split.upper()}")
        print(f"{'='*80}")

        preprocess_dataset_parallel(
            split=split,
            num_workers=args.workers,
            resume=not args.no_resume,
            max_videos=args.max_videos
        )


if __name__ == "__main__":
    main()