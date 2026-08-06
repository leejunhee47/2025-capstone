"""
전체 데이터셋 재전처리 (기존 1,162개 + 새 186개 REAL)

구조:
preprocessed_mmms-ba/
  ├── real/
  │   ├── 00000.npz
  │   ├── 00001.npz
  │   └── ...
  └── fake/
      ├── 00000.npz
      ├── 00001.npz
      └── ...

사용법:
  python preprocess_full_dataset.py --workers 4
  python preprocess_full_dataset.py --checkpoint 100
"""
import sys
import json
import argparse
from pathlib import Path
from tqdm import tqdm
import numpy as np
import logging
from multiprocessing import Pool, cpu_count
from functools import partial
import gc

# Add paths
sys.path.insert(0, str(Path(__file__).parent / "mobile_deepfake_detector"))
from src.data.preprocessing import ShortsPreprocessor

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def get_all_video_paths():
    """
    기존 index JSON + 새 186개 REAL 경로 수집

    Returns:
        (real_videos, fake_videos): 경로 리스트
    """
    base_path = Path("E:/capstone")

    # 기존 index JSON에서 경로 추출
    real_videos = []
    fake_videos = []

    for split in ['train', 'val', 'test']:
        index_file = base_path / f"preprocessed_data_real/{split}_index.json"
        with open(index_file, 'r', encoding='utf-8') as f:
            samples = json.load(f)

        for sample in samples:
            video_path = base_path / sample['video_path']

            if sample['label'] == 'real':
                real_videos.append(video_path)
            else:
                fake_videos.append(video_path)

    logger.info(f"Loaded from index: {len(real_videos)} REAL, {len(fake_videos)} FAKE")

    # 새 186개 REAL 추가
    new_real_dir = Path(r"F:\real_deepfake_dataset\003.딥페이크\1.Training\원천데이터\train_탐지방해\원본영상\03_원본영상\03_원본영상")
    new_real_videos = list(new_real_dir.glob("*.mp4"))

    logger.info(f"Found new REAL videos: {len(new_real_videos)}")

    real_videos.extend(new_real_videos)

    logger.info(f"Total: {len(real_videos)} REAL, {len(fake_videos)} FAKE")

    return real_videos, fake_videos


def process_single_video(args):
    """
    단일 비디오 전처리 (멀티프로세싱용)

    Args:
        args: (video_path, output_path, config)

    Returns:
        (success, video_path): 성공 여부와 경로
    """
    video_path, output_path, config = args

    try:
        # Preprocessor 초기화
        preprocessor = ShortsPreprocessor(config)

        # 전처리
        result = preprocessor.process_video(
            str(video_path),
            extract_audio=True,
            extract_lip=True
        )

        # 유효성 검증
        if result['frames'] is None or result['audio'] is None or result['lip'] is None:
            return False, video_path

        # 최소 길이 확인
        if result['frames'].shape[0] < 5 or result['audio'].shape[0] < 10:
            return False, video_path

        # NPZ 저장 (label은 폴더 구조로 구분되므로 저장 안 함)
        np.savez_compressed(
            output_path,
            frames=result['frames'],
            audio=result['audio'],
            lip=result['lip'],
            video_id=video_path.name
        )

        # 메모리 정리
        gc.collect()

        return True, video_path

    except Exception as e:
        logger.error(f"Error processing {video_path.name}: {e}")
        return False, video_path


def load_checkpoint(checkpoint_path):
    """체크포인트 로드"""
    if checkpoint_path.exists():
        with open(checkpoint_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return set(data.get('processed_indices', []))
    return set()


def save_checkpoint(checkpoint_path, processed_indices):
    """체크포인트 저장"""
    with open(checkpoint_path, 'w', encoding='utf-8') as f:
        json.dump({
            'processed_indices': list(processed_indices)
        }, f, indent=2)


def process_video_with_index(args):
    """
    단일 비디오 전처리 with index (멀티프로세싱용 - 모듈 레벨 함수)

    Args:
        args: (idx, video_path, output_path, config)

    Returns:
        (idx, success, video_path): 인덱스, 성공 여부, 경로
    """
    idx, video_path, output_path, config = args
    success, path = process_single_video((video_path, output_path, config))
    return idx, success, path


def preprocess_videos(video_list, output_dir, label_name, config, num_workers=None, checkpoint_interval=50):
    """
    비디오 리스트 전처리 (체크포인트 지원)

    Args:
        video_list: 비디오 경로 리스트
        output_dir: 출력 디렉토리
        label_name: 'real' or 'fake'
        config: 전처리 설정
        num_workers: 병렬 작업 수
        checkpoint_interval: 체크포인트 저장 주기
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if num_workers is None:
        num_workers = max(1, cpu_count() - 1)

    # 체크포인트 경로
    checkpoint_path = output_dir.parent / f"{label_name}_checkpoint.json"

    # 이전 작업 재개
    processed_indices = load_checkpoint(checkpoint_path)

    if processed_indices:
        logger.info(f"Resuming from checkpoint: {len(processed_indices)} videos already processed")

    logger.info(f"\nProcessing {len(video_list)} {label_name.upper()} videos")
    logger.info(f"Workers: {num_workers}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Checkpoint: every {checkpoint_interval} videos")

    # 작업 목록 생성 (미처리만)
    tasks = []
    for idx, video_path in enumerate(video_list):
        if idx not in processed_indices:
            output_path = output_dir / f"{idx:05d}.npz"
            tasks.append((idx, video_path, output_path, config))

    if not tasks:
        logger.info(f"All {label_name} videos already processed!")
        return len(processed_indices), []

    logger.info(f"Remaining: {len(tasks)} videos")

    # 병렬 처리
    success_count = len(processed_indices)
    failed_videos = []
    current_batch = []

    with Pool(num_workers) as pool:
        for i, (idx, success, video_path) in enumerate(tqdm(
            pool.imap(process_video_with_index, tasks),
            total=len(tasks),
            desc=f"Processing {label_name}"
        )):
            if success:
                success_count += 1
                processed_indices.add(idx)
                current_batch.append(idx)
            else:
                failed_videos.append(video_path)

            # 체크포인트 저장
            if len(current_batch) >= checkpoint_interval:
                save_checkpoint(checkpoint_path, processed_indices)
                logger.info(f"Checkpoint saved: {len(processed_indices)}/{len(video_list)} processed")
                current_batch = []

    # 최종 체크포인트 저장
    save_checkpoint(checkpoint_path, processed_indices)

    logger.info(f"{label_name.upper()}: {success_count}/{len(video_list)} success")

    if failed_videos:
        logger.warning(f"Failed videos ({len(failed_videos)}):")
        for v in failed_videos[:10]:  # 처음 10개만 출력
            logger.warning(f"  - {v.name}")
        if len(failed_videos) > 10:
            logger.warning(f"  ... and {len(failed_videos) - 10} more")

    return success_count, failed_videos


def main():
    """메인 함수"""
    # 커맨드라인 인자 파싱
    parser = argparse.ArgumentParser(description='Preprocess full dataset with checkpoint support')
    parser.add_argument('--workers', type=int, default=6,
                        help='Number of worker processes (default: 6)')
    parser.add_argument('--checkpoint', type=int, default=50,
                        help='Checkpoint interval (default: 50)')
    args = parser.parse_args()

    print("="*80)
    print("Full Dataset Preprocessing")
    print("="*80)
    print(f"Workers: {args.workers}")
    print(f"Checkpoint interval: {args.checkpoint}")

    # 설정
    output_base = Path("preprocessed_mmms-ba")

    config = {
        'dataset': {
            'video': {
                'max_frames': 50,
                'frame_size': [224, 224],
                'target_fps': 30
            },
            'audio': {
                'sample_rate': 16000,
                'n_mfcc': 40,
                'hop_length': 512,
                'n_fft': 2048
            },
            'lip': {
                'size': [112, 112]  # MMMS-BA 논문 구현 (기본값)
            }
        }
    }

    # 비디오 경로 수집
    logger.info("\n[1/3] Collecting video paths...")
    real_videos, fake_videos = get_all_video_paths()

    total_videos = len(real_videos) + len(fake_videos)
    real_ratio = len(real_videos) / total_videos * 100

    logger.info(f"\nDataset composition:")
    logger.info(f"  REAL: {len(real_videos)} ({real_ratio:.1f}%)")
    logger.info(f"  FAKE: {len(fake_videos)} ({100-real_ratio:.1f}%)")
    logger.info(f"  Total: {total_videos}")
    logger.info(f"  Imbalance: FAKE:REAL = {len(fake_videos)/len(real_videos):.2f}:1")

    # REAL 전처리
    logger.info("\n[2/3] Processing REAL videos...")
    real_success, real_failed = preprocess_videos(
        real_videos,
        output_base / "real",
        "real",
        config,
        num_workers=args.workers,
        checkpoint_interval=args.checkpoint
    )

    # FAKE 전처리
    logger.info("\n[3/3] Processing FAKE videos...")
    fake_success, fake_failed = preprocess_videos(
        fake_videos,
        output_base / "fake",
        "fake",
        config,
        num_workers=args.workers,
        checkpoint_interval=args.checkpoint
    )

    # 최종 요약
    total_success = real_success + fake_success
    total_failed = len(real_failed) + len(fake_failed)

    logger.info("\n" + "="*80)
    logger.info("Preprocessing Complete!")
    logger.info("="*80)
    logger.info(f"\nSuccess: {total_success}/{total_videos}")
    logger.info(f"  REAL: {real_success}/{len(real_videos)}")
    logger.info(f"  FAKE: {fake_success}/{len(fake_videos)}")
    logger.info(f"\nFailed: {total_failed}")

    logger.info(f"\nOutput directory: {output_base.absolute()}")
    logger.info(f"  real/: {real_success} NPZ files")
    logger.info(f"  fake/: {fake_success} NPZ files")

    logger.info("\nNext step: Create train/val/test splits and train!")


if __name__ == "__main__":
    main()