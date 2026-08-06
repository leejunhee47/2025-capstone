"""
975개 비디오를 미리 전처리하여 .npy 파일로 저장
1회만 실행, 이후 학습은 빠르게 진행
"""
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
import sys
import logging

# av_module 추가
sys.path.insert(0, str(Path(__file__).parent / "av_module"))
sys.path.insert(0, str(Path(__file__).parent / "mobile_deepfake_detector"))

from src.data.preprocessing import ShortsPreprocessor

# 로깅 설정
logging.basicConfig(
    level=logging.WARNING,  # WARNING 이상만 출력
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def preprocess_dataset(split='train'):
    """
    데이터셋 전처리
    
    Args:
        split: 'train', 'val', 'test'
    """
    print(f"\n{'='*70}")
    print(f"{split.upper()} 데이터셋 전처리")
    print(f"{'='*70}\n")
    
    # 경로 설정
    index_file = Path(f"preprocessed_data_real/{split}_index.json")
    output_dir = Path(f"preprocessed_data_real/{split}")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 인덱스 로드
    print(f"[1/4] 인덱스 로드: {index_file}")
    with open(index_file, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    
    print(f"  - Total samples: {len(samples)}")
    print()
    
    # Preprocessor 초기화
    print("[2/4] Preprocessor 초기화")
    config = {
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
            'size': [112, 112]
        }
    }
    preprocessor = ShortsPreprocessor(config)
    print("  - Preprocessor ready")
    print()
    
    # 전처리 실행
    print(f"[3/4] 비디오 전처리 중... (총 {len(samples)}개)")
    
    successful = []
    failed = []
    
    for idx, sample in enumerate(tqdm(samples, desc=f"Processing {split}")):
        try:
            # 비디오 경로
            video_path = Path("E:/capstone") / sample['video_path']
            
            if not video_path.exists():
                failed.append({
                    'idx': idx,
                    'video_id': sample['video_id'],
                    'reason': 'File not found'
                })
                continue
            
            # 전처리
            result = preprocessor.process_video(
                str(video_path),
                extract_audio=True,
                extract_lip=True
            )
            
            # 유효성 검증
            if result['frames'] is None or result['audio'] is None or result['lip'] is None:
                failed.append({
                    'idx': idx,
                    'video_id': sample['video_id'],
                    'reason': 'Failed to extract features'
                })
                continue
            
            # 최소 길이 확인
            if result['frames'].shape[0] < 5 or result['audio'].shape[0] < 10:
                failed.append({
                    'idx': idx,
                    'video_id': sample['video_id'],
                    'reason': 'Too short'
                })
                continue
            
            # 저장
            output_path = output_dir / f"{idx:05d}.npz"
            np.savez_compressed(
                output_path,
                frames=result['frames'],
                audio=result['audio'],
                lip=result['lip'],
                label=1 if sample['label'] == 'fake' else 0,
                video_id=sample['video_id']
            )
            
            successful.append({
                'idx': idx,
                'output_path': str(output_path.relative_to(Path("preprocessed_data_real"))),
                'video_id': sample['video_id'],
                'label': sample['label'],
                'frames_count': result['frames'].shape[0],
                'audio_count': result['audio'].shape[0]
            })
            
        except KeyboardInterrupt:
            print("\n\n중단됨!")
            raise
        except Exception as e:
            failed.append({
                'idx': idx,
                'video_id': sample.get('video_id', 'unknown'),
                'reason': str(e)
            })
    
    print()
    
    # 결과 저장
    print(f"[4/4] 결과 저장")
    
    # 성공한 샘플 인덱스
    success_index_path = Path(f"preprocessed_data_real/{split}_preprocessed_index.json")
    with open(success_index_path, 'w', encoding='utf-8') as f:
        json.dump(successful, f, indent=2, ensure_ascii=False)
    print(f"  - 성공: {success_index_path} ({len(successful)} 샘플)")
    
    # 실패한 샘플 로그
    if failed:
        failed_log_path = Path(f"preprocessed_data_real/{split}_failed.json")
        with open(failed_log_path, 'w', encoding='utf-8') as f:
            json.dump(failed, f, indent=2, ensure_ascii=False)
        print(f"  - 실패: {failed_log_path} ({len(failed)} 샘플)")
    
    print()
    print(f"{'='*70}")
    print(f"완료!")
    print(f"{'='*70}")
    print(f"  성공: {len(successful)}/{len(samples)} ({len(successful)/len(samples)*100:.1f}%)")
    print(f"  실패: {len(failed)}/{len(samples)} ({len(failed)/len(samples)*100:.1f}%)")
    print()
    
    return successful, failed


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="비디오 전처리")
    parser.add_argument('--split', type=str, default='all', 
                        choices=['train', 'val', 'test', 'all'],
                        help='처리할 split')
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("비디오 데이터 전처리 스크립트")
    print("="*70)
    print()
    print("목적: 975개 비디오를 미리 처리하여 .npy 파일로 저장")
    print("장점: 1회만 처리, 이후 학습은 빠르게 진행")
    print()
    
    if args.split == 'all':
        splits = ['train', 'val', 'test']
    else:
        splits = [args.split]
    
    total_success = 0
    total_failed = 0
    
    for split in splits:
        successful, failed = preprocess_dataset(split)
        total_success += len(successful)
        total_failed += len(failed)
    
    print("\n" + "="*70)
    print("전체 전처리 완료!")
    print("="*70)
    print(f"  총 성공: {total_success}")
    print(f"  총 실패: {total_failed}")
    print(f"  성공률: {total_success/(total_success+total_failed)*100:.1f}%")
    print()
    print("다음 단계:")
    print("  1. 전처리된 데이터셋 로더 사용")
    print("  2. 학습 시작 (빠름!)")
    print()







