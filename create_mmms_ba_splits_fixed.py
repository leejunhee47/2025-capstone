"""
Train/Val/Test Split 생성 for preprocessed_mmms-ba/ (데이터 누수 방지)

문제:
- 같은 video_id가 real/과 fake/ 폴더에 모두 존재
- 예: real/00007.npz, fake/00007.npz
- 기존 방식으로 split하면 Train에 real/00007, Val에 fake/00007이 들어갈 수 있음

해결:
- Video ID 기준으로 그룹화
- 각 video_id의 모든 NPZ 파일을 같은 split에 배치
- Train/Val/Test 간 video_id 중복 없음
"""
import json
import random
from pathlib import Path
from collections import defaultdict, Counter

def create_splits_no_leakage(base_dir: Path, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Video ID 기준 Train/Val/Test split 생성 (데이터 누수 방지)

    Args:
        base_dir: preprocessed_mmms-ba 경로
        train_ratio: Train 비율
        val_ratio: Validation 비율
        test_ratio: Test 비율
        seed: Random seed
    """
    random.seed(seed)

    real_dir = base_dir / "real"
    fake_dir = base_dir / "fake"

    # NPZ 파일 목록
    real_npzs = sorted(list(real_dir.glob("*.npz")))
    fake_npzs = sorted(list(fake_dir.glob("*.npz")))

    print(f"Found {len(real_npzs)} REAL NPZ files")
    print(f"Found {len(fake_npzs)} FAKE NPZ files")
    print(f"Total: {len(real_npzs) + len(fake_npzs)}")

    # Video ID별로 그룹화 (video_id → [(npz_path, label), ...])
    video_groups = defaultdict(list)

    for npz_path in real_npzs:
        video_id = npz_path.stem  # "00007"
        video_groups[video_id].append((npz_path, 0))  # 0 = REAL

    for npz_path in fake_npzs:
        video_id = npz_path.stem
        video_groups[video_id].append((npz_path, 1))  # 1 = FAKE

    print(f"\nUnique video IDs: {len(video_groups)}")

    # Video ID 목록 (중복 제거)
    video_ids = list(video_groups.keys())
    random.shuffle(video_ids)

    # Video ID 기준으로 split
    n = len(video_ids)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    train_ids = video_ids[:train_end]
    val_ids = video_ids[train_end:val_end]
    test_ids = video_ids[val_end:]

    print(f"\nVideo ID split:")
    print(f"  Train IDs: {len(train_ids)}")
    print(f"  Val IDs:   {len(val_ids)}")
    print(f"  Test IDs:  {len(test_ids)}")

    # JSON index 생성
    def create_index(video_id_list):
        """Video ID 목록 → JSON index"""
        index = []

        for video_id in video_id_list:
            # 이 video_id의 모든 NPZ 파일 (real, fake 모두)
            for npz_path, label in video_groups[video_id]:
                index.append({
                    "npz_path": str(npz_path.relative_to(base_dir)),
                    "label": label,
                    "video_id": video_id
                })

        # 셔플 (REAL/FAKE 섞기)
        random.shuffle(index)
        return index

    train_index = create_index(train_ids)
    val_index = create_index(val_ids)
    test_index = create_index(test_ids)

    # JSON 저장
    train_json = base_dir / "train_index.json"
    val_json = base_dir / "val_index.json"
    test_json = base_dir / "test_index.json"

    with open(train_json, 'w', encoding='utf-8') as f:
        json.dump(train_index, f, indent=2, ensure_ascii=False)

    with open(val_json, 'w', encoding='utf-8') as f:
        json.dump(val_index, f, indent=2, ensure_ascii=False)

    with open(test_json, 'w', encoding='utf-8') as f:
        json.dump(test_index, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print("Split Index Files Created:")
    print(f"{'='*60}")
    print(f"Train: {train_json} ({len(train_index)} samples)")
    print(f"Val:   {val_json} ({len(val_index)} samples)")
    print(f"Test:  {test_json} ({len(test_index)} samples)")

    # 클래스 분포 확인
    train_labels = Counter([s['label'] for s in train_index])
    val_labels = Counter([s['label'] for s in val_index])
    test_labels = Counter([s['label'] for s in test_index])

    print(f"\n{'='*60}")
    print("Class Distribution:")
    print(f"{'='*60}")
    print(f"Train - REAL: {train_labels[0]}, FAKE: {train_labels[1]} (ratio: {train_labels[1]/train_labels[0]:.2f}:1)")
    print(f"Val   - REAL: {val_labels[0]}, FAKE: {val_labels[1]} (ratio: {val_labels[1]/val_labels[0]:.2f}:1)")
    print(f"Test  - REAL: {test_labels[0]}, FAKE: {test_labels[1]} (ratio: {test_labels[1]/test_labels[0]:.2f}:1)")

    # 중복 확인
    print(f"\n{'='*60}")
    print("Data Leakage Check:")
    print(f"{'='*60}")

    train_video_ids = set([s['video_id'] for s in train_index])
    val_video_ids = set([s['video_id'] for s in val_index])
    test_video_ids = set([s['video_id'] for s in test_index])

    train_val_overlap = train_video_ids & val_video_ids
    train_test_overlap = train_video_ids & test_video_ids
    val_test_overlap = val_video_ids & test_video_ids

    print(f"Train <-> Val overlap: {len(train_val_overlap)} video IDs")
    print(f"Train <-> Test overlap: {len(train_test_overlap)} video IDs")
    print(f"Val <-> Test overlap: {len(val_test_overlap)} video IDs")

    if len(train_val_overlap) == 0 and len(train_test_overlap) == 0 and len(val_test_overlap) == 0:
        print("✅ No data leakage detected!")
    else:
        print("❌ Data leakage detected!")

    return train_json, val_json, test_json


if __name__ == "__main__":
    base_dir = Path("preprocessed_mmms-ba")

    if not base_dir.exists():
        print(f"Error: {base_dir} does not exist!")
        exit(1)

    print("="*60)
    print("Creating Train/Val/Test Splits (No Data Leakage)")
    print("="*60)
    print(f"Base directory: {base_dir.absolute()}")
    print(f"Split ratio: 70% / 15% / 15%")
    print(f"Seed: 42")
    print()

    train_json, val_json, test_json = create_splits_no_leakage(base_dir)

    print(f"\n{'='*60}")
    print("✅ Splits created successfully!")
    print(f"{'='*60}")
    print("\nNext step: Run training with the new dataset")
    print("  python mobile_deepfake_detector/scripts/train.py --config configs/train_teacher_mmms_only.yaml")