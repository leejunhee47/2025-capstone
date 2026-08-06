"""
K-Fold Cross Validation Training
Simple wrapper around train.py with K-Fold logic
"""

import argparse
import sys
import json
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedKFold

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from train import Trainer
from src.utils.config import load_config
from src.utils.logger import setup_logger


def prepare_kfold_splits(data_root: str, n_splits: int = 5):
    """
    Prepare K-Fold splits from existing train/val/test data

    Args:
        data_root: Preprocessed data root directory
        n_splits: Number of folds

    Returns:
        all_indices: List of all sample indices
        all_labels: List of all labels
    """
    data_root = Path(data_root)

    # Merge all splits
    all_data = []
    for split in ['train', 'val', 'test']:
        index_file = data_root / f'{split}_preprocessed_index.json'
        if index_file.exists():
            with open(index_file, 'r', encoding='utf-8') as f:
                split_data = json.load(f)
            all_data.extend(split_data)

    # Extract indices and labels
    all_indices = list(range(len(all_data)))
    all_labels = []

    for item in all_data:
        label = item['label']
        # Convert string label to int
        if isinstance(label, str):
            label = 1 if label.lower() == 'fake' else 0
        all_labels.append(label)

    return all_data, np.array(all_labels)


def main():
    parser = argparse.ArgumentParser(description="K-Fold Cross Validation Training")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_teacher_korean.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--n_folds",
        type=int,
        default=5,
        help="Number of folds for cross validation"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Number of data loading workers"
    )

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    config['training']['num_workers'] = args.num_workers

    # Setup logger
    logger = setup_logger(name="kfold", log_file="logs/kfold_train.log")

    logger.info("="*80)
    logger.info(f"{args.n_folds}-FOLD CROSS VALIDATION")
    logger.info("="*80)

    # Prepare data
    logger.info("\n[1/3] Preparing K-Fold splits...")
    all_data, all_labels = prepare_kfold_splits(
        data_root=config['dataset']['root_dir'],
        n_splits=args.n_folds
    )

    logger.info(f"  Total samples: {len(all_data)}")
    logger.info(f"  Real: {(all_labels == 0).sum()} ({(all_labels == 0).sum()/len(all_labels)*100:.1f}%)")
    logger.info(f"  Fake: {(all_labels == 1).sum()} ({(all_labels == 1).sum()/len(all_labels)*100:.1f}%)")
    logger.info(f"  Number of folds: {args.n_folds}")

    # K-Fold Cross Validation
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=config['experiment']['seed'])

    fold_results = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(range(len(all_data)), all_labels)):
        logger.info(f"\n{'='*80}")
        logger.info(f"FOLD {fold_idx + 1}/{args.n_folds}")
        logger.info(f"{'='*80}")
        logger.info(f"  Train samples: {len(train_idx)}")
        logger.info(f"  Val samples: {len(val_idx)}")

        # Create fold-specific index files
        train_fold_data = [all_data[i] for i in train_idx]
        val_fold_data = [all_data[i] for i in val_idx]

        # Save temporary fold indices
        fold_dir = Path(config['dataset']['root_dir']) / f'fold_{fold_idx + 1}'
        fold_dir.mkdir(exist_ok=True)

        with open(fold_dir / 'train_preprocessed_index.json', 'w', encoding='utf-8') as f:
            json.dump(train_fold_data, f, indent=2, ensure_ascii=False)

        with open(fold_dir / 'val_preprocessed_index.json', 'w', encoding='utf-8') as f:
            json.dump(val_fold_data, f, indent=2, ensure_ascii=False)

        # Update config for this fold
        fold_config = config.copy()
        fold_config['dataset']['root_dir'] = str(fold_dir.parent)
        fold_config['training']['checkpoint']['save_dir'] = f"models/kfold/fold_{fold_idx + 1}"
        fold_config['paths']['log_file'] = f"kfold_fold{fold_idx + 1}.log"

        # Create temporary split directories (symlink to original data)
        for split in ['train', 'val']:
            split_link = fold_dir / split
            if not split_link.exists():
                # Just use the parent's split directory
                pass

        # Train this fold using subprocess to avoid conflicts
        logger.info(f"\n[2/3] Training Fold {fold_idx + 1}...")

        try:
            import subprocess

            # Create temporary config for this fold
            import yaml
            temp_config_path = f"configs/temp_fold{fold_idx + 1}.yaml"
            with open(temp_config_path, 'w', encoding='utf-8') as f:
                yaml.dump(fold_config, f)

            # Run training as subprocess
            cmd = [
                sys.executable,
                "scripts/train.py",
                "--config", temp_config_path,
                "--num_workers", str(args.num_workers)
            ]

            result = subprocess.run(cmd, cwd=str(Path(__file__).parent.parent), capture_output=True, text=True)

            # Parse results from log
            # For now, just check if it succeeded
            if result.returncode == 0:
                # TODO: Parse actual metrics from log file
                logger.info(f"\n[OK] Fold {fold_idx + 1} training completed")

                fold_results.append({
                    'fold': fold_idx + 1,
                    'status': 'completed'
                })
            else:
                logger.error(f"\n[ERROR] Fold {fold_idx + 1} failed with return code {result.returncode}")
                logger.error(f"stderr: {result.stderr[:500]}")

                fold_results.append({
                    'fold': fold_idx + 1,
                    'error': f"Return code {result.returncode}"
                })

        except Exception as e:
            logger.error(f"\n[ERROR] Fold {fold_idx + 1} failed: {e}")
            fold_results.append({
                'fold': fold_idx + 1,
                'error': str(e)
            })

    # Aggregate results
    logger.info(f"\n{'='*80}")
    logger.info(f"K-FOLD CROSS VALIDATION RESULTS")
    logger.info(f"{'='*80}\n")

    valid_folds = [r for r in fold_results if 'error' not in r]

    if valid_folds:
        avg_acc = np.mean([r['best_val_acc'] for r in valid_folds])
        std_acc = np.std([r['best_val_acc'] for r in valid_folds])
        avg_f1 = np.mean([r['best_val_f1'] for r in valid_folds])
        std_f1 = np.std([r['best_val_f1'] for r in valid_folds])

        logger.info(f"Validation Accuracy: {avg_acc:.4f} ± {std_acc:.4f}")
        logger.info(f"Validation F1 Score: {avg_f1:.4f} ± {std_f1:.4f}")
        logger.info(f"\nPer-fold results:")

        for result in valid_folds:
            logger.info(f"  Fold {result['fold']}: Acc={result['best_val_acc']:.4f}, F1={result['best_val_f1']:.4f}")

    # Save results
    results_file = Path("models/kfold/kfold_results.json")
    results_file.parent.mkdir(parents=True, exist_ok=True)

    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump({
            'n_folds': args.n_folds,
            'fold_results': fold_results,
            'average_metrics': {
                'val_acc_mean': avg_acc if valid_folds else 0.0,
                'val_acc_std': std_acc if valid_folds else 0.0,
                'val_f1_mean': avg_f1 if valid_folds else 0.0,
                'val_f1_std': std_f1 if valid_folds else 0.0
            } if valid_folds else {}
        }, f, indent=2)

    logger.info(f"\n[OK] Results saved to: {results_file}")
    logger.info(f"{'='*80}\n")


if __name__ == "__main__":
    main()