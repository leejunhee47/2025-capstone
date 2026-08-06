"""
전처리된 .npz 파일로부터 데이터를 로드하는 Dataset 클래스
원본 audio-visual-deepfake-main/libs/datasets/lavdf.py 방식 참고
"""
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import json
import logging


class PreprocessedDeepfakeDataset(Dataset):
    """
    전처리된 .npz 파일로부터 데이터를 로드하는 Dataset
    
    원본 MMMS-BA 방식:
    - 미리 추출된 특징을 .npy 파일로 저장
    - 학습 시 빠르게 로드
    - Epoch 시간 대폭 감소 (25분 → 2-3분)
    """

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        normalize: bool = True
    ):
        """
        Initialize preprocessed dataset

        Args:
            data_root: Root directory of preprocessed data
            split: Dataset split ('train', 'val', 'test')
            normalize: Whether to normalize features to [0, 1]
        """
        self.data_root = Path(data_root)
        self.split = split
        self.normalize = normalize

        self.logger = logging.getLogger(__name__)

        # Load preprocessed index
        self.samples = self._load_samples()

        self.logger.info(f"Loaded {len(self.samples)} preprocessed samples for {split} split")

    def _load_samples(self) -> List[Dict]:
        """
        Load preprocessed samples index

        Returns:
            samples: List of sample dictionaries
        """
        # Load preprocessed index (생성된 인덱스 파일)
        index_file = self.data_root / f"{self.split}_preprocessed_index.json"

        if not index_file.exists():
            raise FileNotFoundError(
                f"Preprocessed index not found: {index_file}\n"
                f"Please run preprocess_all_videos.py first!"
            )

        with open(index_file, 'r', encoding='utf-8') as f:
            samples = json.load(f)

        self.logger.info(f"Loaded index from {index_file}")

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get single item from preprocessed data

        Args:
            idx: Sample index

        Returns:
            item: Dictionary with tensors
                - frames: (T, 3, H, W)
                - audio: (T_audio, n_mfcc)
                - lip: (T, 3, lip_H, lip_W)
                - label: scalar
        """
        sample = self.samples[idx]

        # Load .npz file (빠름!)
        npz_path = self.data_root / sample['output_path']
        data = np.load(npz_path)

        # Convert to tensors
        item = {}

        # Frames: (N, H, W, 3) -> (N, 3, H, W)
        frames = torch.from_numpy(data['frames']).float()
        if frames.ndim == 4:  # (N, H, W, 3)
            frames = frames.permute(0, 3, 1, 2)  # (N, 3, H, W)
        
        # Normalize to [0, 1] if needed
        if self.normalize and frames.max() > 1.0:
            frames = frames / 255.0
        
        item['frames'] = frames

        # Audio: (T, n_mfcc)
        audio = torch.from_numpy(data['audio']).float()
        item['audio'] = audio

        # Lip: (N, lip_H, lip_W, 3) -> (N, 3, lip_H, lip_W)
        lip = torch.from_numpy(data['lip']).float()
        if lip.ndim == 4:  # (N, H, W, 3)
            lip = lip.permute(0, 3, 1, 2)  # (N, 3, H, W)
        
        # Normalize to [0, 1] if needed
        if self.normalize and lip.max() > 1.0:
            lip = lip / 255.0
        
        item['lip'] = lip

        # Label
        item['label'] = torch.tensor(int(data['label']), dtype=torch.long)

        return item


def collate_fn_preprocessed(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function for preprocessed variable-length sequences

    Args:
        batch: List of items

    Returns:
        batched: Dictionary with batched tensors
    """
    # Get max sequence lengths
    max_frames = max(item['frames'].size(0) for item in batch)
    max_audio = max(item['audio'].size(0) for item in batch)

    batch_size = len(batch)

    # Get dimensions from first sample
    frame_h, frame_w = batch[0]['frames'].shape[2:4]
    lip_h, lip_w = batch[0]['lip'].shape[2:4]
    audio_dim = batch[0]['audio'].shape[1]

    # Initialize tensors
    frames_batch = torch.zeros(batch_size, max_frames, 3, frame_h, frame_w)
    audio_batch = torch.zeros(batch_size, max_audio, audio_dim)
    lip_batch = torch.zeros(batch_size, max_frames, 3, lip_h, lip_w)
    labels_batch = torch.zeros(batch_size, dtype=torch.long)

    # Masks
    frames_mask = torch.zeros(batch_size, max_frames, dtype=torch.bool)
    audio_mask = torch.zeros(batch_size, max_audio, dtype=torch.bool)

    # Fill tensors
    for i, item in enumerate(batch):
        # Frames
        seq_len = item['frames'].size(0)
        frames_batch[i, :seq_len] = item['frames']
        frames_mask[i, :seq_len] = True

        # Audio
        audio_len = item['audio'].size(0)
        audio_batch[i, :audio_len] = item['audio']
        audio_mask[i, :audio_len] = True

        # Lip
        lip_len = item['lip'].size(0)
        lip_batch[i, :lip_len] = item['lip']

        # Label
        labels_batch[i] = item['label']

    return {
        'frames': frames_batch,
        'audio': audio_batch,
        'lip': lip_batch,
        'label': labels_batch,
        'frames_mask': frames_mask,
        'audio_mask': audio_mask
    }


def create_preprocessed_dataloader(
    dataset: Dataset,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4
) -> DataLoader:
    """
    Create dataloader for preprocessed dataset

    Args:
        dataset: PreprocessedDeepfakeDataset instance
        batch_size: Batch size
        shuffle: Whether to shuffle
        num_workers: Number of workers

    Returns:
        dataloader: DataLoader instance
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn_preprocessed,
        pin_memory=True
    )







