# Temporal Visualization 구현 계획 (MMMS-BA)

**작성일**: 2025-11-15
**목표**: 원본 MMMS-BA (Keras) 모델을 사용한 시간별 Fake 확률 시각화

---

## 📋 Overview

### 목표
- **MMMS-BA 원본 모델** (audio-visual-deepfake-main)을 사용하여 프레임별 Fake 확률 추출
- **전체 타임라인 시각화** (0~30초 전 구간)
- **기존 전처리 데이터 활용** (`preprocessed_data_phoneme/`)에 메타데이터만 추가

### 선택된 접근법
- **모델**: 원본 MMMS-BA (Keras, `local-detection-mal.py`)
- **데이터**: `preprocessed_data_phoneme/` + 타임라인 메타데이터 추가
- **재학습**: 필요 (TimeDistributed 출력 활용)

### 핵심 원리
```python
# MMMS-BA 출력 (TimeDistributed)
output_classification = TimeDistributed(Dense(2, activation='softmax'))(merged)
# → (B, T, 2): 각 프레임마다 [Real 확률, Fake 확률]

# 시각화
for frame_idx, probs in enumerate(output_classification[0]):
    fake_prob = probs[1] * 100  # Fake 확률 (%)
    timestamp = frame_idx / fps
    plot(timestamp, fake_prob)
```

---

## 🗂️ Phase 1: 타임라인 메타데이터 추가

### 목표
기존 `preprocessed_data_phoneme/` npz 파일에 전체 프레임 타임라인 정보 추가

### 1.1 추가할 필드

```python
# 기존 필드 (유지)
frames: (50, 224, 224, 3)      # 샘플링된 프레임
audio: (T, 40)                 # MFCC
lip: (50, 112, 112, 3)         # 립 영역
phoneme_labels: (50,)          # 음소 레이블
timestamps: (50,)              # 샘플링된 타임스탬프
label: int                     # 0=Real, 1=Fake
video_id: str                  # 영상 ID

# 신규 필드 (추가)
full_frame_indices: (N,)       # 전체 프레임 인덱스 [0, 1, 2, ..., N-1]
full_timestamps: (N,)          # 전체 타임스탬프 [0.0, 0.033, ..., duration]
total_frames: int              # 총 프레임 수 N
video_fps: float               # 영상 FPS (e.g., 30.0)
```

**예시**:
```python
# 30초 영상, 30fps → 900프레임
full_frame_indices = np.arange(900)  # [0, 1, 2, ..., 899]
full_timestamps = np.arange(900) / 30.0  # [0.0, 0.033, ..., 29.97]
total_frames = 900
video_fps = 30.0
```

**저장 용량 증가**: ~400 bytes per video × 975 videos = **~400KB** (전체 데이터셋)

### 1.2 매칭 원리

**메타데이터만으로도 완벽한 매칭이 가능합니다!**

```python
# === 시각화할 때 매칭 과정 ===

# Step 1: 전체 프레임 추출 (원본 영상에서)
frames = extract_full_frames(video_path, indices=[0, 1, 2, ..., 899])

# Step 2: MMMS-BA 예측
predictions = model.predict([audio, frames, lip])
# predictions: (1, 900, 2)
# predictions[0, i, 1] = i번째 프레임의 Fake 확률

# Step 3: 메타데이터에서 타임스탬프 로드
timestamps = npz['full_timestamps']  # [0.0, 0.033, ..., 29.97]

# Step 4: 매칭!
for i in range(900):
    frame_idx = full_frame_indices[i]    # 프레임 번호
    timestamp = timestamps[i]            # 시간 (초)
    fake_prob = predictions[0, i, 1]     # Fake 확률

    print(f"Frame {frame_idx} @ {timestamp:.3f}s: Fake {fake_prob*100:.1f}%")
```

**매칭 테이블 예시**:

| 배열 인덱스 `i` | 프레임 번호 | 타임스탬프 (초) | Fake 확률 (%) |
|----------------|------------|----------------|--------------|
| 0 | 0 | 0.000 | 23.4 |
| 1 | 1 | 0.033 | 24.1 |
| 450 | 450 | 15.000 | 78.2 |
| 465 | 465 | 15.500 | 79.3 |
| 899 | 899 | 29.967 | 82.1 |

### 1.3 구현 스크립트

**신규 파일**: `E:\capstone\mobile_deepfake_detector\scripts\add_timeline_metadata.py`

```python
"""
기존 preprocessed_data_phoneme/ npz 파일에 타임라인 메타데이터 추가
"""

import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

def add_timeline_metadata(npz_path, original_video_path):
    """npz 파일에 타임라인 메타데이터 추가"""

    # 1. 기존 npz 로드
    data = np.load(npz_path, allow_pickle=True)

    # 2. 원본 영상에서 타임라인 정보 추출
    cap = cv2.VideoCapture(str(original_video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    # 3. 타임라인 메타데이터 생성
    full_frame_indices = np.arange(total_frames, dtype=np.int32)
    full_timestamps = full_frame_indices / fps

    # 4. 기존 데이터 + 신규 메타데이터 저장
    np.savez_compressed(
        npz_path,
        # 기존 필드 유지
        **{k: data[k] for k in data.keys()},
        # 신규 필드 추가
        full_frame_indices=full_frame_indices,
        full_timestamps=full_timestamps,
        total_frames=np.array([total_frames], dtype=np.int32),
        video_fps=np.array([fps], dtype=np.float32)
    )

    return total_frames, fps

def process_all_splits():
    """train/val/test 전체 처리"""

    preprocessed_root = Path("E:/capstone/preprocessed_data_phoneme")
    original_root = Path("E:/capstone/real_deepfake_dataset/003.딥페이크/1.Training/원천데이터")

    for split in ['train', 'val', 'test']:
        split_dir = preprocessed_root / split
        npz_files = sorted(split_dir.glob("*.npz"))

        print(f"\n=== Processing {split} split ({len(npz_files)} files) ===")

        for npz_path in tqdm(npz_files, desc=split):
            # npz에서 video_id 추출
            data = np.load(npz_path, allow_pickle=True)
            video_id = str(data['video_id'])

            # 원본 영상 경로 찾기
            original_path = None
            for category in ['01.원본', '02.변조']:
                candidate = original_root / category / f"{video_id}.mp4"
                if candidate.exists():
                    original_path = candidate
                    break

            if original_path is None:
                print(f"⚠️ Original video not found: {video_id}")
                continue

            # 메타데이터 추가
            total_frames, fps = add_timeline_metadata(npz_path, original_path)

        print(f"✅ {split} split complete!")

if __name__ == "__main__":
    process_all_splits()
```

### 1.4 실행

```bash
cd E:\capstone\mobile_deepfake_detector
python scripts\add_timeline_metadata.py
```

**예상 시간**: ~10분 (975개 npz 파일 처리)

---

## 🎯 Phase 2: 프레임 추출 유틸리티

### 2.1 On-demand 프레임 추출기

**신규 파일**: `E:\capstone\mobile_deepfake_detector\src\utils\frame_extractor.py`

**목적**: 원본 영상에서 **전체 프레임**을 실시간 추출 (디스크 공간 절약)

```python
"""
원본 영상에서 전체 프레임을 on-demand 방식으로 추출
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple

class FrameExtractor:
    """원본 영상에서 프레임 추출"""

    def __init__(self, frame_size: Tuple[int, int] = (224, 224)):
        self.frame_size = frame_size

    def extract_full_frames(
        self,
        video_path: Path,
        frame_indices: np.ndarray
    ) -> np.ndarray:
        """
        전체 프레임 추출 (메모리 효율적)

        Args:
            video_path: 원본 영상 경로
            frame_indices: 추출할 프레임 인덱스 (e.g., [0,1,2,...,899])

        Returns:
            frames: (N, H, W, 3) 프레임 배열
        """
        cap = cv2.VideoCapture(str(video_path))
        frames = []

        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()

            if not ret:
                # 프레임 추출 실패 시 검은색 프레임
                frame = np.zeros((*self.frame_size, 3), dtype=np.uint8)
            else:
                # BGR → RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Center crop (shorts 형식 대응)
                h, w = frame.shape[:2]
                crop_size = min(h, w)
                y_offset = (h - crop_size) // 2
                x_offset = (w - crop_size) // 2
                frame = frame[y_offset:y_offset+crop_size,
                             x_offset:x_offset+crop_size]

                # Resize
                frame = cv2.resize(frame, self.frame_size)

            # Normalize [0, 1]
            frame = frame.astype(np.float32) / 255.0
            frames.append(frame)

        cap.release()
        return np.array(frames)

    def extract_lip_regions(
        self,
        video_path: Path,
        frame_indices: np.ndarray,
        lip_size: Tuple[int, int] = (96, 96)
    ) -> np.ndarray:
        """
        전체 립 영역 추출

        Returns:
            lip_frames: (N, lip_H, lip_W, 3)
        """
        # 전체 프레임 추출
        frames = self.extract_full_frames(video_path, frame_indices)

        # 립 영역 검출 (기존 preprocessing.py 로직 재사용)
        from ..data.preprocessing import VideoPreprocessor
        preprocessor = VideoPreprocessor()

        lip_frames = preprocessor.extract_lip_region(frames, lip_size)
        return lip_frames
```

### 2.2 MMMS-BA 데이터 어댑터

**신규 파일**: `E:\capstone\mobile_deepfake_detector\src\utils\mmms_ba_adapter.py`

**목적**: npz → MMMS-BA Keras pickle 형식 변환

```python
"""
preprocessed_data_phoneme → MMMS-BA Keras 형식 변환
"""

import pickle
import numpy as np
from pathlib import Path
from typing import Dict, Tuple
from tqdm import tqdm
from .frame_extractor import FrameExtractor

class MMSBAdapter:
    """npz → MMMS-BA pickle 변환기"""

    def __init__(self):
        self.extractor = FrameExtractor(frame_size=(224, 224))
        self.original_root = Path("E:/capstone/real_deepfake_dataset/003.딥페이크/1.Training/원천데이터")

    def load_npz_with_full_frames(
        self,
        npz_path: Path
    ) -> Dict[str, np.ndarray]:
        """
        npz 로드 + 원본 영상에서 전체 프레임 추출

        Returns:
            {
                'audio': (T, 40),
                'frames': (N, 224, 224, 3),  # 전체 프레임!
                'lip': (N, 96, 96, 3),       # 전체 립!
                'label': int
            }
        """
        # 1. npz 로드
        data = np.load(npz_path, allow_pickle=True)
        video_id = str(data['video_id'])

        # 2. 원본 영상 경로 찾기
        for category in ['01.원본', '02.변조']:
            video_path = self.original_root / category / f"{video_id}.mp4"
            if video_path.exists():
                break

        # 3. 전체 프레임 추출
        full_indices = data['full_frame_indices']
        frames = self.extractor.extract_full_frames(video_path, full_indices)
        lip = self.extractor.extract_lip_regions(video_path, full_indices, lip_size=(96, 96))

        return {
            'audio': data['audio'],      # (T, 40) - 이미 전체 오디오
            'frames': frames,            # (N, 224, 224, 3) - 전체 프레임
            'lip': lip,                  # (N, 96, 96, 3) - 전체 립
            'label': int(data['label'])
        }

    def convert_split_to_pickle(
        self,
        split: str,
        output_dir: Path
    ):
        """
        train/val/test split을 MMMS-BA pickle로 변환

        MMMS-BA 형식:
        - audio.pickle: (train_audio, _, test_audio, _, _, train_length, test_length)
        - visual.pickle: (train_visual, _, test_visual, ...)
        - lip_region.pickle: (train_lip, _, test_lip, ...)
        """
        preprocessed_root = Path("E:/capstone/preprocessed_data_phoneme")
        split_dir = preprocessed_root / split
        npz_files = sorted(split_dir.glob("*.npz"))

        # 데이터 수집
        all_audio = []
        all_frames = []
        all_lip = []
        all_labels = []
        all_lengths = []

        print(f"\n=== Converting {split} split ({len(npz_files)} videos) ===")

        for npz_path in tqdm(npz_files, desc=f"Loading {split}"):
            sample = self.load_npz_with_full_frames(npz_path)

            all_audio.append(sample['audio'])
            all_frames.append(sample['frames'])
            all_lip.append(sample['lip'])
            all_labels.append(sample['label'])
            all_lengths.append(len(sample['frames']))  # 프레임 수

        # MMMS-BA 형식으로 패킹
        output_dir.mkdir(parents=True, exist_ok=True)

        # audio.pickle
        audio_data = (
            all_audio if split == 'train' else [],
            all_labels if split == 'train' else [],
            all_audio if split == 'test' else [],
            all_labels if split == 'test' else [],
            [],  # val (사용 안 함)
            all_lengths if split == 'train' else [],
            all_lengths if split == 'test' else []
        )
        with open(output_dir / 'audio.pickle', 'wb') as f:
            pickle.dump(audio_data, f)

        # visual.pickle
        visual_data = (
            all_frames if split == 'train' else [],
            all_labels if split == 'train' else [],
            all_frames if split == 'test' else [],
            all_labels if split == 'test' else [],
            [],
            all_lengths if split == 'train' else [],
            all_lengths if split == 'test' else []
        )
        with open(output_dir / 'visual.pickle', 'wb') as f:
            pickle.dump(visual_data, f)

        # lip_region.pickle
        lip_data = (
            all_lip if split == 'train' else [],
            all_labels if split == 'train' else [],
            all_lip if split == 'test' else [],
            all_labels if split == 'test' else [],
            [],
            all_lengths if split == 'train' else [],
            all_lengths if split == 'test' else []
        )
        with open(output_dir / 'lip_region.pickle', 'wb') as f:
            pickle.dump(lip_data, f)

        print(f"✅ {split} split converted!")
        print(f"   Saved to: {output_dir}")

if __name__ == "__main__":
    adapter = MMSBAdapter()
    output_root = Path("E:/capstone/audio-visual-deepfake-main/data/korean")

    # train/test 변환 (MMMS-BA는 val 사용 안 함)
    adapter.convert_split_to_pickle('train', output_root)
    adapter.convert_split_to_pickle('test', output_root)
```

---

## 🧠 Phase 3: MMMS-BA 학습

### 3.1 데이터 변환

```bash
cd E:\capstone\mobile_deepfake_detector
python -m src.utils.mmms_ba_adapter
```

**예상 시간**: ~2-3시간 (전체 프레임 추출 + pickle 생성)

**출력**:
```
E:\capstone\audio-visual-deepfake-main\data\korean\
├── audio.pickle       # (train_audio, ..., train_length, test_length)
├── visual.pickle      # (train_frames, ..., train_length, test_length)
└── lip_region.pickle  # (train_lip, ..., train_length, test_length)
```

### 3.2 MMMS-BA 학습

```bash
cd E:\capstone\audio-visual-deepfake-main\contextual-cross-modal-attention

# 학습 실행
python local-detection-mal.py \
    --data_path ../data/korean \
    --epochs 30 \
    --batch_size 16 \
    --learning_rate 0.0001
```

**학습 설정** (`local-detection-mal.py`):
```python
# TimeDistributed 출력 (프레임별 예측)
output_classification = TimeDistributed(
    Dense(2, activation='softmax'),
    name='output_classification'
)(merged)

# 모델 컴파일
model.compile(
    optimizer=Adam(lr=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 학습
model.fit(
    [train_audio, train_visual, train_lip],
    train_labels,
    epochs=30,
    batch_size=16,
    validation_split=0.15
)
```

**예상 시간**: ~8-10시간 (RTX 3060 Ti 기준)

**출력**:
```
models/
└── mmms_ba_korean_best.h5  # 최고 성능 모델
```

---

## 📊 Phase 4: Temporal Visualization

### 4.1 시각화 구현

**신규 파일**: `E:\capstone\mobile_deepfake_detector\src\visualization\temporal_visualizer.py`

```python
"""
MMMS-BA 프레임별 예측을 사용한 temporal visualization
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List
import cv2

class TemporalVisualizer:
    """시간별 Fake 확률 시각화"""

    def __init__(self, model_path: str):
        """
        Args:
            model_path: MMMS-BA 모델 경로 (.h5)
        """
        from tensorflow.keras.models import load_model
        self.model = load_model(model_path)

    def predict_temporal_probabilities(
        self,
        audio: np.ndarray,
        frames: np.ndarray,
        lip: np.ndarray,
        fps: float
    ) -> Dict:
        """
        프레임별 Fake 확률 예측

        Args:
            audio: (T, 40) MFCC
            frames: (N, 224, 224, 3) 전체 프레임
            lip: (N, 96, 96, 3) 전체 립
            fps: FPS

        Returns:
            {
                'timestamps': (N,),
                'fake_probs': (N,),  # 각 프레임의 Fake 확률 (0-100)
                'real_probs': (N,)
            }
        """
        # 1. 배치 차원 추가
        audio_batch = np.expand_dims(audio, axis=0)      # (1, T, 40)
        frames_batch = np.expand_dims(frames, axis=0)    # (1, N, 224, 224, 3)
        lip_batch = np.expand_dims(lip, axis=0)          # (1, N, 96, 96, 3)

        # 2. MMMS-BA 예측 (TimeDistributed 출력)
        predictions = self.model.predict([audio_batch, frames_batch, lip_batch])
        # predictions: (1, N, 2) - [Real 확률, Fake 확률]

        # 3. 결과 추출
        probs = predictions[0]  # (N, 2)
        real_probs = probs[:, 0] * 100
        fake_probs = probs[:, 1] * 100
        timestamps = np.arange(len(frames)) / fps

        return {
            'timestamps': timestamps,
            'fake_probs': fake_probs,
            'real_probs': real_probs
        }

    def visualize_temporal_analysis(
        self,
        frames: np.ndarray,
        temporal_data: Dict,
        output_path: Path,
        video_id: str
    ):
        """
        3-row 시각화 생성

        Row 1: 대표 프레임 10개
        Row 2: Fake 확률 시간 그래프 (선그래프)
        Row 3: 예측 히트맵 (Real/Fake)
        """
        fig = plt.figure(figsize=(18, 10))
        gs = fig.add_gridspec(3, 1, height_ratios=[1, 2, 1], hspace=0.3)

        timestamps = temporal_data['timestamps']
        fake_probs = temporal_data['fake_probs']

        # === Row 1: 대표 프레임 ===
        ax_frames = fig.add_subplot(gs[0])

        # 10개 균등 샘플링
        n_frames = len(frames)
        frame_indices = np.linspace(0, n_frames-1, 10, dtype=int)
        sampled_frames = frames[frame_indices]

        # 프레임 연결
        frame_strip = np.hstack([f for f in sampled_frames])
        ax_frames.imshow(frame_strip)
        ax_frames.axis('off')
        ax_frames.set_title(f'Representative Frames - {video_id}', fontsize=14, pad=10)

        # === Row 2: Temporal Probability (선그래프) ===
        ax_prob = fig.add_subplot(gs[1])

        # Fake 확률 선그래프
        ax_prob.plot(timestamps, fake_probs,
                    color='#e74c3c', linewidth=2, label='Fake Probability')
        ax_prob.fill_between(timestamps, 0, fake_probs,
                            color='#e74c3c', alpha=0.3)

        # 임계값 선 (50%)
        ax_prob.axhline(y=50, color='gray', linestyle='--',
                       linewidth=1.5, alpha=0.7, label='Threshold (50%)')

        # 스타일링
        ax_prob.set_xlabel('Time (seconds)', fontsize=12)
        ax_prob.set_ylabel('Fake Probability (%)', fontsize=12)
        ax_prob.set_title('Temporal Deepfake Probability', fontsize=14, pad=10)
        ax_prob.set_ylim(0, 100)
        ax_prob.set_xlim(0, timestamps[-1])
        ax_prob.grid(True, alpha=0.3)
        ax_prob.legend(loc='upper right')

        # === Row 3: 예측 히트맵 ===
        ax_heatmap = fig.add_subplot(gs[2])

        # Real/Fake 확률을 2D 히트맵으로 변환
        heatmap_data = np.vstack([
            temporal_data['real_probs'],
            temporal_data['fake_probs']
        ])

        im = ax_heatmap.imshow(heatmap_data,
                              aspect='auto',
                              cmap='RdYlGn_r',
                              vmin=0, vmax=100,
                              extent=[0, timestamps[-1], 0, 2])

        ax_heatmap.set_yticks([0.5, 1.5])
        ax_heatmap.set_yticklabels(['Real', 'Fake'])
        ax_heatmap.set_xlabel('Time (seconds)', fontsize=12)
        ax_heatmap.set_title('Prediction Heatmap', fontsize=14, pad=10)

        # Colorbar
        cbar = plt.colorbar(im, ax=ax_heatmap, orientation='horizontal',
                           pad=0.1, aspect=30)
        cbar.set_label('Probability (%)', fontsize=11)

        # 저장
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Saved: {output_path}")
```

### 4.2 테스트 스크립트

**신규 파일**: `E:\capstone\mobile_deepfake_detector\scripts\test_temporal_visualization.py`

```python
"""
Temporal visualization 테스트
"""

import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.visualization.temporal_visualizer import TemporalVisualizer
from src.utils.mmms_ba_adapter import MMSBAdapter

def test_single_video(npz_path: Path, model_path: Path):
    """단일 영상 테스트"""

    # 1. 데이터 로드 (전체 프레임)
    adapter = MMSBAdapter()
    sample = adapter.load_npz_with_full_frames(npz_path)

    print(f"\n=== Video: {npz_path.stem} ===")
    print(f"Audio: {sample['audio'].shape}")
    print(f"Frames: {sample['frames'].shape}")
    print(f"Lip: {sample['lip'].shape}")
    print(f"Label: {sample['label']} ({'Fake' if sample['label'] == 1 else 'Real'})")

    # 2. Temporal prediction
    visualizer = TemporalVisualizer(str(model_path))

    # FPS 추출
    data = np.load(npz_path, allow_pickle=True)
    fps = float(data['video_fps'])

    temporal_data = visualizer.predict_temporal_probabilities(
        audio=sample['audio'],
        frames=sample['frames'],
        lip=sample['lip'],
        fps=fps
    )

    print(f"\n=== Temporal Analysis ===")
    print(f"Duration: {temporal_data['timestamps'][-1]:.2f}s")
    print(f"Frames: {len(temporal_data['timestamps'])}")
    print(f"Avg Fake Prob: {temporal_data['fake_probs'].mean():.1f}%")
    print(f"Max Fake Prob: {temporal_data['fake_probs'].max():.1f}%")
    print(f"Min Fake Prob: {temporal_data['fake_probs'].min():.1f}%")

    # 3. 시각화
    output_dir = Path("outputs/temporal_visualization")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{npz_path.stem}_temporal.png"
    visualizer.visualize_temporal_analysis(
        frames=sample['frames'],
        temporal_data=temporal_data,
        output_path=output_path,
        video_id=npz_path.stem
    )

if __name__ == "__main__":
    # MMMS-BA 모델 경로
    model_path = Path("E:/capstone/audio-visual-deepfake-main/models/mmms_ba_korean_best.h5")

    # 테스트 샘플
    test_samples = [
        Path("E:/capstone/preprocessed_data_phoneme/test/00000.npz"),  # Real
        Path("E:/capstone/preprocessed_data_phoneme/test/00001.npz"),  # Fake
    ]

    for npz_path in test_samples:
        test_single_video(npz_path, model_path)
```

---

## 🧪 Phase 5: 검증 및 최종 테스트

### 5.1 기능 검증

```bash
cd E:\capstone\mobile_deepfake_detector

# 1. 메타데이터 추가 확인
python -c "
import numpy as np
data = np.load('preprocessed_data_phoneme/test/00000.npz', allow_pickle=True)
print('Keys:', list(data.keys()))
print('Total frames:', data['total_frames'])
print('FPS:', data['video_fps'])
print('Timestamps:', data['full_timestamps'][:10])
"

# 2. Temporal visualization 테스트
python scripts/test_temporal_visualization.py
```

### 5.2 출력 확인

**예상 출력**:
```
outputs/temporal_visualization/
├── 00000_temporal.png  # Real 샘플 시각화
└── 00001_temporal.png  # Fake 샘플 시각화
```

**시각화 내용**:
- **Row 1**: 10개 대표 프레임 (0~30초 구간)
- **Row 2**: Fake 확률 선그래프 (0~30초 전 구간)
- **Row 3**: Real/Fake 히트맵

---

## 📅 타임라인

| Phase | 작업 | 예상 시간 | 비고 |
|-------|------|----------|------|
| **1** | 타임라인 메타데이터 추가 | 4시간 | `add_timeline_metadata.py` 실행 (~10분) + 검증 |
| **2** | 유틸리티 구현 | 6시간 | `frame_extractor.py`, `mmms_ba_adapter.py` |
| **3** | MMMS-BA 학습 | 8시간 | 데이터 변환 (2시간) + 학습 (10시간 x 0.6 = 6시간, AMP 사용) |
| **4** | Temporal visualization | 6시간 | `temporal_visualizer.py` 구현 + 테스트 |
| **5** | 검증 및 문서화 | 4시간 | 전체 파이프라인 테스트 |
| **총계** | | **~28시간** | ~1주일 (병렬 작업 시 3-4일) |

---

## 📝 체크리스트

### Phase 1 ✅
- [ ] `scripts/add_timeline_metadata.py` 작성
- [ ] train/val/test 전체 메타데이터 추가
- [ ] npz 파일 검증 (full_timestamps, total_frames 확인)

### Phase 2 ✅
- [ ] `src/utils/frame_extractor.py` 작성
- [ ] `src/utils/mmms_ba_adapter.py` 작성
- [ ] 단일 npz → pickle 변환 테스트

### Phase 3 ✅
- [ ] train/test pickle 생성 완료
- [ ] MMMS-BA 학습 실행
- [ ] Best 모델 저장 확인 (.h5)

### Phase 4 ✅
- [ ] `src/visualization/temporal_visualizer.py` 작성
- [ ] `scripts/test_temporal_visualization.py` 작성
- [ ] Real/Fake 샘플 시각화 확인

### Phase 5 ✅
- [ ] 전체 파이프라인 end-to-end 테스트
- [ ] 문서화 (이 파일 업데이트)

---

## 💡 핵심 포인트

### ✅ 장점
1. **기존 전처리 재사용**: `preprocessed_data_phoneme/` 활용
2. **저장 공간 효율**: 메타데이터만 추가 (+400KB vs +239GB)
3. **전체 타임라인**: 0~30초 전 구간 시각화
4. **프레임별 예측**: MMMS-BA TimeDistributed 출력 활용
5. **완벽한 매칭**: 배열 인덱스로 프레임-시간-확률 연결

### ⚠️ 주의사항
1. **On-demand 추출**: 시각화 시 원본 영상 필요 (삭제 금지)
2. **재학습 필수**: MMMS-BA 모델을 Korean 데이터셋으로 학습
3. **메모리 관리**: 전체 프레임 로드 시 ~2GB per video

### 🔧 최적화 가능
- **GPU 병렬화**: 여러 영상 동시 처리
- **캐싱**: 자주 사용하는 영상의 프레임 캐시
- **배치 처리**: 10개 영상씩 묶어서 시각화

---

## 📚 참고자료

- **MMMS-BA 원본**: `E:\capstone\audio-visual-deepfake-main\contextual-cross-modal-attention\local-detection-mal.py`
- **전처리 데이터**: `E:\capstone\preprocessed_data_phoneme\`
- **원본 영상**: `E:\capstone\real_deepfake_dataset\003.딥페이크\1.Training\원천데이터\`

---

**작성자**: Claude Code
**최종 수정**: 2025-11-15