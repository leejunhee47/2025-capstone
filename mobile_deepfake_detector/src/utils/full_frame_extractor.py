"""
전체 프레임 추출 유틸리티 (Temporal Visualization용)

Phase 2 of Temporal Visualization Implementation
- npz 메타데이터 기반 전체 프레임 추출
- 기존 av_module/frame_extractor.py 재사용
- 기존 preprocessing.py 립 추출 로직 재사용
"""

import sys
from pathlib import Path
import numpy as np
import cv2
import logging
from typing import Dict, Optional

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from av_module.frame_extractor import FrameExtractor
from av_module.config import Config


class FullFrameExtractor:
    """
    전체 프레임 추출기 (메타데이터 기반 온디맨드 추출)

    npz 파일에 저장된 메타데이터를 사용하여 필요시 원본 영상에서
    전체 프레임과 립 영역을 추출합니다.

    특징:
    - 메타데이터만 저장 (픽셀은 필요시에만 추출)
    - av_module의 FrameExtractor 재사용
    - preprocessing.py의 립 추출 로직 재사용
    """

    def __init__(self, config: Optional[Config] = None):
        """
        Initialize full frame extractor

        Args:
            config: av_module Config instance (optional)
        """
        self.config = config or Config()
        self.frame_extractor = FrameExtractor(self.config)
        self.logger = logging.getLogger(__name__)

        # Haar Cascade for face detection (from preprocessing.py)
        self.cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(self.cascade_path)

    def extract_all_frames(
        self,
        video_path: str,
        metadata: Dict,
        preprocess: bool = True
    ) -> np.ndarray:
        """
        전체 프레임 추출 (메타데이터 기반)

        Args:
            video_path: 원본 영상 파일 경로
            metadata: npz에서 추출한 메타데이터
                - total_frames: 총 프레임 수
                - video_fps: 영상 FPS
            preprocess: 전처리 적용 여부 (resize + normalize)

        Returns:
            frames: (total_frames, 224, 224, 3) numpy array
                - Normalized to [0, 1] if preprocess=True
                - RGB format
        """
        total_frames = int(metadata['total_frames'])

        self.logger.info(f"Extracting all frames from: {Path(video_path).name}")
        self.logger.info(f"  Total frames: {total_frames}")
        self.logger.info(f"  FPS: {metadata['video_fps']:.2f}")

        # Open video
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        frames = []

        # Extract all frames sequentially
        for frame_idx in range(total_frames):
            ret, frame = cap.read()

            if not ret:
                self.logger.warning(f"Failed to read frame {frame_idx}/{total_frames}")
                break

            # Preprocess frame (resize + normalize)
            if preprocess:
                frame = self._preprocess_frame(frame)
            else:
                # Convert BGR to RGB only
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            frames.append(frame)

        cap.release()

        frames = np.array(frames)
        self.logger.info(f"Extracted {len(frames)} frames: {frames.shape}")

        return frames

    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        전처리 (resize + normalize)
        Reuse logic from av_module/frame_extractor.py

        Args:
            frame: BGR frame from OpenCV

        Returns:
            Preprocessed frame (224, 224, 3) normalized [0, 1]
        """
        # Convert BGR to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Resize to (224, 224)
        frame = cv2.resize(
            frame,
            (self.config.FRAME_WIDTH, self.config.FRAME_HEIGHT)
        )

        # Normalize to [0, 1]
        frame = frame.astype(np.float32) / 255.0

        return frame

    def extract_all_lip_regions(
        self,
        frames: np.ndarray,
        lip_size: tuple = (112, 112)
    ) -> np.ndarray:
        """
        전체 프레임에서 립 영역 추출
        Reuse logic from preprocessing.py

        Args:
            frames: (N, 224, 224, 3) full frames (normalized [0, 1])
            lip_size: Target lip region size (default: 112x112)

        Returns:
            lip_frames: (N, lip_H, lip_W, 3) lip regions
        """
        self.logger.info(f"Extracting lip regions from {len(frames)} frames")

        lip_frames = []

        for idx, frame in enumerate(frames):
            # Detect face region
            face_coords = self._detect_face_region(frame)

            if face_coords is not None:
                x, y, w, h = face_coords

                # Estimate lip region (lower third of face)
                # From preprocessing.py logic
                lip_y = y + int(h * 0.6)
                lip_h = int(h * 0.4)
                lip_x = x + int(w * 0.2)
                lip_w = int(w * 0.6)

                # Convert to uint8 for cropping
                if frame.max() <= 1.0:
                    frame_uint8 = (frame * 255).astype(np.uint8)
                else:
                    frame_uint8 = frame.astype(np.uint8)

                # Crop lip region
                lip_region = frame_uint8[lip_y:lip_y+lip_h, lip_x:lip_x+lip_w]

                # Resize
                if lip_region.size > 0:
                    lip_region = cv2.resize(lip_region, lip_size)
                    lip_region = lip_region.astype(np.float32) / 255.0
                else:
                    # Use blank frame if crop failed
                    lip_region = np.zeros((*lip_size, 3), dtype=np.float32)
            else:
                # Use blank frame if no face detected
                lip_region = np.zeros((*lip_size, 3), dtype=np.float32)
                if idx % 50 == 0:
                    self.logger.warning(f"No face detected in frame {idx}")

            lip_frames.append(lip_region)

        lip_frames = np.array(lip_frames)
        self.logger.info(f"Extracted lip regions: {lip_frames.shape}")

        return lip_frames

    def _detect_face_region(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        얼굴 영역 검출 (Haar Cascade)
        Reuse logic from preprocessing.py

        Args:
            frame: Input frame (H, W, 3), normalized or uint8

        Returns:
            face_coords: [x, y, w, h] or None
        """
        # Convert to uint8 if needed
        if frame.max() <= 1.0:
            frame_uint8 = (frame * 255).astype(np.uint8)
        else:
            frame_uint8 = frame.astype(np.uint8)

        # Convert to grayscale
        gray = cv2.cvtColor(frame_uint8, cv2.COLOR_RGB2GRAY)

        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        if len(faces) > 0:
            # Return largest face
            areas = [w * h for (x, y, w, h) in faces]
            largest_idx = np.argmax(areas)
            return faces[largest_idx]

        return None

    def extract_frames_at_indices(
        self,
        video_path: str,
        frame_indices: np.ndarray,
        preprocess: bool = True
    ) -> np.ndarray:
        """
        특정 인덱스의 프레임만 추출

        Args:
            video_path: 원본 영상 경로
            frame_indices: 추출할 프레임 인덱스 배열
            preprocess: 전처리 적용 여부

        Returns:
            frames: (len(indices), 224, 224, 3)
        """
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        frames = []

        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()

            if ret:
                if preprocess:
                    frame = self._preprocess_frame(frame)
                else:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
            else:
                self.logger.warning(f"Failed to read frame {idx}")

        cap.release()

        return np.array(frames)


if __name__ == "__main__":
    # Simple test
    logging.basicConfig(level=logging.INFO)

    extractor = FullFrameExtractor()

    # Test metadata
    test_metadata = {
        'total_frames': 10,
        'video_fps': 30.0
    }

    print("FullFrameExtractor initialized successfully!")
    print(f"Config: Frame size = {extractor.config.FRAME_WIDTH}x{extractor.config.FRAME_HEIGHT}")
