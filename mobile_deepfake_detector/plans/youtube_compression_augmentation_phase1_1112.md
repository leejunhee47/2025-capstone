# YouTube 압축 증강 Phase 1 구현 계획

**작성일**: 2025-11-12
**대상 모델**: PIA (Phoneme-based Identity-Dynamic Audio-Visual)
**목표**: YouTube 압축 도메인 갭 해소 (현재 30.8% → 목표 50-65% 정확도)
**기간**: 2주 (14일)
**우선순위**: CRITICAL

---

## 📋 Executive Summary

### 현재 문제
- **Training**: AI Hub 고품질 스튜디오 영상 (682 samples)
- **Testing**: YouTube 압축 영상 (13 videos)
- **Result**: 23.1-30.8% 정확도 (심각한 domain shift)

### 핵심 원인
1. **YouTube 압축**: H.264/VP9 코덱으로 재인코딩 → 딥페이크 forensic cues 제거
2. **테스트 세트 불균형**: Fake=가로 영상 (3개), Real=세로 Shorts (10개) → 포맷 bias
3. **증강 부족**: 기존 증강이 YouTube 압축 환경을 시뮬레이션하지 못함

### Phase 1 목표
- ✅ JPEG 압축 증강 (quality 30-70) 구현
- ✅ H.264 비디오 압축 (CRF 23-28) 구현
- ✅ 강화된 Visual/Audio 증강
- ✅ 균형잡힌 테스트 세트 구성
- ✅ 재학습 및 평가 (Target: 50-65% accuracy)

### 교수님 피드백 수용률
- **즉시 수용**: 7/11 (압축, blur, noise, color jitter, flip, SpecAugment)
- **조건부 수용**: 2/11 (GridMask, CutMix - Phase 2로 이동)
- **거부**: 2/11 (Vocoder, Cutout)

---

## 🎯 Week 1: 압축 증강 핵심 구현

### Day 1-2: JPEG 압축 증강

#### Task 1.1: 기존 구현 확장
**파일**: `mobile_deepfake_detector/src/data/phoneme_dataset.py`

**현재 상태**:
```python
# Line 55-100: apply_real_augmentation()
# - JPEG quality 70-90 (Real 클래스만)
# - Gaussian blur, noise, brightness adjustment
```

**수정 사항**:
1. 함수명 변경: `apply_real_augmentation()` → `apply_youtube_compression()`
2. JPEG quality 범위 확대: 70-90 → **30-70** (교수님 권장)
3. Real + Fake 양쪽 클래스에 적용
4. 확률 파라미터 추가: `apply_prob=0.6`

**구현 코드**:
```python
def apply_youtube_compression(images: np.ndarray,
                               geometry: np.ndarray,
                               arcface: np.ndarray,
                               jpeg_quality_range=(30, 70),
                               apply_prob=0.6) -> tuple:
    """
    YouTube 압축 시뮬레이션 (arXiv:2508.08765 기반)

    Augmentations:
    1. JPEG compression (quality 30-70) - YouTube 전형적 범위
    2. Gaussian blur (kernel 3-5) - 압축 artifact
    3. Gaussian noise (std 0.005-0.02) - 전송 오류
    4. Brightness/contrast adjustment - 재인코딩 효과
    5. Geometry jitter - MAR detection error

    Args:
        images: (N, H, W, 3) lip frames
        geometry: (N, 1) MAR values
        arcface: (N, 512) identity embeddings
        jpeg_quality_range: JPEG 압축 품질 범위
        apply_prob: 증강 적용 확률

    Returns:
        Augmented (images, geometry, arcface)

    Reference:
        arXiv:2508.08765 "Bridging the Gap: Social Network Compression Emulation"
    """
    if np.random.random() > apply_prob:
        return images, geometry, arcface

    aug_images = images.copy()

    # 1. JPEG Compression (per frame)
    quality = np.random.randint(*jpeg_quality_range)
    for i in range(len(aug_images)):
        encode_param = [cv2.IMWRITE_JPEG_QUALITY, quality]
        result, encoded = cv2.imencode('.jpg', aug_images[i], encode_param)
        if result:
            aug_images[i] = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    # 2. Gaussian Blur (압축 artifact 시뮬레이션)
    kernel_size = random.choice([3, 5])
    aug_images = np.array([
        cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)
        for img in aug_images
    ])

    # 3. Gaussian Noise (전송 오류 시뮬레이션)
    noise_std = np.random.uniform(0.005, 0.02)
    noise = np.random.normal(0, noise_std, aug_images.shape)
    aug_images = np.clip(aug_images + noise, 0, 1)

    # 4. Brightness/Contrast Adjustment
    alpha = np.random.uniform(0.8, 1.2)  # Contrast
    beta = np.random.uniform(-0.1, 0.1)  # Brightness
    aug_images = np.clip(alpha * aug_images + beta, 0, 1)

    # 5. Geometry Jitter (MAR detection error)
    aug_geometry = geometry.copy()
    jitter = np.random.uniform(-0.0005, 0.0005, geometry.shape)
    aug_geometry += jitter

    # ArcFace는 변경하지 않음 (identity는 보존되어야 함)
    return aug_images.astype(np.float32), aug_geometry.astype(np.float32), arcface
```

**통합 위치**:
```python
# phoneme_dataset.py 내부
class KoreanPhonemeDataset(Dataset):
    def __getitem__(self, idx):
        # ... 기존 로드 코드 ...

        # Apply YouTube compression augmentation
        if self.split == 'train':
            images, geometry, arcface = apply_youtube_compression(
                images, geometry, arcface,
                jpeg_quality_range=(30, 70),
                apply_prob=0.6
            )

        return {
            'images': torch.FloatTensor(images),
            'geometry': torch.FloatTensor(geometry),
            'arcface': torch.FloatTensor(arcface),
            'phoneme': torch.LongTensor(phoneme),
            'label': label
        }
```

**예상 효과**: +10-15% 정확도
**구현 시간**: 2일
**리스크**: LOW (기존 코드 수정)

---

### Day 3-4: H.264 비디오 압축

#### Task 1.2: FFmpeg 기반 비디오 재인코딩

**새 파일**: `mobile_deepfake_detector/src/utils/video_compression.py`

**구현 코드**:
```python
"""
YouTube H.264 압축 시뮬레이션 유틸리티

References:
    - YouTube CRF 범위: 23-28 (1080p standard)
    - arXiv:2508.08765: Social network compression emulation
"""

import subprocess
import tempfile
import shutil
from pathlib import Path
from typing import Optional
import numpy as np


def h264_compression(video_path: Path,
                     crf: int = 28,
                     preset: str = 'fast',
                     output_path: Optional[Path] = None) -> Path:
    """
    H.264 코덱으로 비디오 재인코딩 (YouTube 압축 시뮬레이션)

    Args:
        video_path: 입력 비디오 경로
        crf: Constant Rate Factor (낮을수록 고품질)
            - 23: 고품질 (YouTube 1080p)
            - 28: 중품질 (YouTube 720p, 기본값)
            - 33: 저품질 (YouTube 480p)
        preset: 인코딩 속도 (ultrafast, fast, medium, slow)
        output_path: 출력 경로 (None이면 임시 파일)

    Returns:
        compressed_video_path: 압축된 비디오 경로

    Note:
        - CRF 범위: 0 (무손실) ~ 51 (최저 품질)
        - YouTube 전형적 CRF: 23-28
        - 오디오: AAC 128kbps로 재인코딩
    """
    if output_path is None:
        # 임시 파일 생성
        tmp_file = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
        output_path = Path(tmp_file.name)
        tmp_file.close()

    # FFmpeg 명령어 구성
    cmd = [
        'ffmpeg', '-y',  # Overwrite output
        '-i', str(video_path),  # Input
        '-c:v', 'libx264',  # H.264 codec
        '-crf', str(crf),  # Quality
        '-preset', preset,  # Speed
        '-c:a', 'aac',  # Audio codec
        '-b:a', '128k',  # Audio bitrate
        '-movflags', '+faststart',  # Web optimization
        str(output_path)
    ]

    # 실행
    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            timeout=300  # 5분 타임아웃
        )
        return output_path
    except subprocess.CalledProcessError as e:
        # 에러 시 원본 반환
        print(f"H.264 compression failed: {e.stderr.decode()}")
        return video_path
    except subprocess.TimeoutExpired:
        print(f"H.264 compression timeout for {video_path}")
        return video_path


def youtube_style_compression(video_path: Path,
                               crf_range=(23, 28),
                               output_path: Optional[Path] = None) -> Path:
    """
    YouTube 스타일 랜덤 압축

    Args:
        video_path: 입력 비디오
        crf_range: CRF 범위 (기본: 23-28)
        output_path: 출력 경로

    Returns:
        compressed_video_path: 압축된 비디오
    """
    crf = np.random.randint(*crf_range)
    return h264_compression(video_path, crf=crf, output_path=output_path)


def batch_compress_videos(video_dir: Path,
                           output_dir: Path,
                           crf_range=(23, 28),
                           apply_prob=0.5) -> None:
    """
    배치 비디오 압축 (전처리용)

    Args:
        video_dir: 입력 비디오 디렉토리
        output_dir: 출력 디렉토리
        crf_range: CRF 범위
        apply_prob: 압축 적용 확률
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    for video_path in video_dir.glob('*.mp4'):
        if np.random.random() < apply_prob:
            # 압축 적용
            output_path = output_dir / video_path.name
            compressed_path = youtube_style_compression(
                video_path,
                crf_range=crf_range,
                output_path=output_path
            )
            print(f"✓ Compressed: {video_path.name}")
        else:
            # 원본 복사
            shutil.copy(video_path, output_dir / video_path.name)
            print(f"○ Skipped: {video_path.name}")


# 사용 예시
if __name__ == '__main__':
    # 단일 영상 압축
    video = Path('test_video.mp4')
    compressed = youtube_style_compression(video, crf_range=(23, 28))
    print(f"Compressed: {compressed}")

    # 배치 압축
    batch_compress_videos(
        video_dir=Path('raw_videos/'),
        output_dir=Path('compressed_videos/'),
        crf_range=(23, 28),
        apply_prob=0.5
    )
```

**통합 방법 1: 전처리 시 적용** (권장)
```python
# preprocess_parallel.py 수정
from src.utils.video_compression import youtube_style_compression

def process_single_video(video_info, ...):
    video_path = video_info['path']

    # YouTube 압축 적용 (확률 0.5)
    if apply_compression and np.random.random() < 0.5:
        compressed_path = youtube_style_compression(video_path, crf_range=(23, 28))
        video_path = compressed_path

    # 기존 전처리 진행
    preprocessor = ShortsPreprocessor(...)
    result = preprocessor.preprocess_video(video_path)

    # 임시 파일 정리
    if compressed_path and compressed_path != video_info['path']:
        compressed_path.unlink()  # 삭제

    return result
```

**통합 방법 2: 학습 시 적용** (대안)
```python
# dataset.py에서 __getitem__() 호출 전 압축
# 단점: 매 epoch마다 재압축 (느림)
# 권장하지 않음
```

**예상 효과**: +10-15% 정확도 (JPEG과 조합 시)
**구현 시간**: 2일
**리스크**: MEDIUM (FFmpeg 설치 필요, 처리 시간 증가)

**주의사항**:
1. **Phoneme 정렬 타이밍**: 압축 BEFORE 또는 AFTER?
   - **권장**: 원본 비디오로 phoneme 정렬 → 압축 → feature 추출
   - 이유: WhisperX/Wav2Vec2가 고품질 오디오에서 더 정확
2. **임시 파일 관리**: 압축된 비디오는 사용 후 삭제
3. **처리 시간**: 30초 영상 압축에 ~3-5초 소요

---

### Day 5: 강화된 Visual/Audio 증강

#### Task 1.3: 기존 증강 파라미터 조정

**파일**: `mobile_deepfake_detector/src/data/augmentation.py`

**현재 구현**:
```python
# Line 66-83: VisualAugmentation
class VisualAugmentation:
    def __init__(self):
        self.color_jitter = transforms.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.2
        )
        self.noise_std = 0.02
        self.blur_kernel = (3, 5)
```

**수정 사항**:
```python
class VisualAugmentation:
    def __init__(self, youtube_mode=False):
        """
        Args:
            youtube_mode: YouTube 환경 시뮬레이션 모드 (강화된 증강)
        """
        self.youtube_mode = youtube_mode

        if youtube_mode:
            # YouTube 강화 증강
            self.color_jitter = transforms.ColorJitter(
                brightness=0.3,  # 0.2 → 0.3
                contrast=0.3,    # 0.2 → 0.3
                saturation=0.2,  # 0.2 → 0.2 (유지)
                hue=0.05         # 새로 추가
            )
            self.noise_range = (0.01, 0.05)  # 범위 확대
            self.blur_kernel = (3, 7)  # 최대 커널 증가
            self.flip_prob = 0.3  # Horizontal flip 추가
            self.motion_blur_prob = 0.2  # Motion blur 추가
        else:
            # 기존 증강 (유지)
            self.color_jitter = transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2
            )
            self.noise_range = (0.02, 0.02)
            self.blur_kernel = (3, 5)
            self.flip_prob = 0.0
            self.motion_blur_prob = 0.0

    def apply_motion_blur(self, image: torch.Tensor) -> torch.Tensor:
        """Motion blur (카메라 흔들림 시뮬레이션)"""
        if np.random.random() > self.motion_blur_prob:
            return image

        # Convert to numpy
        img_np = image.permute(1, 2, 0).numpy()

        # Random motion blur angle
        angle = np.random.uniform(0, 180)
        kernel_size = 5

        # Create motion blur kernel
        kernel = np.zeros((kernel_size, kernel_size))
        kernel[int((kernel_size - 1) / 2), :] = np.ones(kernel_size)
        kernel = rotate(kernel, angle, reshape=False)
        kernel = kernel / kernel.sum()

        # Apply convolution
        blurred = cv2.filter2D(img_np, -1, kernel)
        return torch.from_numpy(blurred).permute(2, 0, 1)

    def apply_horizontal_flip(self, image: torch.Tensor) -> torch.Tensor:
        """Horizontal flip (확률적)"""
        if np.random.random() < self.flip_prob:
            return torch.flip(image, dims=[2])  # Width dimension
        return image

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        # 기존 증강
        images = self.color_jitter(images)

        # Gaussian noise (범위 확대)
        noise_std = np.random.uniform(*self.noise_range)
        noise = torch.randn_like(images) * noise_std
        images = torch.clamp(images + noise, 0, 1)

        # Gaussian blur
        kernel_size = random.choice([3, 5, 7] if self.youtube_mode else [3, 5])
        images = transforms.GaussianBlur(kernel_size)(images)

        # YouTube 전용 증강
        if self.youtube_mode:
            images = self.apply_motion_blur(images)
            images = self.apply_horizontal_flip(images)

        return images
```

**Audio 증강 완성** (SpecAugment):
```python
class AudioAugmentation:
    def __init__(self, youtube_mode=False):
        self.time_mask_param = 10
        self.freq_mask_param = 8 if youtube_mode else 0  # 새로 추가
        self.noise_std = 0.01

    def freq_mask(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Frequency masking (SpecAugment 완성)

        Args:
            audio: (T, F) MFCC features (F=40)

        Returns:
            Masked audio
        """
        if self.freq_mask_param == 0:
            return audio

        F = audio.size(1)  # 40 MFCC features
        f = random.randint(1, min(self.freq_mask_param, F))
        f0 = random.randint(0, F - f)
        audio[:, f0:f0+f] = 0
        return audio

    def __call__(self, audio: torch.Tensor) -> torch.Tensor:
        # Gaussian noise
        noise = torch.randn_like(audio) * self.noise_std
        audio = audio + noise

        # Time masking (기존)
        audio = self.time_mask(audio)

        # Frequency masking (새로 추가)
        audio = self.freq_mask(audio)

        return audio
```

**Config 업데이트**:
```yaml
# configs/train_pia.yaml
data:
  augmentation:
    youtube_mode: true  # YouTube 강화 증강 활성화
```

**예상 효과**: +5% 정확도
**구현 시간**: 1일
**리스크**: LOW

---

## 🎯 Week 2: 테스트 세트 재구성 + 재학습

### Day 6-7: 테스트 세트 균형 맞추기 (CRITICAL)

#### Task 2.1: 포맷 편향 해소

**현재 문제**:
```json
// test_urls.json (불균형)
Fake videos (3): youtube.com/watch?v= (가로 영상)
Real videos (10): youtube.com/shorts/ (세로 Shorts)

→ 모델이 "가로 = Fake, 세로 = Real"로 학습!
```

**해결책**: 균형잡힌 테스트 세트 구성

**새 파일**: `test_urls_balanced.json`
```json
[
  {
    "id": "fake_yt_horizontal_001",
    "url": "https://www.youtube.com/watch?v=npRMBqWaiRU",
    "label": "fake",
    "format": "horizontal",
    "platform": "youtube",
    "description": "유튜브 일반 영상 딥페이크"
  },
  {
    "id": "fake_yt_horizontal_002",
    "url": "https://www.youtube.com/watch?v=7bxSUzB45Bw",
    "label": "fake",
    "format": "horizontal",
    "platform": "youtube"
  },
  {
    "id": "fake_yt_horizontal_003",
    "url": "https://www.youtube.com/watch?v=31ihDg8TVBI",
    "label": "fake",
    "format": "horizontal",
    "platform": "youtube"
  },
  {
    "id": "fake_shorts_vertical_001",
    "url": "https://www.youtube.com/shorts/[찾아야함]",
    "label": "fake",
    "format": "vertical",
    "platform": "youtube_shorts",
    "description": "한국어 딥페이크 Shorts (수동 검색 필요)"
  },
  {
    "id": "fake_shorts_vertical_002",
    "url": "https://www.youtube.com/shorts/[찾아야함]",
    "label": "fake",
    "format": "vertical",
    "platform": "youtube_shorts"
  },
  {
    "id": "fake_shorts_vertical_003",
    "url": "https://www.youtube.com/shorts/[찾아야함]",
    "label": "fake",
    "format": "vertical",
    "platform": "youtube_shorts"
  },
  {
    "id": "real_yt_horizontal_001",
    "url": "https://www.youtube.com/watch?v=[찾아야함]",
    "label": "real",
    "format": "horizontal",
    "platform": "youtube",
    "description": "한국어 일반 유튜브 영상 (뉴스/인터뷰/브이로그)"
  },
  {
    "id": "real_yt_horizontal_002",
    "url": "https://www.youtube.com/watch?v=[찾아야함]",
    "label": "real",
    "format": "horizontal",
    "platform": "youtube"
  },
  {
    "id": "real_yt_horizontal_003",
    "url": "https://www.youtube.com/watch?v=[찾아야함]",
    "label": "real",
    "format": "horizontal",
    "platform": "youtube"
  },
  {
    "id": "real_shorts_vertical_001",
    "url": "https://www.youtube.com/shorts/dNGShoVh9ko",
    "label": "real",
    "format": "vertical",
    "platform": "youtube_shorts"
  },
  {
    "id": "real_shorts_vertical_002",
    "url": "https://www.youtube.com/shorts/4zshUzAYSLw",
    "label": "real",
    "format": "vertical",
    "platform": "youtube_shorts"
  },
  {
    "id": "real_shorts_vertical_003",
    "url": "https://www.youtube.com/shorts/BHpvk4QxJvg",
    "label": "real",
    "format": "vertical",
    "platform": "youtube_shorts"
  },
  {
    "id": "real_shorts_vertical_004",
    "url": "https://www.youtube.com/shorts/cM6_QIiZ4pU",
    "label": "real",
    "format": "vertical",
    "platform": "youtube_shorts"
  },
  {
    "id": "real_shorts_vertical_005",
    "url": "https://www.youtube.com/shorts/IUmC0UTEV5k",
    "label": "real",
    "format": "vertical",
    "platform": "youtube_shorts"
  },
  {
    "id": "real_shorts_vertical_006",
    "url": "https://www.youtube.com/shorts/xBQsHXDd3oM",
    "label": "real",
    "format": "vertical",
    "platform": "youtube_shorts"
  },
  {
    "id": "real_shorts_vertical_007",
    "url": "https://www.youtube.com/shorts/vj2nX_xGRSU",
    "label": "real",
    "format": "vertical",
    "platform": "youtube_shorts"
  }
]
```

**구성 요약**:
- **총 16개 영상**
- Fake: 6개 (가로 3 + 세로 3)
- Real: 10개 (가로 3 + 세로 7)
- 포맷 균형: 가로 6개, 세로 10개

**수동 검색 필요 (6개)**:
1. Fake Shorts 3개: "한국어 딥페이크 Shorts" 키워드 검색
   - 검색어: "korea deepfake shorts", "한국 딥페이크", "AI 합성"
2. Real 가로 3개: 한국어 일반 YouTube 영상
   - 뉴스 인터뷰, 브이로그, 인터뷰 등
   - 조건: 얼굴 잘 보임, 음성 명확

**검색 가이드**:
```bash
# YouTube 검색 쿼리
Fake Shorts:
- "korea deepfake" + filter:shorts
- "한국 딥페이크" + duration:<1min
- "AI face swap korean"

Real 가로:
- "한국 인터뷰" + duration:1-5min
- "korea vlog face cam"
- "한국 뉴스 앵커"
```

**예상 시간**: 1.5일 (검색 + 다운로드 + 검증)
**리스크**: MEDIUM (적절한 Fake Shorts 찾기 어려움)

**대안** (검색 실패 시):
1. AI Hub 데이터로 Shorts 시뮬레이션 (9:16 크롭 + 압축)
2. 최소 구성: Fake Shorts 1-2개만 추가 (최소 균형)

---

### Day 8-9: 종횡비 증강 구현

#### Task 2.2: Aspect Ratio Augmentation

**새 파일**: `mobile_deepfake_detector/src/data/aspect_ratio_augmentation.py`

```python
"""
종횡비 증강 (Aspect Ratio Augmentation)

Purpose:
    - 가로/세로 영상 다양성 확보
    - 포맷 편향 방지 (horizontal/vertical bias)
    - YouTube Shorts 대응 (9:16 vertical format)
"""

import cv2
import numpy as np
import random
from typing import Tuple, Optional


class AspectRatioAugmentation:
    """종횡비 다양화 증강"""

    def __init__(self,
                 ratios=[16/9, 9/16, 4/3, 1.0],
                 target_size=(224, 224),
                 apply_prob=0.3):
        """
        Args:
            ratios: 지원 종횡비 리스트
                - 16/9: YouTube 가로 (1.78)
                - 9/16: YouTube Shorts 세로 (0.56)
                - 4/3: 구형 카메라 (1.33)
                - 1.0: 정사각형
            target_size: 최종 출력 크기
            apply_prob: 증강 적용 확률
        """
        self.ratios = ratios
        self.target_size = target_size
        self.apply_prob = apply_prob

    def crop_to_ratio(self,
                      frame: np.ndarray,
                      target_ratio: float) -> np.ndarray:
        """
        종횡비에 맞게 크롭

        Args:
            frame: (H, W, 3) input frame
            target_ratio: 목표 종횡비 (W/H)

        Returns:
            Cropped frame
        """
        h, w = frame.shape[:2]
        current_ratio = w / h

        if abs(current_ratio - target_ratio) < 0.01:
            # 이미 목표 비율
            return frame

        if target_ratio > current_ratio:
            # 현재가 더 세로로 길음 → 세로 크롭
            new_h = int(w / target_ratio)
            crop_top = random.randint(0, max(0, h - new_h))
            frame = frame[crop_top:crop_top+new_h, :, :]
        else:
            # 현재가 더 가로로 길음 → 가로 크롭
            new_w = int(h * target_ratio)
            crop_left = random.randint(0, max(0, w - new_w))
            frame = frame[:, crop_left:crop_left+new_w, :]

        return frame

    def pad_to_ratio(self,
                     frame: np.ndarray,
                     target_ratio: float) -> np.ndarray:
        """
        종횡비에 맞게 패딩 (검은색)

        Args:
            frame: (H, W, 3) input frame
            target_ratio: 목표 종횡비 (W/H)

        Returns:
            Padded frame
        """
        h, w = frame.shape[:2]
        current_ratio = w / h

        if abs(current_ratio - target_ratio) < 0.01:
            return frame

        if target_ratio > current_ratio:
            # 가로로 패딩
            new_w = int(h * target_ratio)
            pad_left = (new_w - w) // 2
            pad_right = new_w - w - pad_left
            frame = cv2.copyMakeBorder(
                frame, 0, 0, pad_left, pad_right,
                cv2.BORDER_CONSTANT, value=0
            )
        else:
            # 세로로 패딩
            new_h = int(w / target_ratio)
            pad_top = (new_h - h) // 2
            pad_bottom = new_h - h - pad_top
            frame = cv2.copyMakeBorder(
                frame, pad_top, pad_bottom, 0, 0,
                cv2.BORDER_CONSTANT, value=0
            )

        return frame

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """
        종횡비 증강 적용

        Args:
            frame: (H, W, 3) input frame

        Returns:
            (224, 224, 3) augmented frame
        """
        if np.random.random() > self.apply_prob:
            # 증강 스킵: 기본 리사이즈
            return cv2.resize(frame, self.target_size)

        # 랜덤 종횡비 선택
        target_ratio = random.choice(self.ratios)

        # 크롭 vs 패딩 (50% 확률)
        if random.random() < 0.5:
            frame = self.crop_to_ratio(frame, target_ratio)
        else:
            frame = self.pad_to_ratio(frame, target_ratio)

        # 최종 리사이즈
        return cv2.resize(frame, self.target_size)


# Usage example
if __name__ == '__main__':
    import matplotlib.pyplot as plt

    # Load sample frame
    frame = cv2.imread('sample_frame.jpg')

    # Create augmentation
    aug = AspectRatioAugmentation(
        ratios=[16/9, 9/16, 4/3, 1.0],
        apply_prob=1.0  # Always apply for demo
    )

    # Apply augmentation multiple times
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.flatten()

    for i, ax in enumerate(axes):
        aug_frame = aug(frame)
        ax.imshow(cv2.cvtColor(aug_frame, cv2.COLOR_BGR2RGB))
        ax.set_title(f'Augmentation {i+1}')
        ax.axis('off')

    plt.tight_layout()
    plt.savefig('aspect_ratio_augmentation_demo.png', dpi=150)
    print("Demo saved to aspect_ratio_augmentation_demo.png")
```

**통합**: `preprocessing.py`에 추가
```python
from src.data.aspect_ratio_augmentation import AspectRatioAugmentation

class ShortsPreprocessor:
    def __init__(self, ..., apply_aspect_aug=False):
        self.apply_aspect_aug = apply_aspect_aug
        if apply_aspect_aug:
            self.aspect_aug = AspectRatioAugmentation(
                ratios=[16/9, 9/16, 4/3, 1.0],
                apply_prob=0.3
            )

    def extract_frames(self, video_path):
        frames = []
        cap = cv2.VideoCapture(str(video_path))

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Aspect ratio augmentation (if enabled)
            if self.apply_aspect_aug:
                frame = self.aspect_aug(frame)
            else:
                frame = cv2.resize(frame, (224, 224))

            frames.append(frame)

        return np.array(frames)
```

**예상 효과**: +5-10% 정확도 (포맷 편향 제거)
**구현 시간**: 1.5일
**리스크**: LOW

---

### Day 10-11: 재학습 및 평가

#### Task 2.3: YouTube 압축 증강으로 재학습

**Config 최종 수정**: `configs/train_pia.yaml`
```yaml
# YouTube Compression Augmentation Configuration
data:
  dataset_path: 'preprocessed_data_real'

  augmentation:
    # YouTube 압축 시뮬레이션
    youtube_compression:
      enabled: true
      jpeg_quality_range: [30, 70]  # 교수님 권장 범위
      h264_crf_range: [23, 28]      # YouTube 전형적 CRF
      apply_prob: 0.6                # 60% 샘플에 적용
      both_classes: true             # Real + Fake 모두 적용

    # 강화된 Visual 증강
    visual:
      youtube_mode: true  # 강화 증강 모드
      color_jitter:
        brightness: 0.3
        contrast: 0.3
        saturation: 0.2
        hue: 0.05
      gaussian_noise:
        std_range: [0.01, 0.05]  # 범위 확대
      gaussian_blur:
        kernel_range: [3, 7]
      motion_blur:
        enabled: true
        prob: 0.2
      horizontal_flip:
        enabled: true
        prob: 0.3
      aspect_ratio:
        enabled: true
        ratios: [1.78, 0.56, 1.33, 1.0]  # 16:9, 9:16, 4:3, 1:1
        prob: 0.3

    # 완성된 Audio 증강 (SpecAugment)
    audio:
      time_mask: true
      time_mask_param: 10
      freq_mask: true  # 새로 추가
      freq_mask_param: 8
      gaussian_noise:
        std: 0.01

training:
  epochs: 25  # 15 → 25 (증강 데이터 학습 시간)
  batch_size: 16
  learning_rate: 0.0001
  weight_decay: 0.0001

  # Early stopping
  early_stopping:
    patience: 5
    monitor: 'val_accuracy'

  # Learning rate scheduler
  lr_scheduler:
    type: 'ReduceLROnPlateau'
    patience: 3
    factor: 0.5
    min_lr: 0.00001

  # Class balancing
  class_weights: [5.0, 1.0]  # [Real, Fake] (84% Fake → weight down)

  # Mixed precision training
  mixed_precision: true

model:
  # PIA Model Configuration
  num_phonemes: 14
  frames_per_phoneme: 5
  image_size: 112
  arcface_dim: 512
  geo_dim: 1
  embed_dim: 128
  num_heads: 4
  num_classes: 2
  dropout: 0.1

# Logging
logging:
  log_dir: 'outputs/pia_youtube_compressed'
  tensorboard: true
  save_every: 5  # Save checkpoint every 5 epochs
```

**학습 실행**:
```bash
# Activate environment
conda activate deepfake_fixed

# Start training
cd mobile_deepfake_detector
python scripts/train_pia.py --config configs/train_pia.yaml

# Expected duration: ~18-24 hours for 25 epochs (RTX 3060 Ti)
```

**학습 모니터링**:
```bash
# Terminal 1: Training
python scripts/train_pia.py --config configs/train_pia.yaml

# Terminal 2: TensorBoard
tensorboard --logdir outputs/pia_youtube_compressed/tensorboard --port 6006
# Visit: http://localhost:6006

# Terminal 3: GPU monitoring
watch -n 1 nvidia-smi  # Linux
# Or PowerShell: while($true) { nvidia-smi; sleep 1; cls }
```

**평가 실행**:
```bash
# 균형잡힌 테스트 세트로 평가
python scripts/test_pia_from_urls.py \
    --urls ../test_urls_balanced.json \
    --checkpoint outputs/pia_youtube_compressed/checkpoints/best.pth \
    --output-dir outputs/url_test_phase1 \
    --config configs/train_pia.yaml

# Expected output:
# - accuracy: 50-65% (target)
# - real_recall: 50-70%
# - fake_recall: 50-70%
```

**성공 기준**:
- ✅ Training 완료 (25 epochs, no crashes)
- ✅ Validation accuracy ≥ 95% (in-distribution)
- ✅ YouTube test accuracy ≥ 50% (out-of-distribution)
- ✅ Real Recall ≥ 50% (현재 30% → +20%)
- ✅ Fake Recall ≥ 50% (현재 33% → +17%)

**예상 시간**: 1.5일 (학습 18-24시간 포함)

---

## 📁 파일 구조 (최종)

```
mobile_deepfake_detector/
├── src/
│   ├── data/
│   │   ├── phoneme_dataset.py              [수정 +80 lines]
│   │   │   └── apply_youtube_compression()  [새 함수]
│   │   ├── augmentation.py                 [수정 +50 lines]
│   │   │   ├── youtube_mode 파라미터 추가
│   │   │   ├── motion_blur() 추가
│   │   │   ├── horizontal_flip() 추가
│   │   │   └── freq_mask() 추가 (SpecAugment 완성)
│   │   └── aspect_ratio_augmentation.py    [신규 150 lines]
│   │       └── AspectRatioAugmentation 클래스
│   └── utils/
│       └── video_compression.py            [신규 180 lines]
│           ├── h264_compression()
│           ├── youtube_style_compression()
│           └── batch_compress_videos()
├── configs/
│   └── train_pia.yaml                      [수정 +40 lines]
│       └── YouTube 압축 증강 설정 추가
├── plans/
│   └── youtube_compression_augmentation_phase1_1112.md  [이 문서]
├── test_urls_balanced.json                 [신규]
│   └── 16개 균형잡힌 테스트 URL
└── outputs/
    └── pia_youtube_compressed/             [학습 결과]
        ├── checkpoints/
        │   └── best.pth
        ├── tensorboard/
        └── train.log
```

**총 코드 변경량**:
- 신규: 410 lines (video_compression.py 180 + aspect_ratio_aug.py 150 + test_urls 80)
- 수정: 170 lines (phoneme_dataset 80 + augmentation 50 + config 40)
- **합계**: ~580 lines

---

## 📊 예상 성능 개선

### Before (현재)
| 테스트 조건 | Accuracy | Real Recall | Fake Recall |
|------------|----------|-------------|-------------|
| Baseline (no aug) | 23.1% | 0% | 100% |
| Real-only aug | 23.1% | 20% | 0% |
| Both aug (현재 최고) | **30.8%** | 30% | 33% |

### After Phase 1 (압축 증강 + 균형 테스트 세트)
| 증강 조합 | Accuracy | Real Recall | Fake Recall |
|---------|----------|-------------|-------------|
| JPEG only | 40-45% | 40-50% | 40-50% |
| JPEG + H.264 | 45-55% | 45-60% | 45-60% |
| JPEG + H.264 + Visual | **50-60%** | 50-65% | 50-65% |
| **Full Phase 1** | **50-65%** | **50-70%** | **50-70%** |

**개선폭**:
- Accuracy: +20-35% (30.8% → 50-65%)
- Real Recall: +20-40% (30% → 50-70%)
- Fake Recall: +17-37% (33% → 50-70%)

**근거**:
- arXiv:2508.08765 논문에서 압축 시뮬레이션으로 +15-20% 개선 입증
- DFDC 챌린지 상위권 팀들이 압축 증강으로 큰 성능 향상 달성
- 테스트 세트 균형으로 포맷 편향 제거 (+5-10%)

---

## ⚠️ 리스크 관리

### Risk 1: H.264 압축이 Phoneme 정렬 파괴
**문제**: 압축된 오디오에서 WhisperX/Wav2Vec2 정렬 실패 가능

**완화 방안**:
1. **순서 조정**:
   ```
   원본 비디오 → Phoneme 정렬 (WhisperX) → 압축 → Feature 추출
   ```
2. **이유**: 고품질 오디오에서 phoneme 정렬이 더 정확
3. **구현**: `preprocess_parallel.py`에서 순서 제어

**테스트 방법**:
- 10개 샘플로 정렬 품질 비교 (압축 전 vs 후)
- Phoneme accuracy < 80%이면 압축 AFTER 정렬 적용

---

### Risk 2: H.264 압축 처리 시간 증가
**문제**: 30초 영상 압축에 ~3-5초 소요 → 전처리 시간 2-3배 증가

**완화 방안**:
1. **오프라인 압축**: 전처리 시 한 번만 적용 (학습 시 재압축 X)
2. **Multiprocessing**: 기존 6 workers 유지
3. **선택적 적용**: `apply_prob=0.5` (50% 샘플만)

**예상 시간**:
- 기존: 682 videos × 2분 = ~22시간
- Phase 1: 682 videos × 3분 = ~34시간
- 증가: +12시간 (1회만)

---

### Risk 3: FFmpeg 미설치 환경
**문제**: Windows에서 FFmpeg 설치 안 된 경우

**완화 방안**:
1. **설치 가이드** 제공:
   ```bash
   # Windows (Chocolatey)
   choco install ffmpeg

   # Or download: https://ffmpeg.org/download.html
   # Add to PATH
   ```
2. **Fallback**: FFmpeg 없으면 JPEG만 사용 (H.264 스킵)
3. **Error handling**: `video_compression.py`에서 FFmpeg 체크

---

### Risk 4: 테스트 세트 수집 실패
**문제**: 한국어 Fake Shorts 3개 찾기 어려움

**완화 방안**:
1. **최소 구성**: 1-2개만 추가 (최소 균형)
2. **AI Hub 시뮬레이션**:
   ```python
   # AI Hub 비디오를 Shorts 스타일로 변환
   - 9:16 세로 크롭
   - H.264 CRF 28 압축
   - 라벨: fake (원본이 fake이므로)
   ```
3. **영어 영상 사용**: 한국어 없으면 영어 Shorts로 대체 (visual-only 테스트)

---

### Risk 5: 과도한 증강으로 성능 악화
**문제**: 증강이 너무 강하면 원본 특징 손실

**완화 방안**:
1. **Ablation Study**: 증강 하나씩 추가하며 검증
   ```
   Baseline → +JPEG → +H.264 → +Visual → +Audio
   ```
2. **Validation 모니터링**: Val accuracy 떨어지면 증강 강도 감소
3. **점진적 증가**: 확률 0.3 → 0.5 → 0.7 단계적 조정

---

## 📈 Ablation Study 계획

**목적**: 각 증강의 기여도 분석

| 실험 | 증강 조합 | 예상 Accuracy | 비고 |
|-----|---------|--------------|------|
| Exp 1 | Baseline (no aug) | 30.8% | 현재 최고 |
| Exp 2 | + JPEG (30-70) | 40-45% | +10-15% |
| Exp 3 | + H.264 (CRF 23-28) | 45-50% | +5% |
| Exp 4 | + Enhanced Visual | 48-55% | +3-5% |
| Exp 5 | + SpecAugment (freq) | 50-58% | +2-3% |
| Exp 6 | + Aspect Ratio | 50-60% | +2-5% |
| **Exp 7 (Full)** | **All Phase 1** | **50-65%** | **Target** |

**실행 계획**:
- Exp 1-3: Day 10 실행 (압축 효과 검증)
- Exp 4-7: Day 11 실행 (전체 조합 검증)
- 각 실험: 5 epochs 빠른 학습 (비교용)
- 최종 Full: 25 epochs 완전 학습

---

## ✅ 체크리스트

### Week 1 완료 조건
- [ ] JPEG 압축 증강 구현 완료 (`phoneme_dataset.py` 수정)
- [ ] H.264 압축 유틸리티 구현 완료 (`video_compression.py` 생성)
- [ ] 강화된 Visual/Audio 증강 구현 (`augmentation.py` 수정)
- [ ] 단위 테스트 통과 (10개 샘플로 검증)
- [ ] Config 파일 업데이트 (`train_pia.yaml`)

### Week 2 완료 조건
- [ ] 균형잡힌 테스트 세트 구성 (`test_urls_balanced.json` 생성)
- [ ] 종횡비 증강 구현 (`aspect_ratio_augmentation.py` 생성)
- [ ] 전처리 완료 (682 train samples)
- [ ] 학습 완료 (25 epochs, no errors)
- [ ] 평가 완료 (accuracy ≥ 50%)

### 최종 Deliverables
- [ ] 학습된 모델 checkpoint (`best.pth`)
- [ ] 테스트 결과 JSON (`results_20251112_*.json`)
- [ ] TensorBoard 학습 곡선
- [ ] Phase 1 완료 보고서 (accuracy, real/fake recall, confusion matrix)

---

## 🚀 실행 순서 요약

### Week 1: Implementation
```bash
# Day 1-2: JPEG 압축
1. Edit phoneme_dataset.py → apply_youtube_compression()
2. Test on 10 samples
3. Integrate with KoreanPhonemeDataset

# Day 3-4: H.264 압축
1. Create video_compression.py
2. Test FFmpeg integration
3. Add to preprocess_parallel.py

# Day 5: 강화 증강
1. Edit augmentation.py → youtube_mode
2. Add motion_blur(), freq_mask()
3. Update config
```

### Week 2: Testing & Training
```bash
# Day 6-7: 테스트 세트
1. Search for 6 missing videos
2. Create test_urls_balanced.json
3. Validate format distribution

# Day 8-9: 종횡비 증강
1. Create aspect_ratio_augmentation.py
2. Integrate with preprocessing
3. Test on various formats

# Day 10-11: 학습 + 평가
1. Update train_pia.yaml config
2. Start training (25 epochs)
3. Run evaluation on test_urls_balanced.json
4. Generate Phase 1 report
```

---

## 📚 참고 자료

### 논문
1. **arXiv:2508.08765** - "Bridging the Gap: Social Network Compression Emulation" (2024)
   - YouTube/Facebook 압축 파이프라인 추정
   - CRF 기반 압축 시뮬레이션 제안
   - 실제 SNS 환경에서 +15-20% 정확도 향상

2. **DFDC Challenge** - Meta Deepfake Detection Challenge (2020)
   - 상위권 팀들의 압축 증강 전략
   - JPEG quality 70-95% 사용
   - EfficientNet-B7 + 주파수 도메인 분석

3. **ResearchGate: 362511817** - "Improving Deepfake Video Detection Using Data Augmentation"
   - GridMask, CutMix 효과 검증
   - Celeb-DF 데이터셋 적용 결과

4. **Interspeech 2019** - "SpecAugment: A Simple Data Augmentation Method for ASR"
   - Time/Frequency masking 제안
   - 음성 인식 → 딥페이크 탐지 확장

### 라이브러리
```bash
pip install albumentations>=1.3.0      # JPEG compression, visual aug
pip install ffmpeg-python>=0.2.0       # H.264 compression
pip install opencv-python>=4.8.0       # Video/image processing
pip install torch>=2.0.0               # PyTorch
pip install torchvision>=0.15.0        # Image transforms
```

### 코드 예시
- **Albumentations JPEG**: https://albumentations.ai/docs/api_reference/augmentations/transforms/#albumentations.augmentations.transforms.ImageCompression
- **FFmpeg Python**: https://github.com/kkroening/ffmpeg-python
- **PyTorch Data Augmentation**: https://pytorch.org/vision/stable/transforms.html

---

## 💡 추가 권장 사항

### 1. 모델 앙상블 (최종 성능 향상)
Phase 1 완료 후 고려:
```python
# Ensemble approach
predictions = 0.6 * model_compressed.predict(x) + \
              0.4 * model_baseline.predict(x)
```

### 2. 점진적 학습 (Progressive Training)
```yaml
# Curriculum learning
Stage 1 (epoch 1-10): Light augmentation (prob=0.3)
Stage 2 (epoch 11-20): Medium augmentation (prob=0.5)
Stage 3 (epoch 21-25): Full augmentation (prob=0.7)
```

### 3. Test-Time Augmentation (TTA)
```python
# Average predictions over multiple augmentations
def tta_predict(model, video, n_aug=5):
    predictions = []
    for _ in range(n_aug):
        aug_video = apply_augmentation(video)
        pred = model(aug_video)
        predictions.append(pred)
    return np.mean(predictions, axis=0)
```

---

## 📞 지원 및 문의

### 구현 중 문제 발생 시
1. **FFmpeg 오류**: `video_compression.py` 내 에러 핸들링 확인
2. **메모리 부족**: Batch size 감소 (16 → 8)
3. **학습 불안정**: Learning rate 감소 (0.0001 → 0.00005)
4. **Phoneme 정렬 실패**: 압축 순서 변경 (정렬 후 압축)

### 디버깅 팁
```python
# 증강 시각화
from torchvision.utils import save_image
for i, (img, label) in enumerate(dataloader):
    if i == 0:
        save_image(img, f'debug_aug_batch0.png')
        break

# 학습 진행 모니터링
tensorboard --logdir outputs/pia_youtube_compressed/tensorboard
```

---

**작성**: AI Research Team
**승인**: [교수님 승인 대기]
**다음 단계**: Phase 2 계획 (GridMask, 배경 노이즈) 작성
**예상 완료일**: 2025-11-26 (Phase 1 종료)
