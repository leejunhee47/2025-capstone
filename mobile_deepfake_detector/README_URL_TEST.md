# Real Shorts URL Testing Guide

실제 TikTok/Reels/YouTube Shorts에서 딥페이크 탐지 모델 성능을 측정하는 가이드입니다.

## Overview

- **목적**: 실제 쇼츠 환경(필터, 편집, 압축)에서 모델 성능 평가
- **현재 성능**: 94.74% (KoDF 데이터셋 - 스튜디오 품질)
- **예상 성능**: 60-75% (실제 쇼츠)

## Prerequisites

### 1. yt-dlp 설치

```bash
pip install yt-dlp
```

### 2. FFmpeg 확인

Audio 추출을 위해 FFmpeg가 필요합니다:

```bash
# 설치 확인
ffmpeg -version

# Windows: Chocolatey로 설치
choco install ffmpeg

# 또는 https://ffmpeg.org/download.html 에서 직접 다운로드
```

## Step 1: 링크 수집

### 수집 가이드

**Fake 영상**: 20-25개
- **Clean (10개)**: 스튜디오 품질, 정면, 깨끗한 조명
- **Filtered (5개)**: 뷰티 필터, 색보정, Instagram AR 효과
- **Fast editing (5개)**: 빠른 컷편집, 줌인/아웃, 트랜지션

**Real 영상**: 10-15개
- **Normal (7개)**: 일반 인플루언서, 자연스러운 조명
- **Filtered (3개)**: 필터 적용된 실제 영상

### URL 수집 팁

1. **TikTok**:
   - 영상 우클릭 → "링크 복사"
   - 예: `https://www.tiktok.com/@username/video/1234567890`

2. **Instagram Reels**:
   - Reels 우클릭 → "링크 복사"
   - 예: `https://www.instagram.com/reel/ABC123DEF456/`

3. **YouTube Shorts**:
   - Shorts 우클릭 → "동영상 URL 복사"
   - 예: `https://www.youtube.com/shorts/Xyz789Abc`

### test_urls.json 작성

`E:\capstone\test_urls.json` 파일을 생성하고 다음 형식으로 작성:

```json
[
  {
    "id": "fake_001",
    "url": "https://www.tiktok.com/@username/video/123456789",
    "label": "fake",
    "platform": "tiktok",
    "description": "깨끗한 정면 딥페이크"
  },
  {
    "id": "real_001",
    "url": "https://www.instagram.com/reel/ABC123/",
    "label": "real",
    "platform": "reels",
    "description": "일반 인플루언서 영상"
  }
]
```

**필드 설명**:
- `id`: 고유 식별자 (예: `fake_001`, `real_001`)
- `url`: 비디오 URL
- `label`: `"fake"` 또는 `"real"`
- `platform`: `"tiktok"`, `"reels"`, `"youtube_shorts"`
- `description`: 영상 설명 (선택사항)

**참고**: `E:\capstone\test_urls_example.json` 파일에 10개 예시가 있습니다.

## Step 2: 테스트 실행

### 기본 실행

```bash
cd E:\capstone\mobile_deepfake_detector

# 전체 테스트 (다운로드 + inference)
python scripts/test_from_urls.py \
    --urls ../test_urls.json \
    --checkpoint models/checkpoints/korean/best.pth \
    --config configs/train_teacher.yaml \
    --output outputs/url_test \
    --device cuda
```

### 재실행 (이미 다운로드된 경우)

```bash
python scripts/test_from_urls.py \
    --urls ../test_urls.json \
    --checkpoint models/checkpoints/korean/best.pth \
    --output outputs/url_test \
    --skip-download
```

### CPU 실행

```bash
python scripts/test_from_urls.py \
    --urls ../test_urls.json \
    --checkpoint models/checkpoints/korean/best.pth \
    --device cpu
```

## Step 3: 결과 확인

### 출력 파일

```
outputs/url_test/
├── downloads/                      # 다운로드된 비디오
│   ├── fake_001.mp4
│   ├── fake_002.mp4
│   └── real_001.mp4
├── results_20251015_143020.json   # 상세 결과 JSON
├── confusion_matrix_20251015_143020.png  # Confusion matrix 시각화
└── test.log                        # 실행 로그
```

### results.json 구조

```json
{
  "timestamp": "20251015_143020",
  "config": {
    "checkpoint": "models/checkpoints/korean/best.pth",
    "config": "configs/train_teacher.yaml",
    "device": "cuda"
  },
  "summary": {
    "total": 30,
    "successful": 28,
    "failed": 2,
    "accuracy": 0.68,
    "precision": 0.72,
    "recall": 0.65,
    "f1_score": 0.68
  },
  "results": [
    {
      "id": "fake_001",
      "url": "https://www.tiktok.com/...",
      "platform": "tiktok",
      "description": "깨끗한 정면 딥페이크",
      "true_label": "fake",
      "predicted_label": "fake",
      "confidence": 0.87,
      "probabilities": {
        "real": 0.13,
        "fake": 0.87
      },
      "correct": true
    }
  ],
  "platform_stats": {
    "tiktok": {
      "accuracy": 0.70,
      "correct": 14,
      "total": 20
    },
    "reels": {
      "accuracy": 0.60,
      "correct": 6,
      "total": 10
    }
  }
}
```

### 콘솔 출력 예시

```
==============================================================
[1/30] Processing: fake_001
  URL: https://www.tiktok.com/@username/video/123456789
  True Label: FAKE
  Platform: tiktok
Downloading fake_001 from tiktok...
✓ Downloaded: fake_001.mp4
  Prediction: FAKE (87.23%)
  Probabilities: Real=12.77%, Fake=87.23%
  Result: ✓ CORRECT
==============================================================

...

==============================================================
FINAL RESULTS
==============================================================
Total Videos: 30
Successful: 28
Failed: 2

Performance Metrics:
  Accuracy:  68.00%
  Precision: 72.00%
  Recall:    65.00%
  F1 Score:  68.00%

Confusion Matrix:
  TN=7, FP=3
  FN=6, TP=12

Per-Platform Accuracy:
  tiktok: 70.00% (14/20)
  reels: 60.00% (6/10)

==============================================================
MISCLASSIFIED VIDEOS:
==============================================================
  fake_filtered_002: True=FAKE, Pred=REAL (conf=72.34%)
    필터 적용된 딥페이크 (뷰티 필터 + 색보정)
  real_filtered_001: True=REAL, Pred=FAKE (conf=65.12%)
    필터 있는 실제 영상 (Reels 뷰티 필터)
```

## Expected Performance

### KoDF (학습 데이터)
- **Accuracy**: 94.74%
- 스튜디오 품질, 필터 없음, 깨끗한 조명

### Real Shorts (예상)
- **Clean shorts**: 75-85%
  - 스튜디오에 가까운 품질
  - 필터 없음, 정면

- **Filtered shorts**: 65-75%
  - 뷰티 필터, 색보정
  - Instagram/TikTok AR 효과

- **Fast editing**: 55-70%
  - 빠른 컷편집
  - 줌인/아웃, 트랜지션

- **Overall**: 60-75%
  - KoDF 대비 약 20-30% 하락 예상

## Troubleshooting

### Download Failed

**문제**: `✗ Failed to download fake_001: ...`

**해결책**:
1. URL이 올바른지 확인
2. 인터넷 연결 확인
3. 일부 플랫폼은 지역 제한 (VPN 사용)
4. Private 계정은 다운로드 불가

### CUDA Out of Memory

**문제**: `RuntimeError: CUDA out of memory`

**해결책**:
```bash
# CPU로 실행
python scripts/test_from_urls.py --urls ../test_urls.json --device cpu
```

### FFmpeg Error

**문제**: `ffmpeg: command not found`

**해결책**:
```bash
# Windows
choco install ffmpeg

# 또는 https://ffmpeg.org/download.html 에서 다운로드
# PATH에 추가 필요
```

### Preprocessing Failed

**문제**: `✗ Inference failed: preprocessing_failed`

**가능한 원인**:
- 비디오가 너무 짧음 (<15초)
- 오디오 트랙 없음
- 얼굴 감지 실패

**해결책**:
- 15-60초 영상 선택
- 오디오가 있는 영상 선택
- 얼굴이 명확한 영상 선택

## Analysis Guide

### 오분류 패턴 분석

#### 1. False Positives (Real → Fake로 오분류)

**원인**:
- 필터 효과가 강한 실제 영상
- 플랫폼 압축 artifacts
- 빠른 편집으로 인한 불연속성

**개선 방향**:
- Data augmentation 강화 (필터, 압축 시뮬레이션)
- Real 영상에 필터 적용하여 학습

#### 2. False Negatives (Fake → Real로 오분류)

**원인**:
- 품질이 매우 높은 딥페이크
- 짧은 노출 시간 (빠른 편집)
- 립싱크 품질이 매우 좋음

**개선 방향**:
- 더 정교한 딥페이크 데이터로 학습
- Attention mechanism 강화

### 플랫폼별 성능 차이

- **TikTok**: 높은 압축률 → artifacts 증가 → FP 증가 가능
- **Reels**: 강한 필터 → 실제 영상도 Fake로 분류될 위험
- **YouTube Shorts**: 상대적으로 높은 품질 → 성능 안정적

### 개선 우선순위

1. **False Positive 높음** (70% 이상)
   - 필터 augmentation 강화
   - Real 데이터 다양성 증가

2. **False Negative 높음** (30% 이상)
   - 더 정교한 Fake 데이터 추가
   - 모델 capacity 증가 (GRU hidden size)

3. **플랫폼별 편차 큼** (20% 이상 차이)
   - 플랫폼별 전처리 최적화
   - 플랫폼별 augmentation

## Next Steps

### 1. 결과 분석 후

- `results_*.json` 파일 분석
- Confusion matrix로 오분류 패턴 파악
- 플랫폼별 성능 비교

### 2. 모델 개선

성능이 낮을 경우:
1. **전처리 개선**: Aspect ratio bug 수정 (dataset_plan_1014.md 참조)
2. **Data augmentation**: 필터, 압축, 편집 효과 시뮬레이션
3. **Transfer learning**: ResNet-50 (pre-trained) 사용 고려
4. **새 데이터셋**: Deepfake-Eval-2024 추가

### 3. 재테스트

개선 후 동일한 `test_urls.json`으로 재테스트:
```bash
python scripts/test_from_urls.py \
    --urls ../test_urls.json \
    --checkpoint models/checkpoints/korean/improved.pth \
    --output outputs/url_test_v2
```

## FAQ

### Q1. 몇 개의 링크를 수집해야 하나요?

**A**: 최소 30개 (Fake 20, Real 10) 권장. 통계적 유의성을 위해 50개 이상 추천.

### Q2. 다운로드한 비디오는 어디에 저장되나요?

**A**: `outputs/url_test/downloads/` 디렉토리에 저장됩니다.

### Q3. 이미 다운로드한 비디오로 재실행할 수 있나요?

**A**: 네, `--skip-download` 플래그 사용:
```bash
python scripts/test_from_urls.py --urls ../test_urls.json --skip-download
```

### Q4. CPU로 실행하면 얼마나 느리나요?

**A**: GPU 대비 약 3-5배 느립니다. 30개 영상 기준 약 30-45분 소요.

### Q5. Private 계정의 영상을 테스트할 수 있나요?

**A**: 불가능합니다. Public 영상만 다운로드 가능합니다.

### Q6. 다운로드가 차단되면 어떻게 하나요?

**A**:
1. VPN 사용
2. 다른 플랫폼의 링크 시도
3. 직접 다운로드 후 `downloads/` 폴더에 `{id}.mp4` 형식으로 저장

## References

- **yt-dlp**: https://github.com/yt-dlp/yt-dlp
- **FFmpeg**: https://ffmpeg.org/
- **Model**: MMMS-BA (Audio-Visual-Lip Tri-modal)
- **Dataset**: Korean Deepfake Dataset (KoDF)

---

**Last Updated**: 2025-10-15
