# 딥페이크 탐지 모델 성능 평가

## 개요

이 프로젝트는 한국어 딥페이크 데이터셋(`dataset_sample`)을 사용하여 audio-visual 딥페이크 탐지 모델의 성능을 평가합니다.

## 데이터셋 구조

```
dataset_sample/
├── 원천데이터/
│   ├── train_변조/      # 변조된 비디오 (Fake)
│   └── train_원본/      # 원본 비디오 (Real)
└── 라벨링데이터/
    └── train_meta_data/
        ├── 변조영상_training_메타데이터.csv
        └── 원본영상_training_메타데이터.csv
```

## 설치

### 1. Python 패키지 설치

```bash
pip install -r requirements.txt
```

### 2. FFmpeg 설치 (오디오 추출에 필요)

**Windows:**
- [FFmpeg 다운로드](https://ffmpeg.org/download.html)
- 시스템 PATH에 추가

**Linux/Mac:**
```bash
# Ubuntu/Debian
sudo apt-get install ffmpeg

# Mac
brew install ffmpeg
```

## 사용 방법

### 1단계: 데이터 전처리

데이터셋 인덱스를 생성하고 train/test split을 만듭니다.

```bash
python preprocess_dataset.py
```

**출력:**
- `preprocessed_data/dataset_index.json` - 전체 데이터셋 인덱스
- `preprocessed_data/train_index.json` - 학습 세트 (80%)
- `preprocessed_data/test_index.json` - 테스트 세트 (20%)

### 2단계: 모델 평가

테스트 세트에서 모델 성능을 평가합니다.

```bash
python evaluate_model.py --test_index preprocessed_data/test_index.json --output_dir evaluation_results
```

**출력:**
- `evaluation_results/evaluation_results.json` - 평가 메트릭 (JSON)
- `evaluation_results/confusion_matrix.png` - Confusion Matrix 시각화

## 평가 지표

스크립트는 다음 메트릭을 계산합니다:

- **Accuracy** - 전체 정확도
- **Precision** - 정밀도 (Fake로 예측한 것 중 실제 Fake 비율)
- **Recall** - 재현율 (실제 Fake 중 Fake로 탐지한 비율)
- **F1 Score** - Precision과 Recall의 조화 평균
- **AUC** - ROC 곡선 아래 면적
- **Confusion Matrix** - 예측 vs 실제 레이블 매트릭스

## 특징 추출

모델은 3가지 모달리티의 특징을 추출합니다:

1. **오디오 특징 (Audio Features)**
   - MFCC (Mel-frequency cepstral coefficients)
   - 샘플링 레이트: 16kHz
   - 차원: 40 MFCC 계수

2. **비주얼 특징 (Visual Features)**
   - 비디오 프레임에서 추출
   - 최대 100 프레임 균일 샘플링
   - 크기: 224x224 픽셀

3. **립 리전 특징 (Lip Region Features)**
   - 얼굴 검출 후 입술 영역 추출
   - 최대 100 프레임
   - 크기: 96x96 픽셀

## 모델 아키텍처

현재 구현은 **베이스라인 평가**를 위한 간단한 분류기를 사용합니다:

```
Input: Audio + Visual + Lip Features
  ↓
Feature Statistics (variance-based)
  ↓
Simple Heuristic Classifier
  ↓
Output: Fake Probability [0, 1]
```

### 고급 모델로 업그레이드

audio-visual-deepfake-main의 모델을 사용하려면:

1. **Tri-modal Attention Model** (`tri-lr-model.py`)
   - Keras 기반
   - Bi-directional GRU + Bi-modal Attention
   - 3개 모달리티 간 상호작용 학습

2. **HAMMER Model** (`test.py`)
   - PyTorch 기반
   - Vision Transformer + BERT
   - 더 복잡한 멀티모달 퓨전

## 예상 출력 예시

```
EVALUATION RESULTS
============================================================

Processed videos: 180/200
Failed videos: 20

Accuracy:  0.7833
Precision: 0.8125
Recall:    0.7442
F1 Score:  0.7769
AUC:       0.8456

Confusion Matrix:
                 Predicted
                 Real  Fake
Actual Real        78    12
       Fake        27    63

Classification Report:
              precision    recall  f1-score   support

        Real       0.74      0.87      0.80        90
        Fake       0.84      0.70      0.76        90

    accuracy                           0.78       180
   macro avg       0.79      0.78      0.78       180
weighted avg       0.79      0.78      0.78       180
```

## 문제 해결

### FFmpeg 오류
```
Error extracting audio from {video_path}
```
**해결방법:** FFmpeg가 설치되어 있고 PATH에 추가되었는지 확인

### 비디오 파일을 찾을 수 없음
```
Video not found: {video_path}
```
**해결방법:** `dataset_sample` 디렉토리가 올바른 위치에 있는지 확인

### 메모리 부족
**해결방법:**
- `max_frames` 파라미터를 줄이기 (기본값: 100)
- 배치 처리 대신 순차 처리 사용

## 다음 단계

1. **모델 개선**: 베이스라인을 `tri-lr-model.py` 또는 HAMMER 모델로 교체
2. **하이퍼파라미터 튜닝**: 특징 추출 파라미터 최적화
3. **데이터 증강**: 학습 데이터에 augmentation 적용
4. **앙상블**: 여러 모델의 예측 결합

## 참고 자료

- [Audio-Visual Deepfake Detection Paper](https://github.com/vcbsl/Audio-Visual-Deepfake-Detection-Localization/)
- 원본 모델: `audio-visual-deepfake-main/`
- 데이터셋: `dataset_sample/`
