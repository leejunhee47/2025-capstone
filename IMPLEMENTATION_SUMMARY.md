# 딥페이크 탐지 모델 성능 평가 구현 요약

## 📋 프로젝트 개요

한국어 딥페이크 데이터셋(`dataset_sample`)을 사용하여 audio-visual 딥페이크 탐지 모델의 성능을 평가하는 시스템을 구현했습니다.

## 🗂️ 구현된 파일 목록

### 1. **preprocess_dataset.py**
데이터셋 전처리 및 인덱스 생성 스크립트

**주요 기능:**
- 한국어 메타데이터(CSV) 파싱
- 원본/변조 비디오 파일 매핑
- Train/Test split (80%/20%)
- JSON 형식으로 데이터셋 인덱스 저장

**출력:**
- `preprocessed_data/dataset_index.json` - 전체 데이터셋
- `preprocessed_data/train_index.json` - 학습 세트
- `preprocessed_data/test_index.json` - 테스트 세트

### 2. **evaluate_model.py**
모델 성능 평가 스크립트

**주요 기능:**
- 비디오에서 3가지 모달리티 특징 추출:
  - **Audio**: MFCC (40차원)
  - **Visual**: 전체 프레임 (224x224)
  - **Lip Region**: 입술 영역 (96x96)
- 성능 메트릭 계산:
  - Accuracy, Precision, Recall, F1 Score, AUC
  - Confusion Matrix
- 결과 시각화 및 저장

**출력:**
- `evaluation_results/evaluation_results.json` - 평가 결과
- `evaluation_results/confusion_matrix.png` - Confusion Matrix

### 3. **quick_test.py**
빠른 검증을 위한 테스트 스크립트

**주요 기능:**
- 데이터셋 통계 요약
- 비디오 파일 접근성 확인
- 소규모 테스트 세트 생성 (20개 샘플)

**출력:**
- `preprocessed_data/test_index_small.json` - 빠른 테스트용

### 4. **requirements.txt**
필수 Python 패키지 목록

### 5. **README_EVALUATION.md**
상세한 사용 설명서 (한국어)

## 📊 데이터셋 구조

```
dataset_sample/
├── 원천데이터/
│   ├── train_변조/      # 변조 비디오 (Fake)
│   │   └── {UUID}/
│   │       └── {video_id}.mp4
│   └── train_원본/      # 원본 비디오 (Real)
│       └── {UUID}/
│           └── {video_id}.mp4
└── 라벨링데이터/
    └── train_meta_data/
        ├── 변조영상_training_메타데이터.csv
        └── 원본영상_training_메타데이터.csv
```

### 메타데이터 필드

**변조 비디오:**
- 영상ID, 타겟영상, 타겟UUID, 소스UUID
- 변조모델 (fo 등), 촬영시작, 인물성별

**원본 비디오:**
- 영상ID, UUID, 인물성별, 촬영장소
- 촬영시작, 스크립트파일, 시나리오번호

## 🔧 사용 방법

### 1. 환경 설정

```bash
# 가상환경 활성화
conda activate deepfake

# 필수 패키지 설치
pip install -r requirements.txt

# FFmpeg 설치 확인 (오디오 추출용)
ffmpeg -version
```

### 2. 데이터 전처리

```bash
# 전체 데이터셋 처리
python preprocess_dataset.py

# 또는 빠른 테스트용
python quick_test.py
```

### 3. 모델 평가

```bash
# 소규모 테스트 (20개 비디오)
python evaluate_model.py --test_index preprocessed_data/test_index_small.json

# 전체 평가
python evaluate_model.py --test_index preprocessed_data/test_index.json
```

## 📈 평가 메트릭

### 1. 분류 성능
- **Accuracy**: 전체 정확도
- **Precision**: 정밀도 (Fake 예측의 정확성)
- **Recall**: 재현율 (실제 Fake 탐지율)
- **F1 Score**: Precision과 Recall의 조화평균
- **AUC**: ROC 곡선 아래 면적

### 2. Confusion Matrix
```
                 Predicted
                 Real  Fake
Actual Real      TN    FP
       Fake      FN    TP
```

## 🎯 특징 추출 파이프라인

### Audio Features
```python
Video → FFmpeg 추출 → Librosa 로드 → MFCC 계산
→ Shape: (time_steps, 40)
```

### Visual Features
```python
Video → OpenCV 프레임 추출 → 균일 샘플링 (max 100)
→ Resize (224x224) → Normalize → Shape: (frames, 224, 224, 3)
```

### Lip Region Features
```python
Video → 얼굴 검출 (Haar Cascade) → 입술 영역 추출
→ Resize (96x96) → Normalize → Shape: (frames, 96, 96, 3)
```

## 🔄 현재 구현 상태

### ✅ 완료된 작업
1. ✅ 데이터셋 구조 분석
2. ✅ 모델 코드 분석 (tri-lr-model.py, HAMMER)
3. ✅ 데이터 전처리 파이프라인 구축
4. ✅ 특징 추출 구현
5. ✅ 평가 메트릭 구현
6. ✅ 베이스라인 분류기 구현

### 🔄 진행 중
- 실제 데이터셋에서 테스트 실행

### 📝 향후 개선 사항
1. **고급 모델 통합**
   - tri-lr-model.py (Keras) 통합
   - HAMMER (PyTorch) 통합

2. **성능 최적화**
   - 배치 처리 구현
   - GPU 가속 활용
   - 멀티프로세싱

3. **추가 기능**
   - 모델 학습 파이프라인
   - 하이퍼파라미터 튜닝
   - 데이터 증강
   - 앙상블 방법

## 🎓 참고 모델

### 1. Tri-modal Attention Model (tri-lr-model.py)
- **프레임워크**: Keras/TensorFlow
- **구조**: Bi-GRU + Bi-modal Attention
- **입력**: Audio + Visual + Lip Region
- **출력**: Binary classification (Real/Fake)

### 2. HAMMER Model (test.py)
- **프레임워크**: PyTorch
- **구조**: ViT + BERT + Cross-modal Attention
- **특징**: Multi-task learning (Detection + Localization)

## 📊 예상 성능

베이스라인 성능 (간단한 분류기):
- Accuracy: ~50-60% (랜덤 베이스라인)

고급 모델 통합 후 예상:
- Accuracy: ~75-85%
- AUC: ~0.80-0.90
- F1 Score: ~0.75-0.85

## 🐛 문제 해결

### 일반적인 오류

1. **FFmpeg 오류**
   ```
   Error extracting audio from {video_path}
   ```
   → FFmpeg 설치 및 PATH 확인

2. **비디오 파일 없음**
   ```
   Video not found: {video_path}
   ```
   → dataset_sample 디렉토리 위치 확인

3. **메모리 부족**
   → `max_frames` 파라미터 조정 (기본: 100)

## 📝 실행 로그 확인

```bash
# quick_test.py 로그 확인
tail -f quick_test.log

# 백그라운드 프로세스 확인
ps aux | grep python
```

## 🚀 다음 단계

1. **데이터 전처리 완료 대기**
   - `quick_test.log` 확인
   - `preprocessed_data/` 생성 확인

2. **소규모 평가 실행**
   ```bash
   python evaluate_model.py --test_index preprocessed_data/test_index_small.json
   ```

3. **결과 분석**
   - `evaluation_results/evaluation_results.json` 확인
   - Confusion matrix 시각화 확인

4. **모델 개선**
   - 고급 모델 통합
   - 하이퍼파라미터 최적화

## 📚 관련 문서

- `README_EVALUATION.md` - 상세 사용 설명서
- `audio-visual-deepfake-main/README.md` - 원본 모델 문서
- `Contextual Cross-Modal Attention for Audio-Visual Deepfake Detection and Localization.pdf` - 연구 논문

---

**작성일**: 2025-10-06
**환경**: Windows, Python 3.x, deepfake conda environment
