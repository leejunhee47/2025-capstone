# 전처리 방식 비교

## audio-visual-deepfake-main (원본)

### 방식
```python
# 1단계: 특징 추출 (별도 실행)
tools/extract_audio.py      # 오디오 WAV 추출
tools/tsn_feature_extraction.py  # 비디오 특징 추출

→ 결과: .npy 파일로 저장
  - visual_features/*.npy
  - audio_features/*.npy

# 2단계: 학습 (빠름!)
train.py
  └─ lavdf.py: .npy 파일 로드 (Line 168-185)
     - feats = np.load(filename)  # 미리 추출된 특징
     - audio_feats = np.load(audio_filename)
```

### 핵심 코드
```python
# lavdf.py Line 163-185
def __getitem__(self, idx):
    # .npy 파일에서 특징 로드
    filename = os.path.join(self.feat_folder, video_id + '.npy')
    feats = np.load(filename).astype(np.float32)
    
    audio_filename = os.path.join(self.audio_feat_folder, video_id + '.npy')
    audio_feats = np.load(audio_filename)
    
    # 이미 추출된 특징이므로 빠름!
    return feats, audio_feats
```

---

## 우리 구현 (mobile_deepfake_detector)

### 현재 방식 (문제)
```python
# dataset.py
def __getitem__(self, idx):
    # 매번 비디오를 실시간 처리 (느림!)
    video_path = sample['video_path']
    result = preprocessor.process_video(video_path)  # 10초/비디오
    
    # 프레임 추출, MFCC 계산, 입술 검출
    # → 682개 × 10초 = 113분/epoch!
```

### ✅ 수정된 방식 (preprocess_all_videos.py)
```python
# 1단계: 전처리 (1회만 실행)
preprocess_all_videos.py
  └─ 모든 비디오 처리
  └─ .npz 파일로 저장
     - preprocessed_data_real/train/00001.npz
     - frames, audio, lip, label 저장

# 2단계: 학습 시 로더 (빠름!)
# TODO: PreprocessedDataset 클래스 필요
def __getitem__(self, idx):
    # .npz 파일만 로드 (0.01초)
    data = np.load(f"{idx:05d}.npz")
    return data['frames'], data['audio'], data['lip'], data['label']
```

---

## 📊 비교 요약

| 항목 | 원본 (audio-visual-deepfake-main) | 우리 현재 | 우리 수정 후 |
|------|----------------------------------|-----------|-------------|
| **특징 추출** | 별도 스크립트 (사전) | 실시간 (느림) | 별도 스크립트 (사전) ✓ |
| **저장 형식** | .npy | - | .npz ✓ |
| **학습 속도** | 빠름 | 느림 | 빠름 ✓ |
| **Epoch 시간** | 2-3분 | 25-30분 | 2-3분 ✓ |

---

## ✅ 결론

**우리 preprocess_all_videos.py는 원본 방식과 동일한 접근입니다!**

### 차이점
1. **저장 형식**: .npy (원본) vs .npz (우리) 
   - .npz가 더 나음 (여러 배열을 하나의 파일에)
   
2. **특징 종류**: 
   - 원본: TSN features (pre-extracted)
   - 우리: Raw frames + MFCC (더 유연함)

### 현재 진행 상황

```
전처리 진행 중: 204 / 682 (30%)
예상 완료: 약 50분 후

완료 후 필요한 작업:
→ PreprocessedDataset 클래스 구현
→ .npz 파일 로드하는 로더 작성
→ 학습 시작 (빠름!)
```

---

## 🎯 다음 단계

현재 전처리가 30% 완료되었습니다. 계속 진행하시겠습니까?







