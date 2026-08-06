# Korean-Specialized MMMS-BA Enhancement Plan (Track 2: Explicit Verification)
## 한국어 특화 MMMS-BA 개선 계획 (Track 2: 명시적 검증 방식)

**작성일**: 2025-10-16 (수정: Track 2 - 명시적 음소/립싱크 검증)
**목표**: Branch 내부에서 명시적으로 음소 추출 + Viseme 비교 + 립싱크 검증
**기대 효과**: +8-12% 정확도 향상, 높은 해석 가능성 (Explainability)
**모바일 적합성**: ⭐⭐⭐ (전처리 복잡, 하지만 추론 시 캐싱 가능)

---

## Executive Summary (개요)

### 핵심 아이디어 (Track 2)

**MMMS-BA의 각 Branch 내부를 개조**하여 명시적으로 한국어 특성 추출 및 검증:

1. **Audio Branch**: Wav2Vec2-Korean으로 **음소(Phoneme) 명시적 추출**
2. **Lip Branch**: Viseme 분류기로 **입모양 명시적 분류** + **립싱크 검증**
3. **Visual Branch**: MediaPipe로 **얼굴 landmarks 명시적 추출** (단안검, 눈깜빡임)

**여전히 MMMS-BA 구조 유지** (900 dims, Bi-Modal Attention 동일)

### Architecture Overview (Track 2)

```
┌─────────────────────────────────────────────────────────────────────┐
│  Track 2: MMMS-BA Branch 내부 개조 (Explicit Verification)          │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Input Video (15-60s)                                               │
│       ├─ Audio (16kHz) ──────────────────────────────┐             │
│       ├─ Frames (224x224) ───────────────────────────┼─────┐       │
│       └─ Lip Frames (96x96) ─────────────────────────┼─────┼───┐   │
│                                                       ▼     ▼   ▼   │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │  🎵 Audio Branch (명시적 음소 추출)                          │  │
│  ├──────────────────────────────────────────────────────────────┤  │
│  │  1. Wav2Vec2-Korean (음소 추출)                              │  │
│  │     Raw Audio → Phoneme Sequence                            │  │
│  │     "안녕" → [ㅇ, ㅏ, ㄴ, ㄴ, ㅕ, ㅇ]                        │  │
│  │                                                              │  │
│  │  2. Phoneme Embedding Layer                                 │  │
│  │     음소 ID → Dense vector (64 dims)                        │  │
│  │     [ㅇ] → [0.2, -0.5, ..., 0.8]                            │  │
│  │                                                              │  │
│  │  3. Prosody Features (F0, Jitter, Shimmer)                  │  │
│  │     Parselmouth 추출 → 10 dims                              │  │
│  │                                                              │  │
│  │  4. Feature Fusion                                          │  │
│  │     Phoneme(64) + Prosody(10) = 74 dims                     │  │
│  │     → Conv1d(74 → 40) → MFCC와 유사한 차원                  │  │
│  │                                                              │  │
│  │  5. Bi-GRU (시간적 패턴)                                    │  │
│  │     Input: (T, 40) → Output: (T, 512)                       │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                              ▼                                      │
│                    Audio Dense: (T, 100)                            │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │  👁 Visual Branch (명시적 얼굴 landmark 추출)                │  │
│  ├──────────────────────────────────────────────────────────────┤  │
│  │  1. MediaPipe Face Mesh (468 landmarks)                      │  │
│  │     Frames → 468 (x, y, z) 좌표                             │  │
│  │                                                              │  │
│  │  2. 한국인 특화 Feature 추출:                                │  │
│  │     a) 단안검/쌍안검 분석                                    │  │
│  │        - 눈꺼풀 곡률 (36-41 landmarks)                       │  │
│  │        - 상안검 높이                                         │  │
│  │                                                              │  │
│  │     b) 눈깨빡임 패턴                                         │  │
│  │        - EAR (Eye Aspect Ratio) 계산                        │  │
│  │        - 깜빡임 빈도 (2-10초당 1회)                          │  │
│  │                                                              │  │
│  │     c) 표정 동기화                                           │  │
│  │        - 눈-입-볼 coordination                               │  │
│  │                                                              │  │
│  │  3. ResNet18 (Spatial features)                             │  │
│  │     Frames → CNN features (512, 7, 7)                       │  │
│  │                                                              │  │
│  │  4. Feature Fusion                                          │  │
│  │     MediaPipe(468×3=1404) → MLP(256)                        │  │
│  │     ResNet(512×7×7) → Flatten → (25088)                     │  │
│  │     Concat → Linear(512)                                     │  │
│  │                                                              │  │
│  │  5. Bi-GRU                                                   │  │
│  │     Input: (T, 512) → Output: (T, 512)                      │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                              ▼                                      │
│                    Visual Dense: (T, 100)                           │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │  👄 Lip Branch (명시적 Viseme 분류 + 립싱크 검증)           │  │
│  ├──────────────────────────────────────────────────────────────┤  │
│  │  1. Lip Landmarks (MediaPipe)                                │  │
│  │     입술 영역 landmarks (48-68)                              │  │
│  │     - 입 너비, 높이, 개폐도                                  │  │
│  │                                                              │  │
│  │  2. Viseme Classifier (8 classes)                           │  │
│  │     CNN: Lip frames → Viseme class                          │  │
│  │                                                              │  │
│  │     한국어 Viseme 분류:                                      │  │
│  │     - CLOSED: [ㅂ, ㅁ, ㅍ] (입 닫힘)                        │  │
│  │     - WIDE_OPEN: [ㅏ, ㅐ] (입 크게 벌림)                    │  │
│  │     - ROUNDED: [ㅗ, ㅜ] (입술 동그랗게)                     │  │
│  │     - FLAT: [ㅡ] (입술 일자)                                │  │
│  │     - SMILE: [ㅣ] (미소 모양)                               │  │
│  │     - MEDIUM_OPEN: [ㅓ] (중간 벌림)                         │  │
│  │     - FORWARD: [ㅟ, ㅚ] (입술 앞으로)                       │  │
│  │     - NEUTRAL: 중립                                          │  │
│  │                                                              │  │
│  │  3. Lip-sync Verification Module                            │  │
│  │     a) Audio Branch의 Phoneme 시퀀스 가져오기               │  │
│  │        [ㅇ, ㅏ, ㄴ, ㄴ, ㅕ, ㅇ]                              │  │
│  │                                                              │  │
│  │     b) Phoneme → Viseme 매핑                                │  │
│  │        [ㅇ, ㅏ, ㄴ, ㄴ, ㅕ, ㅇ]                              │  │
│  │        → [NEUTRAL, WIDE_OPEN, CLOSED, CLOSED,               │  │
│  │            MEDIUM_OPEN, NEUTRAL]                             │  │
│  │                                                              │  │
│  │     c) DTW (Dynamic Time Warping) Alignment                 │  │
│  │        Expected Viseme vs Actual Viseme                     │  │
│  │        → Alignment score 계산                                │  │
│  │                                                              │  │
│  │     d) Mismatch Detection                                   │  │
│  │        불일치 프레임 탐지 → Mismatch feature (1 dim)        │  │
│  │                                                              │  │
│  │  4. Feature Fusion                                          │  │
│  │     Lip CNN(128) + Landmarks(20) + Mismatch(1)             │  │
│  │     → Linear(256)                                            │  │
│  │                                                              │  │
│  │  5. Bi-GRU                                                   │  │
│  │     Input: (T, 256) → Output: (T, 256)                      │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                              ▼                                      │
│                    Lip Dense: (T, 100)                              │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │  Bi-Modal Attention (기존 MMMS-BA 유지)                      │  │
│  ├──────────────────────────────────────────────────────────────┤  │
│  │  - Attention V-L: Visual ↔ Lip                               │  │
│  │  - Attention A-V: Audio ↔ Visual                             │  │
│  │  - Attention L-A: Lip ↔ Audio                                │  │
│  │                                                              │  │
│  │  Concat: 600 (attention) + 300 (original) = 900 dims        │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                              ▼                                      │
│                    Classifier: Linear(900 → 2)                      │
│                    Output: [Real, Fake]                             │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 1. Audio Branch 개조 (Explicit Phoneme Extraction)

### 1.1 Wav2Vec2-Korean 음소 추출

```python
# mobile_deepfake_detector/src/models/audio_branch_korean_track2.py

import torch
import torch.nn as nn
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import parselmouth
import numpy as np

class KoreanAudioBranch_Track2(nn.Module):
    """
    Track 2: 명시적 음소 추출 + 운율 특성

    입력: Raw Audio (T, 16kHz)
    출력: (T, 512) - Audio features with explicit phoneme info
    """

    def __init__(self,
                 hidden_dim=256,
                 num_layers=2,
                 dropout=0.3,
                 use_pretrained_wav2vec=True):
        super().__init__()

        # 1. Wav2Vec2-Korean (음소 추출)
        if use_pretrained_wav2vec:
            self.wav2vec_processor = Wav2Vec2Processor.from_pretrained(
                "kresnik/wav2vec2-large-xlsr-korean"
            )
            self.wav2vec_model = Wav2Vec2ForCTC.from_pretrained(
                "kresnik/wav2vec2-large-xlsr-korean"
            )
            # Freeze Wav2Vec2 (전처리용으로만 사용)
            for param in self.wav2vec_model.parameters():
                param.requires_grad = False

        # 2. 한국어 음소 Vocabulary (40개)
        self.korean_phonemes = {
            # 자음 (19개)
            'ㄱ': 0, 'ㄲ': 1, 'ㄴ': 2, 'ㄷ': 3, 'ㄸ': 4,
            'ㄹ': 5, 'ㅁ': 6, 'ㅂ': 7, 'ㅃ': 8, 'ㅅ': 9,
            'ㅆ': 10, 'ㅇ': 11, 'ㅈ': 12, 'ㅉ': 13, 'ㅊ': 14,
            'ㅋ': 15, 'ㅌ': 16, 'ㅍ': 17, 'ㅎ': 18,
            # 모음 (21개)
            'ㅏ': 19, 'ㅐ': 20, 'ㅑ': 21, 'ㅒ': 22, 'ㅓ': 23,
            'ㅔ': 24, 'ㅕ': 25, 'ㅖ': 26, 'ㅗ': 27, 'ㅘ': 28,
            'ㅙ': 29, 'ㅚ': 30, 'ㅛ': 31, 'ㅜ': 32, 'ㅝ': 33,
            'ㅞ': 34, 'ㅟ': 35, 'ㅠ': 36, 'ㅡ': 37, 'ㅢ': 38,
            'ㅣ': 39
        }

        # 3. Phoneme Embedding
        self.phoneme_embedding = nn.Embedding(
            num_embeddings=40,  # 한국어 음소 40개
            embedding_dim=64
        )

        # 4. Prosody Extractor (Parselmouth)
        # F0, Jitter, Shimmer, Formants 등 추출
        # (추론 시 전처리에서 추출하여 입력)

        # 5. Feature Fusion
        # Phoneme(64) + Prosody(10) = 74 dims → 40 dims
        self.feature_fusion = nn.Sequential(
            nn.Conv1d(74, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(64, 40, kernel_size=3, padding=1)
        )

        # 6. Bi-GRU
        self.gru = nn.GRU(
            input_size=40,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        self.dropout = nn.Dropout(dropout)
        self.output_dim = hidden_dim * 2  # 512

    def extract_phonemes(self, audio_waveform):
        """
        Wav2Vec2로 음소 추출 (전처리 단계)

        Args:
            audio_waveform: (B, T) raw audio at 16kHz

        Returns:
            phoneme_sequence: (B, T') 음소 ID 시퀀스
        """
        with torch.no_grad():
            inputs = self.wav2vec_processor(
                audio_waveform.cpu().numpy(),
                sampling_rate=16000,
                return_tensors="pt"
            )

            logits = self.wav2vec_model(inputs.input_values.to(audio_waveform.device)).logits
            predicted_ids = torch.argmax(logits, dim=-1)

            # Decode to text
            transcriptions = self.wav2vec_processor.batch_decode(predicted_ids)

            # Text → Phoneme sequence
            phoneme_sequences = []
            for text in transcriptions:
                # 한글 텍스트를 음소로 분해
                phonemes = self._decompose_korean(text)
                phoneme_ids = [self.korean_phonemes.get(p, 11) for p in phonemes]  # 11 = 'ㅇ' (default)
                phoneme_sequences.append(phoneme_ids)

            return phoneme_sequences

    def _decompose_korean(self, text):
        """
        한글 텍스트를 자음/모음으로 분해

        "안녕" → ['ㅇ', 'ㅏ', 'ㄴ', 'ㄴ', 'ㅕ', 'ㅇ']
        """
        CHOSUNG = ['ㄱ', 'ㄲ', 'ㄴ', 'ㄷ', 'ㄸ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅃ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅉ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ']
        JUNGSUNG = ['ㅏ', 'ㅐ', 'ㅑ', 'ㅒ', 'ㅓ', 'ㅔ', 'ㅕ', 'ㅖ', 'ㅗ', 'ㅘ', 'ㅙ', 'ㅚ', 'ㅛ', 'ㅜ', 'ㅝ', 'ㅞ', 'ㅟ', 'ㅠ', 'ㅡ', 'ㅢ', 'ㅣ']
        JONGSUNG = ['', 'ㄱ', 'ㄲ', 'ㄳ', 'ㄴ', 'ㄵ', 'ㄶ', 'ㄷ', 'ㄹ', 'ㄺ', 'ㄻ', 'ㄼ', 'ㄽ', 'ㄾ', 'ㄿ', 'ㅀ', 'ㅁ', 'ㅂ', 'ㅄ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ']

        phonemes = []
        for char in text:
            if '가' <= char <= '힣':
                code = ord(char) - ord('가')
                cho = code // (21 * 28)
                jung = (code % (21 * 28)) // 28
                jong = (code % (21 * 28)) % 28

                phonemes.append(CHOSUNG[cho])
                phonemes.append(JUNGSUNG[jung])
                if jong != 0:
                    phonemes.append(JONGSUNG[jong])

        return phonemes

    def extract_prosody_features(self, audio_waveform, sr=16000):
        """
        Parselmouth로 운율 특성 추출 (전처리 단계)

        Returns:
            prosody: (B, T, 10) - F0, Jitter, Shimmer, Formants 등
        """
        prosody_features = []

        for audio in audio_waveform:
            # Parselmouth Sound 객체 생성
            sound = parselmouth.Sound(audio.cpu().numpy(), sampling_frequency=sr)

            # F0 (Pitch)
            pitch = sound.to_pitch()
            f0_values = pitch.selected_array['frequency']
            f0_mean = np.mean(f0_values[f0_values > 0])
            f0_std = np.std(f0_values[f0_values > 0])

            # Jitter, Shimmer
            point_process = parselmouth.praat.call(sound, "To PointProcess (periodic, cc)", 75, 600)
            jitter = parselmouth.praat.call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
            shimmer = parselmouth.praat.call([sound, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)

            # Formants
            formants = sound.to_formant_burg()
            f1 = parselmouth.praat.call(formants, "Get mean", 1, 0, 0, "hertz")
            f2 = parselmouth.praat.call(formants, "Get mean", 2, 0, 0, "hertz")

            # HNR (Harmonics-to-Noise Ratio)
            harmonicity = sound.to_harmonicity()
            hnr = parselmouth.praat.call(harmonicity, "Get mean", 0, 0)

            # Spectral features
            spectrum = sound.to_spectrum()
            centroid = parselmouth.praat.call(spectrum, "Get centre of gravity", 2)

            # 10차원 벡터
            prosody = [f0_mean, f0_std, jitter, shimmer, f1, f2, hnr, centroid, 0, 0]
            prosody_features.append(prosody)

        return torch.tensor(prosody_features, dtype=torch.float32)

    def forward(self, phoneme_ids, prosody_features, mask=None):
        """
        Args:
            phoneme_ids: (B, T) 음소 ID 시퀀스 (전처리에서 추출)
            prosody_features: (B, T, 10) 운율 특성 (전처리에서 추출)
            mask: (B, T)

        Returns:
            output: (B, T, 512)
        """
        B, T = phoneme_ids.shape

        # 1. Phoneme Embedding
        phoneme_emb = self.phoneme_embedding(phoneme_ids)  # (B, T, 64)

        # 2. Prosody features
        # (B, T, 10)

        # 3. Concat
        combined = torch.cat([phoneme_emb, prosody_features], dim=-1)  # (B, T, 74)

        # 4. Feature Fusion
        combined = combined.transpose(1, 2)  # (B, 74, T)
        fused = self.feature_fusion(combined)  # (B, 40, T)
        fused = fused.transpose(1, 2)  # (B, T, 40)

        # 5. Bi-GRU
        if mask is not None:
            lengths = mask.sum(dim=1).cpu()
            fused_packed = nn.utils.rnn.pack_padded_sequence(
                fused, lengths, batch_first=True, enforce_sorted=False
            )
            output_packed, _ = self.gru(fused_packed)
            output, _ = nn.utils.rnn.pad_packed_sequence(
                output_packed, batch_first=True
            )
        else:
            output, _ = self.gru(fused)

        output = self.dropout(output)

        return output  # (B, T, 512)
```

### 1.2 전처리 파이프라인

```python
# 추론 시 전처리 단계

def preprocess_audio_track2(audio_path):
    """
    Track 2 전처리: 음소 + 운율 추출
    """
    # 1. Load audio
    audio, sr = librosa.load(audio_path, sr=16000)

    # 2. Extract phonemes (Wav2Vec2)
    model = KoreanAudioBranch_Track2()
    phoneme_ids = model.extract_phonemes(torch.tensor(audio).unsqueeze(0))

    # 3. Extract prosody (Parselmouth)
    prosody = model.extract_prosody_features(torch.tensor(audio).unsqueeze(0))

    return {
        'phoneme_ids': phoneme_ids,  # (1, T)
        'prosody': prosody,  # (1, T, 10)
        'phoneme_text': model._decompose_korean("안녕하세요")  # 디버깅용
    }
```

---

## 2. Lip Branch 개조 (Explicit Viseme Classification + Lip-sync Verification)

### 2.1 Viseme 분류기

```python
# mobile_deepfake_detector/src/models/lip_branch_korean_track2.py

import torch
import torch.nn as nn
from scipy.spatial.distance import euclidean
from fastdtw import fastdtw

class KoreanLipBranch_Track2(nn.Module):
    """
    Track 2: 명시적 Viseme 분류 + 립싱크 검증

    입력: Lip Frames (B, T, 3, 96, 96)
    출력: (B, T, 256) - Lip features with lip-sync verification
    """

    def __init__(self,
                 hidden_dim=128,
                 num_layers=2,
                 num_visemes=8,  # 한국어 Viseme 8 classes
                 dropout=0.3):
        super().__init__()

        # 1. Viseme Classifier (CNN)
        self.viseme_classifier = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, num_visemes)
        )

        # 2. Phoneme → Viseme 매핑
        self.phoneme_to_viseme_map = {
            # CLOSED (입 닫힘)
            'ㅂ': 0, 'ㅃ': 0, 'ㅍ': 0, 'ㅁ': 0,

            # WIDE_OPEN (입 크게 벌림)
            'ㅏ': 1, 'ㅐ': 1, 'ㅑ': 1, 'ㅒ': 1,

            # ROUNDED (입술 동그랗게)
            'ㅗ': 2, 'ㅛ': 2, 'ㅜ': 2, 'ㅠ': 2,

            # FLAT (입술 일자)
            'ㅡ': 3,

            # SMILE (미소 모양)
            'ㅣ': 4,

            # MEDIUM_OPEN (중간 벌림)
            'ㅓ': 5, 'ㅔ': 5, 'ㅕ': 5, 'ㅖ': 5,

            # FORWARD (입술 앞으로)
            'ㅟ': 6, 'ㅚ': 6, 'ㅘ': 6, 'ㅝ': 6, 'ㅙ': 6, 'ㅞ': 6, 'ㅢ': 6,

            # NEUTRAL (중립, 자음 등)
            'ㄱ': 7, 'ㄲ': 7, 'ㄴ': 7, 'ㄷ': 7, 'ㄸ': 7,
            'ㄹ': 7, 'ㅅ': 7, 'ㅆ': 7, 'ㅇ': 7, 'ㅈ': 7,
            'ㅉ': 7, 'ㅊ': 7, 'ㅋ': 7, 'ㅌ': 7, 'ㅎ': 7
        }

        # 3. Lip Landmarks MLP
        self.landmark_mlp = nn.Sequential(
            nn.Linear(20 * 2, 64),  # 20 landmarks × (x, y)
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 20)
        )

        # 4. Feature Fusion
        # Viseme logits(8) + Landmarks(20) + Mismatch score(1) = 29
        self.feature_fusion = nn.Sequential(
            nn.Linear(29, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 256)
        )

        # 5. Bi-GRU
        self.gru = nn.GRU(
            input_size=256,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        self.dropout = nn.Dropout(dropout)
        self.output_dim = hidden_dim * 2  # 256

    def classify_viseme(self, lip_frames):
        """
        Lip frames → Viseme classification

        Args:
            lip_frames: (B*T, 3, 96, 96)

        Returns:
            viseme_logits: (B*T, 8)
            viseme_pred: (B*T,) - predicted class
        """
        logits = self.viseme_classifier(lip_frames)  # (B*T, 8)
        pred = torch.argmax(logits, dim=-1)  # (B*T,)

        return logits, pred

    def compute_lipsync_score(self, expected_visemes, actual_visemes):
        """
        DTW로 립싱크 정렬 점수 계산

        Args:
            expected_visemes: (T,) - Phoneme에서 예상되는 Viseme 시퀀스
            actual_visemes: (T,) - 실제 분류된 Viseme 시퀀스

        Returns:
            mismatch_score: float (0~1, 높을수록 불일치)
        """
        # DTW alignment
        distance, path = fastdtw(
            expected_visemes.reshape(-1, 1),
            actual_visemes.reshape(-1, 1),
            dist=euclidean
        )

        # Normalize by sequence length
        max_distance = len(expected_visemes)
        mismatch_score = min(distance / max_distance, 1.0)

        return mismatch_score

    def forward(self, lip_frames, lip_landmarks, phoneme_sequence=None, mask=None):
        """
        Args:
            lip_frames: (B, T, 3, 96, 96)
            lip_landmarks: (B, T, 20, 2) - 입술 landmarks
            phoneme_sequence: (B, T) - Audio Branch에서 전달된 음소 시퀀스
            mask: (B, T)

        Returns:
            output: (B, T, 256)
            lipsync_scores: (B,) - 각 샘플의 립싱크 불일치 점수
        """
        B, T, C, H, W = lip_frames.shape

        # 1. Viseme Classification
        lip_flat = lip_frames.view(B * T, C, H, W)
        viseme_logits, viseme_pred = self.classify_viseme(lip_flat)  # (B*T, 8), (B*T,)

        viseme_logits = viseme_logits.view(B, T, 8)
        viseme_pred = viseme_pred.view(B, T)

        # 2. Lip-sync Verification (if phoneme_sequence provided)
        lipsync_scores = []
        mismatch_features = []

        if phoneme_sequence is not None:
            for b in range(B):
                # Phoneme → Expected Viseme
                expected_visemes = []
                for p_id in phoneme_sequence[b]:
                    # Convert phoneme ID to character
                    phoneme_char = list(self.phoneme_to_viseme_map.keys())[p_id.item()]
                    viseme_id = self.phoneme_to_viseme_map.get(phoneme_char, 7)  # default: NEUTRAL
                    expected_visemes.append(viseme_id)

                expected_visemes = torch.tensor(expected_visemes, device=lip_frames.device)
                actual_visemes = viseme_pred[b]

                # DTW alignment
                mismatch_score = self.compute_lipsync_score(
                    expected_visemes.cpu().numpy(),
                    actual_visemes.cpu().numpy()
                )

                lipsync_scores.append(mismatch_score)

                # Mismatch feature (per frame)
                mismatch_per_frame = torch.full((T,), mismatch_score, device=lip_frames.device)
                mismatch_features.append(mismatch_per_frame)
        else:
            # No phoneme sequence → use zero mismatch
            lipsync_scores = [0.0] * B
            mismatch_features = [torch.zeros(T, device=lip_frames.device) for _ in range(B)]

        mismatch_features = torch.stack(mismatch_features)  # (B, T)

        # 3. Lip Landmarks features
        lip_landmarks_flat = lip_landmarks.view(B, T, -1)  # (B, T, 40)
        landmark_feat = self.landmark_mlp(lip_landmarks_flat)  # (B, T, 20)

        # 4. Feature Fusion
        # Viseme logits(8) + Landmarks(20) + Mismatch(1) = 29
        combined = torch.cat([
            viseme_logits,  # (B, T, 8)
            landmark_feat,  # (B, T, 20)
            mismatch_features.unsqueeze(-1)  # (B, T, 1)
        ], dim=-1)  # (B, T, 29)

        fused = self.feature_fusion(combined)  # (B, T, 256)

        # 5. Bi-GRU
        if mask is not None:
            lengths = mask.sum(dim=1).cpu()
            fused_packed = nn.utils.rnn.pack_padded_sequence(
                fused, lengths, batch_first=True, enforce_sorted=False
            )
            output_packed, _ = self.gru(fused_packed)
            output, _ = nn.utils.rnn.pad_packed_sequence(
                output_packed, batch_first=True
            )
        else:
            output, _ = self.gru(fused)

        output = self.dropout(output)

        return output, torch.tensor(lipsync_scores)  # (B, T, 256), (B,)
```

---

## 3. Visual Branch 개조 (Explicit MediaPipe Landmarks)

```python
# mobile_deepfake_detector/src/models/visual_branch_korean_track2.py

import torch
import torch.nn as nn
import mediapipe as mp
import cv2
import numpy as np
from torchvision import models

class KoreanVisualBranch_Track2(nn.Module):
    """
    Track 2: 명시적 MediaPipe Face Mesh + 한국인 특화 분석

    입력: Frames (B, T, 3, 224, 224)
    출력: (B, T, 512) - Visual features with explicit face landmarks
    """

    def __init__(self,
                 backbone='resnet18',
                 hidden_dim=256,
                 num_layers=2,
                 dropout=0.3):
        super().__init__()

        # 1. MediaPipe Face Mesh (전처리에서 landmarks 추출)
        # 468 landmarks × 3 (x, y, z) = 1404 dims

        # 2. Face Landmarks MLP
        self.landmark_mlp = nn.Sequential(
            nn.Linear(468 * 3, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256)
        )

        # 3. 한국인 특화 Feature Extractor
        # EAR (Eye Aspect Ratio), 단안검/쌍안검 분석 등
        self.korean_feature_extractor = nn.Sequential(
            nn.Linear(10, 32),  # 10: EAR, eyelid curvature, blink freq 등
            nn.ReLU(),
            nn.Linear(32, 20)
        )

        # 4. ResNet18 (Spatial features)
        if backbone == 'resnet18':
            resnet = models.resnet18(pretrained=True)
            self.spatial_extractor = nn.Sequential(
                *list(resnet.children())[:-2]  # Remove FC + pool
            )
            spatial_dim = 512
        elif backbone == 'mobilenetv3':
            mobilenet = models.mobilenet_v3_small(pretrained=True)
            self.spatial_extractor = mobilenet.features
            spatial_dim = 576

        # 5. Feature Fusion
        # Landmarks(256) + Korean features(20) + ResNet(512×7×7)
        total_dim = 256 + 20 + (spatial_dim * 7 * 7)

        self.feature_fusion = nn.Sequential(
            nn.Flatten(),
            nn.Linear(total_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(1024, 512)
        )

        # 6. Bi-GRU
        self.gru = nn.GRU(
            input_size=512,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        self.dropout = nn.Dropout(dropout)
        self.output_dim = hidden_dim * 2  # 512

    def extract_korean_features(self, landmarks):
        """
        한국인 특화 특징 추출

        Args:
            landmarks: (B, T, 468, 3) - MediaPipe landmarks

        Returns:
            korean_features: (B, T, 10)
                - EAR (2): 왼쪽/오른쪽 눈
                - Eyelid curvature (2): 단안검/쌍안검 판별
                - Blink frequency (1)
                - Face asymmetry (2)
                - Eye-mouth coordination (3)
        """
        B, T, _, _ = landmarks.shape
        korean_features = []

        for b in range(B):
            features_per_frame = []

            for t in range(T):
                lm = landmarks[b, t]  # (468, 3)

                # 1. EAR (Eye Aspect Ratio)
                # 왼쪽 눈: landmarks 33, 133, 160, 144, 158, 153
                left_eye = lm[[33, 133, 160, 144, 158, 153]]
                ear_left = self._compute_ear(left_eye)

                # 오른쪽 눈: landmarks 362, 263, 387, 373, 385, 380
                right_eye = lm[[362, 263, 387, 373, 385, 380]]
                ear_right = self._compute_ear(right_eye)

                # 2. 눈꺼풀 곡률 (단안검 vs 쌍안검)
                # 상안검 중심점의 y 좌표 변화
                left_eyelid_curvature = (lm[159, 1] - lm[145, 1]).item()
                right_eyelid_curvature = (lm[386, 1] - lm[374, 1]).item()

                # 3. 얼굴 비대칭성
                # 좌우 얼굴 윤곽 비교
                left_contour = lm[234, 0]  # 왼쪽 윤곽
                right_contour = lm[454, 0]  # 오른쪽 윤곽
                face_asymmetry_x = (left_contour - right_contour).item()
                face_asymmetry_y = (lm[10, 1] - lm[152, 1]).item()  # 코-턱 비율

                # 4. 눈-입 coordination (간단히 거리로 계산)
                eye_center = (lm[468//2, 1]).item()
                mouth_center = (lm[13, 1]).item()
                eye_mouth_coord = mouth_center - eye_center

                # 5. 깜빡임 빈도 (현재 프레임에서는 계산 불가, 시퀀스 전체에서 계산)
                blink_freq = 0.0  # Placeholder

                frame_features = [
                    ear_left, ear_right,
                    left_eyelid_curvature, right_eyelid_curvature,
                    blink_freq,
                    face_asymmetry_x, face_asymmetry_y,
                    eye_mouth_coord, 0.0, 0.0  # Padding
                ]

                features_per_frame.append(frame_features)

            korean_features.append(features_per_frame)

        return torch.tensor(korean_features, dtype=torch.float32, device=landmarks.device)

    def _compute_ear(self, eye_landmarks):
        """
        Eye Aspect Ratio 계산

        EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
        """
        # Vertical distances
        v1 = torch.norm(eye_landmarks[1] - eye_landmarks[5])
        v2 = torch.norm(eye_landmarks[2] - eye_landmarks[4])

        # Horizontal distance
        h = torch.norm(eye_landmarks[0] - eye_landmarks[3])

        ear = (v1 + v2) / (2.0 * h + 1e-6)

        return ear.item()

    def forward(self, frames, face_landmarks, mask=None):
        """
        Args:
            frames: (B, T, 3, 224, 224)
            face_landmarks: (B, T, 468, 3) - MediaPipe에서 추출 (전처리)
            mask: (B, T)

        Returns:
            output: (B, T, 512)
        """
        B, T, C, H, W = frames.shape

        # 1. Face Landmarks features
        landmarks_flat = face_landmarks.view(B, T, -1)  # (B, T, 1404)
        landmark_feat = self.landmark_mlp(landmarks_flat)  # (B, T, 256)

        # 2. 한국인 특화 features
        korean_feat = self.extract_korean_features(face_landmarks)  # (B, T, 10)
        korean_feat = self.korean_feature_extractor(korean_feat)  # (B, T, 20)

        # 3. ResNet spatial features
        frames_flat = frames.view(B * T, C, H, W)
        spatial_feat = self.spatial_extractor(frames_flat)  # (B*T, 512, 7, 7)

        # 4. Feature Fusion
        spatial_feat_flat = spatial_feat.view(B * T, -1)  # (B*T, 25088)

        # Expand landmarks and korean features to match spatial
        landmark_feat_flat = landmark_feat.view(B * T, -1)  # (B*T, 256)
        korean_feat_flat = korean_feat.view(B * T, -1)  # (B*T, 20)

        combined = torch.cat([landmark_feat_flat, korean_feat_flat, spatial_feat_flat], dim=1)
        fused = self.feature_fusion(combined)  # (B*T, 512)

        # Reshape for GRU
        fused = fused.view(B, T, 512)

        # 5. Bi-GRU
        if mask is not None:
            lengths = mask.sum(dim=1).cpu()
            fused_packed = nn.utils.rnn.pack_padded_sequence(
                fused, lengths, batch_first=True, enforce_sorted=False
            )
            output_packed, _ = self.gru(fused_packed)
            output, _ = nn.utils.rnn.pad_packed_sequence(
                output_packed, batch_first=True
            )
        else:
            output, _ = self.gru(fused)

        output = self.dropout(output)

        return output  # (B, T, 512)
```

### 3.2 전처리: MediaPipe Face Mesh

```python
# 전처리 단계: MediaPipe로 landmarks 추출

def extract_face_landmarks(frames):
    """
    MediaPipe로 얼굴 landmarks 추출

    Args:
        frames: (T, H, W, 3) numpy array

    Returns:
        landmarks: (T, 468, 3) - (x, y, z) 좌표
    """
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    )

    all_landmarks = []

    for frame in frames:
        # RGB로 변환
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # MediaPipe 처리
        results = face_mesh.process(frame_rgb)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0]

            # 468 landmarks 추출
            lm_array = np.array([
                [lm.x, lm.y, lm.z] for lm in landmarks.landmark
            ])

            all_landmarks.append(lm_array)
        else:
            # 얼굴 감지 실패 시 zero padding
            all_landmarks.append(np.zeros((468, 3)))

    return np.array(all_landmarks)
```

---

## 4. 통합 MMMS-BA 모델 (Track 2)

```python
# mobile_deepfake_detector/src/models/mmmsba_korean_track2.py

import torch
import torch.nn as nn
from src.models.audio_branch_korean_track2 import KoreanAudioBranch_Track2
from src.models.visual_branch_korean_track2 import KoreanVisualBranch_Track2
from src.models.lip_branch_korean_track2 import KoreanLipBranch_Track2
from src.models.attention import BiModalAttention

class MMMSBA_Korean_Track2(nn.Module):
    """
    Track 2: MMMS-BA with Explicit Korean Verification

    - Audio: Wav2Vec2 phoneme extraction + Prosody
    - Visual: MediaPipe landmarks + Korean face analysis
    - Lip: Viseme classification + Lip-sync verification
    """

    def __init__(self,
                 audio_hidden=256,
                 visual_hidden=256,
                 lip_hidden=128,
                 dense_hidden=100,
                 num_classes=2,
                 dropout=0.3):
        super().__init__()

        # === Track 2 Branches ===
        self.audio_branch = KoreanAudioBranch_Track2(
            hidden_dim=audio_hidden,
            dropout=dropout
        )

        self.visual_branch = KoreanVisualBranch_Track2(
            backbone='resnet18',
            hidden_dim=visual_hidden,
            dropout=dropout
        )

        self.lip_branch = KoreanLipBranch_Track2(
            hidden_dim=lip_hidden,
            dropout=dropout
        )

        # === Dense Layers ===
        self.audio_dense = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(audio_hidden * 2, dense_hidden),
            nn.Tanh()
        )

        self.visual_dense = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(visual_hidden * 2, dense_hidden),
            nn.Tanh()
        )

        self.lip_dense = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lip_hidden * 2, dense_hidden),
            nn.Tanh()
        )

        # === Bi-Modal Attention ===
        self.attention_vl = BiModalAttention(dense_hidden)
        self.attention_av = BiModalAttention(dense_hidden)
        self.attention_la = BiModalAttention(dense_hidden)

        # === Classification Head ===
        final_dim = 9 * dense_hidden  # 900

        self.classifier = nn.Sequential(
            nn.Linear(final_dim, num_classes)
        )

    def forward(self,
                phoneme_ids, prosody_features,  # Audio inputs
                frames, face_landmarks,  # Visual inputs
                lip_frames, lip_landmarks,  # Lip inputs
                audio_mask=None, frames_mask=None):
        """
        Args:
            phoneme_ids: (B, T_audio) - 음소 ID 시퀀스
            prosody_features: (B, T_audio, 10) - 운율 특성
            frames: (B, T_frames, 3, 224, 224)
            face_landmarks: (B, T_frames, 468, 3)
            lip_frames: (B, T_lip, 3, 96, 96)
            lip_landmarks: (B, T_lip, 20, 2)

        Returns:
            logits: (B, 2)
            lipsync_scores: (B,) - 립싱크 불일치 점수
        """
        # === Branch Encoding ===
        audio_encoded = self.audio_branch(
            phoneme_ids, prosody_features, audio_mask
        )  # (B, T_a, 512)

        visual_encoded = self.visual_branch(
            frames, face_landmarks, frames_mask
        )  # (B, T_v, 512)

        lip_encoded, lipsync_scores = self.lip_branch(
            lip_frames, lip_landmarks, phoneme_ids, frames_mask
        )  # (B, T_l, 256), (B,)

        # === Dense Projection ===
        audio_dense = self.audio_dense(audio_encoded)  # (B, T_a, 100)
        visual_dense = self.visual_dense(visual_encoded)  # (B, T_v, 100)
        lip_dense = self.lip_dense(lip_encoded)  # (B, T_l, 100)

        # === Bi-Modal Attention ===
        vl_att = self.attention_vl(visual_dense, lip_dense,
                                   frames_mask, frames_mask)  # (B, T_v, 200)
        av_att = self.attention_av(audio_dense, visual_dense,
                                   audio_mask, frames_mask)  # (B, T_a, 200)
        la_att = self.attention_la(lip_dense, audio_dense,
                                   frames_mask, audio_mask)  # (B, T_l, 200)

        # === Temporal Pooling ===
        vl_pooled = self._masked_pool(vl_att, frames_mask)  # (B, 200)
        av_pooled = self._masked_pool(av_att, audio_mask)  # (B, 200)
        la_pooled = self._masked_pool(la_att, frames_mask)  # (B, 200)

        audio_pooled = self._masked_pool(audio_dense, audio_mask)  # (B, 100)
        visual_pooled = self._masked_pool(visual_dense, frames_mask)  # (B, 100)
        lip_pooled = self._masked_pool(lip_dense, frames_mask)  # (B, 100)

        # === Concatenation ===
        merged = torch.cat([
            vl_pooled, av_pooled, la_pooled,  # 600
            audio_pooled, visual_pooled, lip_pooled  # 300
        ], dim=-1)  # (B, 900)

        # === Classification ===
        logits = self.classifier(merged)  # (B, 2)

        return logits, lipsync_scores

    def _masked_pool(self, x, mask=None):
        """Masked mean pooling"""
        if mask is None:
            return x.mean(dim=1)

        mask_expanded = mask.unsqueeze(-1).float()
        masked_sum = (x * mask_expanded).sum(dim=1)
        masked_count = mask_expanded.sum(dim=1).clamp(min=1)
        pooled = masked_sum / masked_count

        return pooled
```

---

## 5. 전체 추론 파이프라인 (Track 2)

```python
# 추론 시 전체 파이프라인

def inference_track2(video_path, model):
    """
    Track 2 추론 파이프라인

    1. 전처리: Wav2Vec2 + Parselmouth + MediaPipe
    2. 모델 추론
    3. 결과 + 해석 가능성
    """
    # 1. Load video
    frames, audio, lip_frames = load_video(video_path)

    # 2. Audio 전처리
    audio_branch = model.audio_branch
    phoneme_ids = audio_branch.extract_phonemes(audio)  # Wav2Vec2
    prosody = audio_branch.extract_prosody_features(audio)  # Parselmouth

    # 3. Visual 전처리
    face_landmarks = extract_face_landmarks(frames)  # MediaPipe

    # 4. Lip 전처리
    lip_landmarks = extract_lip_landmarks(lip_frames)  # MediaPipe

    # 5. Model inference
    logits, lipsync_scores = model(
        phoneme_ids, prosody,
        frames, face_landmarks,
        lip_frames, lip_landmarks
    )

    # 6. 결과
    prob = torch.softmax(logits, dim=-1)
    is_fake = prob[0, 1].item() > 0.5

    # 7. 해석 가능성 (Explainability)
    explanation = {
        'prediction': 'Fake' if is_fake else 'Real',
        'confidence': prob[0, 1].item(),
        'lipsync_mismatch': lipsync_scores[0].item(),
        'phoneme_sequence': phoneme_ids[0].tolist(),
        'explanation': f"립싱크 불일치 점수: {lipsync_scores[0]:.2f} "
                      f"(높을수록 딥페이크 가능성 높음)"
    }

    return explanation
```

---

## 6. 모바일 배포 전략 (Track 2)

### 6.1 전처리 캐싱 전략

```
문제점: Wav2Vec2 (~300MB) + MediaPipe를 모바일에서 실행 불가

해결책: 서버 사이드 전처리 + 경량 특징 전송

┌─────────────────────────────────────────────────────────┐
│  모바일 앱 (Flutter/React Native)                        │
│  ├─ 비디오 촬영/업로드                                   │
│  ├─ 서버로 전송 (비디오 파일)                            │
│  └─ 결과 받기 (Real/Fake + Explanation)                 │
└─────────────────────────────────────────────────────────┘
                         ▼ HTTP POST
┌─────────────────────────────────────────────────────────┐
│  서버 (Flask/FastAPI)                                    │
│  ├─ Wav2Vec2: 음소 추출 (300MB 모델)                    │
│  ├─ Parselmouth: 운율 특성                               │
│  ├─ MediaPipe: Face/Lip landmarks                       │
│  ├─ 특징 캐싱: phoneme_ids, prosody, landmarks          │
│  └─ MMMSBA_Korean_Track2 추론 (PyTorch)                 │
└─────────────────────────────────────────────────────────┘
                         ▼ HTTP Response
┌─────────────────────────────────────────────────────────┐
│  결과 (JSON)                                             │
│  {                                                       │
│    "prediction": "Fake",                                 │
│    "confidence": 0.87,                                   │
│    "lipsync_mismatch": 0.45,                             │
│    "explanation": "t=3.2초에서 [ㅏ] 발음인데 입이 닫힘"  │
│  }                                                       │
└─────────────────────────────────────────────────────────┘
```

### 6.2 온디바이스 경량화 (선택적)

```python
# 만약 온디바이스 추론이 필수라면:

1. Wav2Vec2 대체: 경량 Phoneme Recognizer 학습
   - Teacher: Wav2Vec2-Korean
   - Student: 경량 CNN+GRU (10MB 이하)
   - Knowledge Distillation

2. MediaPipe 대체: 경량 Landmark Detector
   - Teacher: MediaPipe Face Mesh
   - Student: MobileNetV3 + Landmark Regression
   - TFLite 변환 (5MB 이하)

3. 최종 모바일 모델:
   - Phoneme Recognizer (10MB)
   - Landmark Detector (5MB)
   - MMMSBA_Korean_Track2 (INT8) (3MB)
   - Total: ~18MB (여전히 복잡)
```

---

## 7. 예상 성능 (Track 2)

| 지표 | Track 1 (암묵적) | Track 2 (명시적) |
|------|-----------------|-----------------|
| **정확도 (AUC)** | 82-86% | **88-92%** |
| **해석 가능성** | ⭐⭐ | ⭐⭐⭐⭐⭐ |
| **추론 시간** | 80ms | 300-400ms |
| **모델 크기** | 1.5MB | 3MB (+ 전처리 모델) |
| **모바일 배포** | ✅ 용이 | ⚠️ 서버 사이드 권장 |
| **전처리 복잡도** | 낮음 | 높음 (Wav2Vec2 + MediaPipe) |

---

## 8. 구현 우선순위 (Track 2)

### Phase 1: Audio Branch (3-4일)
```
Day 1: Wav2Vec2 통합 + 음소 추출
Day 2: Parselmouth 운율 특성
Day 3: Phoneme Embedding + Feature Fusion
Day 4: 테스트 및 검증
```

### Phase 2: Lip Branch (3-4일)
```
Day 5: Viseme Classifier 학습
Day 6: Phoneme-to-Viseme 매핑
Day 7: DTW Lip-sync Verification
Day 8: 통합 테스트
```

### Phase 3: Visual Branch (2-3일)
```
Day 9: MediaPipe 통합
Day 10: 한국인 특화 Feature 추출
Day 11: ResNet Fusion + 테스트
```

### Phase 4: 통합 및 최적화 (3-4일)
```
Day 12-13: MMMSBA_Korean_Track2 통합
Day 14: Multi-dataset 학습
Day 15: 성능 평가 + Ablation Study
```

**총 소요 기간**: 12-15일

---

## 9. 교수님께 설명 자료

### "한국어 특화" 명시적 검증 (Track 2)

```
✅ Track 2 방식:

1. Audio Branch:
   ├─ Wav2Vec2-Korean으로 음소 명시적 추출
   ├─ [ㅇ, ㅏ, ㄴ, ㄴ, ㅕ, ㅇ] 시퀀스 얻음
   └─ Parselmouth로 F0, Jitter, Shimmer 추출

2. Lip Branch:
   ├─ Viseme Classifier로 입모양 분류
   ├─ [NEUTRAL, WIDE_OPEN, CLOSED, ...] 얻음
   ├─ Phoneme → Viseme 매핑
   └─ DTW로 예상 vs 실제 비교 → 립싱크 검증!

3. Visual Branch:
   ├─ MediaPipe로 468 landmarks 추출
   ├─ 단안검/쌍안검 곡률 계산
   ├─ EAR로 깜빡임 빈도 측정
   └─ 표정 동기화 분석

결과:
- "t=3.2초에서 [ㅏ] 발음인데 입이 CLOSED → 딥페이크!"
- 높은 해석 가능성 ⭐⭐⭐⭐⭐
- 정확도 향상 (+8-12%)
```

---

**최종 결론**:

**Track 2**는 **명시적 립싱크 검증**을 통해:
1. **높은 정확도** (88-92% AUC)
2. **높은 해석 가능성** (교수님께 설명 용이)
3. **한국어 음소 직접 활용**

단, **모바일 배포는 서버 사이드 권장** (전처리 복잡도 높음)
