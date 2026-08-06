# 1117 Hybrid MMMS-BA + PIA XAI Pipeline - Parallel Agent Implementation Plan

**생성일**: 2025-11-17
**목적**: 최종 목표 파이프라인(1117 Full-Frame Real-Time Inference) 구현을 위한 병렬 에이전트 작업 계획
**전략**: 기존 코드 최대한 재활용 (1117_PIA_XAI_VISUALIZATION_FILES.md, 1117_MMMS_BA_VISUALIZATION_FILES.md)
**출력 형식**: hybrid_xai_interface.ts 준수

---

## 🎯 전체 파이프라인 개요

```
Raw Video (.mp4)
    ↓
[Stage 1: MMMS-BA Temporal Scanner]
    ├── 전체 프레임 스캔 (frame-level prediction)
    ├── Suspicious intervals 식별 (fake_prob > 0.6)
    └── 출력: stage1_timeline (frame probabilities, intervals)
    ↓
[Stage 2: PIA XAI Analyzer]
    ├── 각 suspicious interval을 14×5 PIA 포맷으로 리샘플링
    ├── PIA 모델로 상세 XAI 분석
    └── 출력: stage2_interval_analysis (per-interval XAI)
    ↓
[Aggregation & Korean Summary]
    ├── 전체 interval XAI 결과 통합
    ├── 한국어 설명 생성
    └── 최종 출력: HybridDeepfakeXAIResult (JSON + PNG)
```

---

## 🤖 병렬 에이전트 구성 (4개 + 2개 보조)

### Agent 1: MMMS-BA Stage1 Integrator 🔵
**역할**: MMMS-BA 모델의 temporal prediction을 Stage 1 pipeline으로 통합
**기존 파일 재활용**:
- ✅ `visualize_temporal_prediction.py` - 프레임별 예측 로직 재활용
- ✅ `mmms_ba_adapter.py` - Full-frame 로딩 재활용
- ✅ `teacher.py` - MMMS-BA 모델 (frame_level=True)
- 🚧 `hybrid_mmms_pia_explainer.py` - Stage1Scanner 클래스 확장

**작업 내용**:
1. **기존 코드 통합** (새 파일 만들지 않음):
   ```python
   # hybrid_mmms_pia_explainer.py에 추가
   class Stage1Scanner:
       def __init__(self, model_path, config_path):
           # visualize_temporal_prediction.py의 모델 로딩 로직 재활용
           self.model = MMMSBA(...)
           self.adapter = MMSBAdapter()

       def scan_video(self, video_path):
           # visualize_temporal_prediction.py의 prediction 로직 재활용
           frames, timestamps = self.adapter.load_npz_with_full_frames(...)
           frame_predictions = []  # (T,) Fake 확률

           for i in range(len(frames)):
               prob_fake = self.model(audio, frames[i:i+1], lip)
               frame_predictions.append(prob_fake)

           # Suspicious intervals 탐지 (threshold=0.6)
           intervals = self._detect_suspicious_intervals(
               frame_predictions, timestamps, threshold=0.6
           )

           return {
               'frame_probabilities': [...],  # hybrid_xai_interface.ts 형식
               'suspicious_intervals': [...],
               'statistics': {...}
           }
   ```

2. **Suspicious Interval Detection 구현**:
   ```python
   def _detect_suspicious_intervals(self, probs, timestamps, threshold=0.6):
       # 연속된 suspicious 프레임을 interval로 그룹핑
       # min_interval_frames=14 (PIA 최소 요구사항)
       # merge_nearby_intervals=True (1초 이내는 합침)
   ```

3. **Timeline 시각화 생성**:
   ```python
   # visualize_temporal_prediction.py의 시각화 코드 재활용
   def visualize_stage1_timeline(self, result, output_path):
       # 3-row layout: frames + graph + heatmap
       # 기존 코드 그대로 사용, 파일명만 변경
   ```

**출력**:
- `stage1_timeline` 객체 (hybrid_xai_interface.ts 형식)
- `outputs/xai/hybrid/{video_id}/stage1_timeline.png`

**검증 항목**:
- [ ] frame_probabilities 배열 형식 준수
- [ ] suspicious_intervals 구조 정확성
- [ ] visualization PNG 생성 확인
- [ ] threshold=0.6 적용 확인

---

### Agent 2: PIA Stage2 Integrator 🟢
**역할**: PIA XAI 분석을 Stage 2 pipeline으로 통합
**기존 파일 재활용**:
- ✅ `pia_explainer.py` - XAI 분석 로직 그대로 사용
- ✅ `pia_visualizer.py` - 시각화 로직 그대로 사용
- ✅ `pia_model.py` - PIA 모델
- ✅ `enhanced_mar_extractor.py` - MAR 추출
- ✅ `arcface_extractor.py` - ArcFace 추출
- ✅ `hybrid_phoneme_aligner_v2.py` - 음소 추출
- 🚧 `hybrid_mmms_pia_explainer.py` - Stage2Analyzer 클래스 확장

**작업 내용**:
1. **기존 PIA XAI 재활용**:
   ```python
   # hybrid_mmms_pia_explainer.py에 추가
   class Stage2Analyzer:
       def __init__(self, pia_model_path, config_path):
           self.pia_model = PIAModel(...)
           self.explainer = PIAExplainer(self.pia_model)  # ✅ 기존 클래스 재활용
           self.visualizer = PIAVisualizer()               # ✅ 기존 클래스 재활용

       def analyze_interval(self, interval, video_path):
           # 1. Interval → 14×5 PIA 포맷 리샘플링
           pia_features = self._resample_to_pia_format(interval, video_path)

           # 2. PIA XAI 분석 (기존 explainer 그대로 사용)
           xai_result = self.explainer.explain(
               pia_features['geometry'],
               pia_features['images'],
               pia_features['arcface'],
               pia_features['mask'],
               pia_features['phonemes'],
               pia_features['timestamps']
           )  # ✅ pia_explainer.py의 explain() 그대로 사용

           # 3. 결과를 hybrid_xai_interface.ts 형식으로 변환
           return self._format_stage2_result(xai_result, interval)
   ```

2. **Interval → PIA 리샘플링 구현**:
   ```python
   def _resample_to_pia_format(self, interval, video_path):
       # interval: {start_frame, end_frame, start_time_sec, end_time_sec}
       # 1. 음소 추출 (hybrid_phoneme_aligner_v2.py 재활용)
       aligner = HybridPhonemeAligner(...)
       alignment = aligner.align_video(video_path)

       # 2. Interval 시간 범위 내 음소 필터링
       phonemes_in_interval = [
           p for p in alignment['phonemes']
           if interval['start_time_sec'] <= p['time'] < interval['end_time_sec']
       ]

       # 3. 14×5 그리드 생성 (KoreanPhonemeDataset 로직 재활용)
       # - 14개 음소로 리샘플링 (uniform/interpolate)
       # - 각 음소당 5 프레임

       # 4. MAR/ArcFace/Frames 추출
       # enhanced_mar_extractor.py, arcface_extractor.py 재활용
   ```

3. **결과 포맷 변환**:
   ```python
   def _format_stage2_result(self, xai_result, interval):
       # pia_explainer.py의 출력 → hybrid_xai_interface.ts 형식
       return {
           'interval_id': interval['interval_id'],
           'time_range': f"{interval['start_time_sec']:.1f}s-{interval['end_time_sec']:.1f}s",
           'prediction': xai_result['prediction'],
           'confidence': xai_result['confidence'],
           'branch_contributions': {
               'visual': {...},      # xai_result에서 추출
               'geometry': {...},
               'identity': {...}
           },
           'phoneme_analysis': {...},
           'temporal_analysis': {...},
           'geometry_analysis': {...},
           'korean_explanation': xai_result['korean_summary']
       }
   ```

4. **시각화 생성** (기존 코드 재활용):
   ```python
   def visualize_interval(self, xai_result, output_path, interval_id):
       # ✅ pia_visualizer.py의 visualize_full_analysis() 그대로 사용
       self.visualizer.visualize_full_analysis(xai_result, output_path, interval_id)
   ```

**출력**:
- `stage2_interval_analysis[]` 배열 (각 suspicious interval마다)
- `outputs/xai/hybrid/{video_id}/stage2_interval_{i}_xai.png` (각 interval)

**검증 항목**:
- [ ] PIA 리샘플링 정확성 (14×5 그리드)
- [ ] XAI 분석 결과 형식 준수
- [ ] Visualization PNG 생성 확인
- [ ] Korean explanation 포함 확인

---

### Agent 3: Pipeline Orchestrator 🟡
**역할**: Stage1 + Stage2를 연결하고, 최종 HybridDeepfakeXAIResult 생성
**기존 파일 확장**:
- 🚧 `hybrid_mmms_pia_explainer.py` - HybridXAIPipeline 클래스 구현

**작업 내용**:
1. **Pipeline 클래스 구현**:
   ```python
   # hybrid_mmms_pia_explainer.py (기존 파일 확장)
   class HybridXAIPipeline:
       def __init__(self, mmms_config, pia_config):
           self.stage1 = Stage1Scanner(mmms_config)      # Agent 1이 구현
           self.stage2 = Stage2Analyzer(pia_config)      # Agent 2가 구현

       def analyze_video(self, video_path, video_id):
           # 1. Stage 1: MMMS-BA Temporal Scan
           stage1_result = self.stage1.scan_video(video_path)

           # 2. Stage 2: PIA XAI Analysis (per interval)
           stage2_results = []
           for interval in stage1_result['suspicious_intervals']:
               interval_xai = self.stage2.analyze_interval(interval, video_path)
               stage2_results.append(interval_xai)

           # 3. Aggregate Insights
           aggregated = self._aggregate_insights(stage2_results)

           # 4. Overall Detection
           detection = self._compute_overall_detection(stage1_result, stage2_results)

           # 5. Korean Summary
           summary = self._generate_korean_summary(detection, aggregated)

           # 6. Assemble HybridDeepfakeXAIResult
           return self._build_final_result(
               video_path, video_id,
               stage1_result, stage2_results,
               detection, summary, aggregated
           )
   ```

2. **Aggregation 로직**:
   ```python
   def _aggregate_insights(self, stage2_results):
       # 전체 interval에서 가장 의심스러운 음소 추출
       top_suspicious_phonemes = [...]

       # Branch contribution 평균
       branch_trends = {
           'visual_avg': mean([r['branch_contributions']['visual']['contribution_percent'] for r in stage2_results]),
           'geometry_avg': ...,
           'identity_avg': ...
       }

       # MAR anomaly 요약
       mar_summary = {...}

       return {
           'top_suspicious_phonemes': top_suspicious_phonemes,
           'branch_trends': branch_trends,
           'mar_summary': mar_summary
       }
   ```

3. **Overall Detection**:
   ```python
   def _compute_overall_detection(self, stage1_result, stage2_results):
       # 방법 1: Stage1 suspicious ratio 기반
       suspicious_ratio = len(stage1_result['suspicious_intervals']) / total_frames

       # 방법 2: Stage2 PIA 예측 평균
       pia_avg_confidence = mean([r['confidence'] for r in stage2_results])

       # 최종 verdict (threshold=0.5)
       verdict = 'fake' if suspicious_ratio > 0.5 or pia_avg_confidence > 0.5 else 'real'

       return {
           'verdict': verdict,
           'confidence': ...,
           'probabilities': {'real': ..., 'fake': ...},
           'suspicious_frame_count': ...,
           'suspicious_frame_ratio': ...
       }
   ```

4. **Korean Summary 생성**:
   ```python
   def _generate_korean_summary(self, detection, aggregated):
       if detection['verdict'] == 'fake':
           title = f"⚠️ 딥페이크 영상 의심됨 (신뢰도: {detection['confidence']*100:.1f}%)"
           risk_level = 'high' if detection['confidence'] > 0.8 else 'medium'
       else:
           title = f"✅ 진짜 영상으로 판정 (신뢰도: {detection['confidence']*100:.1f}%)"
           risk_level = 'low'

       # Primary reason from top phoneme
       top_phoneme = aggregated['top_suspicious_phonemes'][0]
       primary_reason = f"{top_phoneme['phoneme']} 발음 시 입 움직임이 부자연스럽습니다"

       return {
           'title': title,
           'risk_level': risk_level,
           'primary_reason': primary_reason,
           ...
       }
   ```

5. **최종 결과 조립**:
   ```python
   def _build_final_result(self, video_path, video_id, stage1, stage2, detection, summary, aggregated):
       # hybrid_xai_interface.ts 형식 완전 준수
       return {
           'metadata': {...},
           'video_info': {...},
           'detection': detection,
           'summary': summary,
           'stage1_timeline': stage1,
           'stage2_interval_analysis': stage2,
           'aggregated_insights': aggregated,
           'model_info': {...},
           'outputs': {
               'stage1_timeline': f"outputs/xai/hybrid/{video_id}/stage1_timeline.png",
               'stage2_intervals': [f"outputs/xai/hybrid/{video_id}/stage2_interval_{i}_xai.png" for i in range(len(stage2))],
               'combined_json': f"outputs/xai/hybrid/{video_id}/result.json",
               'combined_summary': f"outputs/xai/hybrid/{video_id}/summary.png"
           }
       }
   ```

**출력**:
- `HybridDeepfakeXAIResult` 객체 (완전한 JSON)
- `outputs/xai/hybrid/{video_id}/result.json`

**검증 항목**:
- [ ] Stage1 + Stage2 연결 정상 동작
- [ ] Aggregation 로직 정확성
- [ ] Overall detection verdict 정확성
- [ ] JSON 출력 형식 완전 준수

---

### Agent 4: Output Format Validator 🟣
**역할**: 출력이 hybrid_xai_interface.ts를 정확히 준수하는지 검증
**기존 파일 활용**:
- ✅ `hybrid_xai_interface.ts` - TypeScript 인터페이스 정의
- 🆕 `validate_hybrid_output.py` - 검증 스크립트 (새로 생성 필요)

**작업 내용**:
1. **TypeScript → Python Schema 변환**:
   ```python
   # validate_hybrid_output.py (새 파일)
   from typing import TypedDict, List, Literal

   class HybridDeepfakeXAIResult(TypedDict):
       metadata: dict  # {...}
       video_info: dict
       detection: dict
       summary: dict
       stage1_timeline: dict
       stage2_interval_analysis: List[dict]
       aggregated_insights: dict
       model_info: dict
       outputs: dict
   ```

2. **필드 검증 함수**:
   ```python
   def validate_result(result: dict) -> tuple[bool, List[str]]:
       errors = []

       # 1. 필수 키 체크
       required_keys = ['metadata', 'video_info', 'detection', 'summary',
                        'stage1_timeline', 'stage2_interval_analysis',
                        'aggregated_insights', 'model_info', 'outputs']
       for key in required_keys:
           if key not in result:
               errors.append(f"Missing required key: {key}")

       # 2. Stage1 timeline 구조 검증
       if 'stage1_timeline' in result:
           errors.extend(_validate_stage1_timeline(result['stage1_timeline']))

       # 3. Stage2 interval analysis 구조 검증
       if 'stage2_interval_analysis' in result:
           errors.extend(_validate_stage2_intervals(result['stage2_interval_analysis']))

       # 4. Detection 필드 검증
       if 'detection' in result:
           errors.extend(_validate_detection(result['detection']))

       return (len(errors) == 0, errors)
   ```

3. **자동 검증 실행**:
   ```python
   # Agent 3가 생성한 결과를 자동으로 검증
   if __name__ == '__main__':
       result_path = 'outputs/xai/hybrid/00000/result.json'
       with open(result_path) as f:
           result = json.load(f)

       is_valid, errors = validate_result(result)

       if is_valid:
           print("✅ Output format validation PASSED")
       else:
           print("❌ Output format validation FAILED")
           for error in errors:
               print(f"  - {error}")
   ```

**출력**:
- 검증 보고서 (콘솔 출력)
- 오류 발견 시 상세 메시지

**검증 항목**:
- [ ] 모든 필수 키 존재
- [ ] stage1_timeline 구조 정확
- [ ] stage2_interval_analysis 배열 형식
- [ ] detection verdict 유효성
- [ ] 파일 경로 존재 확인

---

### Agent 5: Feature Extractor Helper (보조) 🔶
**역할**: Stage2에서 필요한 feature extraction 보조
**기존 파일 활용**:
- ✅ `enhanced_mar_extractor.py` - MAR 추출 (그대로 사용)
- ✅ `arcface_extractor.py` - ArcFace 추출 (그대로 사용)
- ✅ `hybrid_phoneme_aligner_v2.py` - 음소 추출 (그대로 사용)
- ✅ `preprocessing.py` - ShortsPreprocessor (프레임/립 추출)

**작업 내용**:
- Agent 2가 요청하는 feature extraction 작업 지원
- 기존 extractor 클래스들의 인터페이스를 유지하며 재활용
- **새 파일 생성 없음** - 기존 코드 그대로 사용

---

### Agent 6: Test & Integration Validator (보조) 🔷
**역할**: 전체 파이프라인의 end-to-end 테스트
**기존 파일 활용**:
- ✅ `test_pia_xai.py` - PIA XAI 테스트 참고
- 🆕 `test_hybrid_pipeline.py` - 통합 테스트 스크립트

**작업 내용**:
1. **통합 테스트 스크립트 작성**:
   ```python
   # test_hybrid_pipeline.py (새 파일)
   from src.xai.hybrid_mmms_pia_explainer import HybridXAIPipeline

   def test_full_pipeline():
       # 1. Pipeline 초기화
       pipeline = HybridXAIPipeline(
           mmms_config='configs/train_teacher_korean.yaml',
           pia_config='configs/train_pia.yaml'
       )

       # 2. 테스트 샘플 (FAKE + REAL)
       test_samples = [
           ('preprocessed_data_phoneme/test/test_00000.npz', 'fake'),
           ('preprocessed_data_phoneme/test/test_00002.npz', 'real')
       ]

       for npz_path, expected_label in test_samples:
           # 3. 분석 실행
           result = pipeline.analyze_video(npz_path, video_id=os.path.basename(npz_path))

           # 4. 검증
           assert result['detection']['verdict'] == expected_label
           assert os.path.exists(result['outputs']['stage1_timeline'])
           print(f"✅ {npz_path}: {result['detection']['verdict']} (correct)")
   ```

2. **성능 테스트**:
   - 처리 시간 측정 (목표: <10초/영상)
   - 메모리 사용량 모니터링

---

## 📊 병렬 작업 흐름도

```
┌─────────────────────┐
│ Agent 5 (Helper)    │ ← Feature Extraction 지원
│ ✅ 기존 extractor   │    (MAR, ArcFace, Phoneme)
└──────────┬──────────┘
           │
           ▼
┌──────────────────────────────────────────────────────────┐
│                    Phase 1: 병렬 구현                     │
├──────────────────────────────────────────────────────────┤
│                                                           │
│  ┌─────────────────┐        ┌─────────────────┐         │
│  │ Agent 1         │        │ Agent 2         │         │
│  │ Stage1 Scanner  │        │ Stage2 Analyzer │         │
│  │ ✅ visualize_*  │        │ ✅ pia_explainer│         │
│  │ ✅ mmms_adapter │        │ ✅ pia_visualizer│        │
│  └────────┬────────┘        └────────┬────────┘         │
│           │                          │                   │
│           ▼                          ▼                   │
│  stage1_timeline              stage2_intervals           │
│                                                           │
└──────────────────────────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────────┐
│                    Phase 2: 통합                          │
├──────────────────────────────────────────────────────────┤
│                                                           │
│  ┌──────────────────────────────────────┐                │
│  │ Agent 3: Pipeline Orchestrator       │                │
│  │ 🚧 hybrid_mmms_pia_explainer.py      │                │
│  │   ├── Stage1 + Stage2 연결           │                │
│  │   ├── Aggregation 로직               │                │
│  │   └── Korean Summary 생성            │                │
│  └────────────────┬─────────────────────┘                │
│                   │                                       │
│                   ▼                                       │
│        HybridDeepfakeXAIResult                            │
│                                                           │
└──────────────────────────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────────┐
│                    Phase 3: 검증                          │
├──────────────────────────────────────────────────────────┤
│                                                           │
│  ┌─────────────────┐        ┌─────────────────┐         │
│  │ Agent 4         │        │ Agent 6         │         │
│  │ Format Validator│        │ Test Runner     │         │
│  │ ✅ hybrid_xai_  │        │ 🆕 test_hybrid_ │         │
│  │    interface.ts │        │    pipeline.py  │         │
│  └────────┬────────┘        └────────┬────────┘         │
│           │                          │                   │
│           ▼                          ▼                   │
│    검증 보고서                   E2E 테스트 결과           │
│                                                           │
└──────────────────────────────────────────────────────────┘
```

---

## ✅ 에이전트별 체크리스트

### Agent 1: MMMS-BA Stage1 Integrator
- [ ] `hybrid_mmms_pia_explainer.py`에 `Stage1Scanner` 클래스 추가
- [ ] `visualize_temporal_prediction.py`의 로직 재활용 확인
- [ ] `MMSBAdapter.load_npz_with_full_frames()` 통합
- [ ] Suspicious interval detection 구현
- [ ] Timeline 시각화 PNG 생성
- [ ] `stage1_timeline` 객체 출력 확인

### Agent 2: PIA Stage2 Integrator
- [ ] `hybrid_mmms_pia_explainer.py`에 `Stage2Analyzer` 클래스 추가
- [ ] `PIAExplainer.explain()` 재활용 확인
- [ ] `PIAVisualizer.visualize_full_analysis()` 재활용 확인
- [ ] Interval → 14×5 PIA 포맷 리샘플링 구현
- [ ] 각 interval마다 XAI PNG 생성
- [ ] `stage2_interval_analysis[]` 배열 출력 확인

### Agent 3: Pipeline Orchestrator
- [ ] `HybridXAIPipeline` 클래스 구현
- [ ] Stage1 + Stage2 연결 로직
- [ ] Aggregation 로직 구현
- [ ] Overall detection 계산
- [ ] Korean summary 생성
- [ ] `HybridDeepfakeXAIResult` JSON 출력

### Agent 4: Output Format Validator
- [ ] `validate_hybrid_output.py` 생성
- [ ] TypeScript → Python schema 변환
- [ ] 필드 검증 함수 구현
- [ ] 자동 검증 스크립트 실행
- [ ] 오류 리포트 생성

### Agent 5: Feature Extractor Helper
- [ ] 기존 extractor 인터페이스 확인
- [ ] Agent 2 지원 준비
- [ ] 추가 작업 없음 (기존 코드 재활용)

### Agent 6: Test & Integration Validator
- [ ] `test_hybrid_pipeline.py` 생성
- [ ] FAKE 샘플 E2E 테스트
- [ ] REAL 샘플 E2E 테스트
- [ ] 성능 측정 (처리 시간, 메모리)
- [ ] 통합 검증 보고서

---

## 🚀 실행 순서

### Phase 1: 병렬 구현 (Day 1-2)
```bash
# Terminal 1: Agent 1
claude  # MMMS-BA Stage1 구현

# Terminal 2: Agent 2
claude  # PIA Stage2 구현

# Terminal 3: Agent 5
claude  # Feature Extraction 지원
```

### Phase 2: 통합 (Day 3)
```bash
# Terminal 1: Agent 3
claude  # Pipeline Orchestrator 구현
```

### Phase 3: 검증 (Day 4)
```bash
# Terminal 1: Agent 4
claude  # Format Validator 실행

# Terminal 2: Agent 6
claude  # E2E Test 실행
```

---

## 📁 수정/생성 파일 목록

### 기존 파일 확장 (수정):
- ✏️ `mobile_deepfake_detector/src/xai/hybrid_mmms_pia_explainer.py`
  - `Stage1Scanner` 클래스 추가
  - `Stage2Analyzer` 클래스 추가
  - `HybridXAIPipeline` 클래스 추가

### 새 파일 생성 (최소화):
- 🆕 `mobile_deepfake_detector/validate_hybrid_output.py` (Agent 4)
- 🆕 `mobile_deepfake_detector/test_hybrid_pipeline.py` (Agent 6)

### 기존 파일 재활용 (수정 없음):
- ✅ `visualize_temporal_prediction.py`
- ✅ `mmms_ba_adapter.py`
- ✅ `teacher.py`
- ✅ `pia_explainer.py`
- ✅ `pia_visualizer.py`
- ✅ `pia_model.py`
- ✅ `enhanced_mar_extractor.py`
- ✅ `arcface_extractor.py`
- ✅ `hybrid_phoneme_aligner_v2.py`
- ✅ `preprocessing.py`

**결론**: 기존 파일 최대한 재활용, 새 파일은 2개만 생성!

---

## 🔍 핵심 결정 사항

1. **코드 재활용 전략**:
   - MMMS-BA: `visualize_temporal_prediction.py` 로직 재활용
   - PIA XAI: `pia_explainer.py` + `pia_visualizer.py` 그대로 사용
   - 통합: `hybrid_mmms_pia_explainer.py` 한 파일에 3개 클래스 추가

2. **새 파일 최소화**:
   - 검증 스크립트 2개만 새로 생성
   - 나머지는 기존 파일 확장

3. **출력 형식 준수**:
   - `hybrid_xai_interface.ts` 완벽 준수
   - Agent 4가 자동 검증

4. **병렬 작업 가능**:
   - Agent 1, 2, 5 동시 작업
   - Agent 3은 1+2 완료 후
   - Agent 4, 6은 3 완료 후

---

**문서 버전**: 1.0
**최종 업데이트**: 2025-11-17
**참조 문서**:
- `1117_PIA_XAI_VISUALIZATION_FILES.md`
- `1117_MMMS_BA_VISUALIZATION_FILES.md`
- `hybrid_xai_interface.ts`
- `1116_hybrid_mmms_ba_pia_xai_pipeline.md`