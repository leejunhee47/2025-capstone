# Stage2Analyzer Architecture Diagram

## Component Relationships

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          Stage2Analyzer                                  │
│                    (PIA XAI Analysis Wrapper)                           │
│                                                                          │
│  Public API:                                                            │
│  ┌────────────────────────────────────────────────────────────┐        │
│  │ analyze_interval(interval, video_path, output_dir)          │        │
│  │   Input: Interval dict from Stage1Scanner                   │        │
│  │   Output: Formatted XAI result (TypeScript-compatible)      │        │
│  └────────────────────────────────────────────────────────────┘        │
│                             │                                            │
│                             ▼                                            │
│  ┌────────────────────────────────────────────────────────────┐        │
│  │ HybridMMSBAPIA.run_stage2_interval_xai()                    │        │
│  │   - Extract interval features                                │        │
│  │   - Resample to 14×5 PIA format                             │        │
│  │   - Call PIAExplainer.explain()                             │        │
│  │   - Call PIAVisualizer.visualize_full_analysis()            │        │
│  └────────────────────────────────────────────────────────────┘        │
│                             │                                            │
│                             ▼                                            │
│  ┌────────────────────────────────────────────────────────────┐        │
│  │ _format_stage2_result()                                     │        │
│  │   - Convert internal format to TypeScript interface         │        │
│  │   - Build 7 XAI sections                                    │        │
│  │   - Return formatted dict                                   │        │
│  └────────────────────────────────────────────────────────────┘        │
└─────────────────────────────────────────────────────────────────────────┘
```

## Data Flow

```
Input (from Stage1Scanner)
┌──────────────────────────────────────────────────────────┐
│ suspicious_interval = {                                   │
│   'interval_id': 0,                                       │
│   'start_frame': 100,                                     │
│   'end_frame': 150,                                       │
│   'start_time_sec': 3.33,                                 │
│   'end_time_sec': 5.0,                                    │
│   'duration_sec': 1.67,                                   │
│   'frame_count': 50,                                      │
│   'mean_fake_prob': 0.75,                                 │
│   'severity': 'high'                                      │
│ }                                                          │
└──────────────────────────────────────────────────────────┘
              │
              ▼
┌──────────────────────────────────────────────────────────┐
│         Stage2Analyzer.analyze_interval()                 │
└──────────────────────────────────────────────────────────┘
              │
              ├─────► Extract video features (frames, geometry, arcface, phonemes)
              │
              ├─────► Slice features for interval [start_frame:end_frame]
              │
              ├─────► Resample to PIA 14×5 format
              │
              ├─────► Run PIAExplainer.explain()
              │       ├─── Branch contribution analysis (Visual, Geometry, Identity)
              │       ├─── Phoneme attention analysis (14 phonemes)
              │       ├─── Temporal heatmap generation (14×5 grid)
              │       ├─── Geometry (MAR) analysis
              │       └─── Korean summary generation
              │
              ├─────► Run PIAVisualizer.visualize_full_analysis()
              │       └─── Generate XAI plot PNG
              │
              ▼
┌──────────────────────────────────────────────────────────┐
│      Stage2Analyzer._format_stage2_result()               │
│                                                            │
│  Convert internal PIA XAI format to TypeScript interface: │
│                                                            │
│  1. prediction:                                           │
│     - Extract verdict, confidence, probabilities          │
│                                                            │
│  2. branch_contributions:                                 │
│     - Calculate percentages from L2 norms                 │
│     - Rank branches (1=highest, 3=lowest)                 │
│     - Determine top_branch                                │
│     - Generate explanation text                           │
│                                                            │
│  3. phoneme_analysis:                                     │
│     - Convert MFA phonemes to Korean (ㅏ, ㅂ, ㅊ, etc.)    │
│     - Sort by attention weight                            │
│     - Mark suspicious phonemes                            │
│     - Generate per-phoneme explanations                   │
│                                                            │
│  4. temporal_analysis:                                    │
│     - Extract 14×5 heatmap data                           │
│     - Find high-risk points (fake_prob > 0.5)             │
│     - Calculate statistics (mean, max, count)             │
│                                                            │
│  5. geometry_analysis:                                    │
│     - Extract MAR statistics                              │
│     - Build phoneme-level MAR table                       │
│     - Identify anomalous frames                           │
│                                                            │
│  6. korean_explanation:                                   │
│     - Extract summary, key_findings, detailed_analysis    │
│     - Convert newline-separated findings to array         │
│                                                            │
│  7. visualization:                                        │
│     - Check if XAI plot exists                            │
│     - Return file path                                    │
└──────────────────────────────────────────────────────────┘
              │
              ▼
Output (TypeScript-compatible)
┌──────────────────────────────────────────────────────────┐
│ interval_xai = {                                          │
│   'interval_id': 0,                                       │
│   'time_range': "3.3s-5.0s",                             │
│   'prediction': {                                         │
│     'verdict': 'fake',                                    │
│     'confidence': 0.87,                                   │
│     'probabilities': {'real': 0.13, 'fake': 0.87}        │
│   },                                                       │
│   'branch_contributions': {                               │
│     'visual': {                                           │
│       'contribution_percent': 82.3,                       │
│       'l2_norm': 45.2,                                    │
│       'rank': 1                                           │
│     },                                                     │
│     'geometry': {...}, 'identity': {...},                │
│     'top_branch': 'visual',                              │
│     'explanation': "Visual branch dominated (82.3%)"     │
│   },                                                       │
│   'phoneme_analysis': {                                   │
│     'phoneme_scores': [                                   │
│       {                                                   │
│         'phoneme_ipa': 'CHh',                            │
│         'phoneme_korean': 'ㅊ',                          │
│         'attention_weight': 0.519,                       │
│         'rank': 1,                                        │
│         'frame_count': 5,                                 │
│         'is_suspicious': True,                           │
│         'explanation': "'ㅊ' 발음 시 어텐션 51.9%"        │
│       },                                                   │
│       // ... 13 more phonemes                             │
│     ],                                                     │
│     'top_phoneme': 'ㅊ',                                  │
│     'total_phonemes': 14                                  │
│   },                                                       │
│   'temporal_analysis': {                                  │
│     'heatmap_data': [[...], [...], ...],  // 14×5         │
│     'high_risk_points': [...],                           │
│     'statistics': {...}                                   │
│   },                                                       │
│   'geometry_analysis': {...},                            │
│   'korean_explanation': {                                │
│     'summary': "이 구간은 FAKE로 판정되었습니다 (87%)",   │
│     'key_findings': [                                     │
│       "• 시각 정보 82.3%, 기하학 12.1%, 신원 5.6%",      │
│       "• 주목도가 높은 음소: ㅊ, ㅏ",                     │
│       "• 신뢰도가 매우 높음 (80% 이상)"                  │
│     ],                                                     │
│     'detailed_analysis': "판정 근거: ..."                │
│   },                                                       │
│   'visualization': {                                      │
│     'xai_plot_url': "outputs/.../interval_0_xai.png"    │
│   }                                                        │
│ }                                                          │
└──────────────────────────────────────────────────────────┘
```

## Code Reuse Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Stage2Analyzer                            │
│                   (NEW - 305 lines)                          │
│                                                              │
│  Only implements:                                           │
│  - Wrapper initialization                                   │
│  - Format conversion logic                                  │
│  - TypeScript interface compliance                          │
└─────────────────────────────────────────────────────────────┘
                        │
                        │ REUSES (no duplication)
                        ▼
┌─────────────────────────────────────────────────────────────┐
│          HybridMMSBAPIA.run_stage2_interval_xai()            │
│                    (EXISTING CODE)                           │
│                                                              │
│  Provides:                                                  │
│  - Feature extraction from video                            │
│  - Interval slicing                                         │
│  - Frame resampling to 14×5                                 │
│  - PIAExplainer integration                                 │
│  - PIAVisualizer integration                                │
└─────────────────────────────────────────────────────────────┘
         │                    │                    │
         ▼                    ▼                    ▼
┌──────────────┐  ┌──────────────────┐  ┌──────────────────┐
│ PIAExplainer │  │  PIAVisualizer   │  │  hybrid_utils    │
│   (REUSED)   │  │    (REUSED)      │  │    (REUSED)      │
│              │  │                  │  │                  │
│ - Branch     │  │ - XAI plot       │  │ - resample_*     │
│   analysis   │  │   generation     │  │ - calculate_*    │
│ - Phoneme    │  │ - Heatmap        │  │ - get_interval_* │
│   attention  │  │   visualization  │  │                  │
│ - Temporal   │  │ - Chart plots    │  │                  │
│   heatmap    │  │                  │  │                  │
│ - MAR        │  │                  │  │                  │
│   analysis   │  │                  │  │                  │
│ - Korean     │  │                  │  │                  │
│   summary    │  │                  │  │                  │
└──────────────┘  └──────────────────┘  └──────────────────┘
```

## Integration with Parallel Agent Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Agent 1: Stage1Scanner                        │
│                                                                      │
│  Input: Raw video file                                              │
│  Output: suspicious_intervals = [                                   │
│    {interval_id, start/end frames/times, severity, ...},            │
│    {interval_id, start/end frames/times, severity, ...},            │
│  ]                                                                   │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                │ Pass intervals to Agent 2
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        Agent 2: Stage2Analyzer                       │
│                                                                      │
│  Input: suspicious_intervals[] + video_path                         │
│  Process: For each interval:                                        │
│    - analyzer.analyze_interval(interval, video_path, output_dir)   │
│  Output: stage2_interval_analysis = [                               │
│    {interval_id, prediction, branches, phonemes, temporal, ...},    │
│    {interval_id, prediction, branches, phonemes, temporal, ...},    │
│  ]                                                                   │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                │ Pass to Agent 3 for aggregation
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    Agent 3: HybridOrchestrator                       │
│                                                                      │
│  Input: stage1_timeline + stage2_interval_analysis                  │
│  Process:                                                            │
│    - Aggregate insights across intervals                            │
│    - Build Korean summary                                           │
│    - Calculate risk levels                                          │
│    - Generate combined visualizations                               │
│  Output: HybridDeepfakeXAIResult (Full TypeScript interface)        │
└─────────────────────────────────────────────────────────────────────┘
```

## Performance Flow

```
Stage2Analyzer.analyze_interval() Timeline:
┌──────────────────────────────────────────────────────────────────┐
│ Time │ Step                                    │ Duration         │
├──────┼─────────────────────────────────────────┼─────────────────┤
│ 0ms  │ Initialize (already done)               │ 0ms              │
│ 0ms  │ Extract video features                  │ 1000-2000ms      │
│ 2s   │ Slice interval features                 │ 10ms             │
│ 2.01s│ Resample to 14×5 format                 │ 50ms             │
│ 2.06s│ PIAExplainer.explain()                  │ 500-1000ms       │
│ 3s   │ PIAVisualizer.visualize_full_analysis() │ 200-300ms        │
│ 3.3s │ _format_stage2_result()                 │ 50ms             │
│ 3.35s│ Return formatted result                 │ 0ms              │
└──────┴─────────────────────────────────────────┴─────────────────┘
Total: ~3-3.5 seconds per interval
```

## Memory Footprint

```
Component Memory Usage:
┌─────────────────────────────────────────────────────────┐
│ Component                  │ Memory       │ Persistent? │
├────────────────────────────┼──────────────┼────────────┤
│ PIA Model (loaded once)    │ ~500MB       │ Yes         │
│ Video features (cached)    │ ~100-200MB   │ Per video   │
│ Interval features          │ ~10-20MB     │ Per interval│
│ PIAExplainer activations   │ ~50MB        │ Per interval│
│ XAI visualization          │ ~5-10MB      │ Per interval│
│ Formatted result           │ <1MB         │ Per interval│
└────────────────────────────┴──────────────┴────────────┘
Peak GPU Memory: ~700MB (model + features + activations)
Peak RAM: ~300MB (features + formatting)
```

## Error Handling Flow

```
Stage2Analyzer.analyze_interval()
    │
    ├─ Feature extraction fails
    │  └─► Propagate VideoFeatureExtractor exception
    │
    ├─ Interval too short (<14 frames)
    │  └─► Propagate resampling error from run_stage2_interval_xai()
    │
    ├─ PIA model inference fails
    │  └─► Propagate PIAExplainer exception
    │
    ├─ Visualization fails
    │  └─► Continue (visualization is optional)
    │
    └─ Format conversion fails
       └─► Log error and return partial result

All exceptions are logged and propagated to caller (Agent 3)
```

## File Structure

```
E:\capstone\mobile_deepfake_detector\
├── src\
│   ├── xai\
│   │   ├── hybrid_mmms_pia_explainer.py   ← Stage2Analyzer here (lines 928-1233)
│   │   ├── pia_explainer.py                ← Reused for XAI analysis
│   │   ├── pia_visualizer.py               ← Reused for visualization
│   │   ├── video_feature_extractor.py      ← Reused for feature extraction
│   │   └── hybrid_utils.py                 ← Reused for utilities
│   │
│   ├── models\
│   │   └── pia_model.py                    ← PIA model definition
│   │
│   └── utils\
│       └── korean_phoneme_config.py        ← Phoneme vocabulary
│
├── configs\
│   ├── train_pia.yaml                      ← PIA model config
│   └── phoneme_vocab.json                  ← 14 Korean phonemes
│
├── test_stage2_analyzer.py                 ← Test script
├── STAGE2_ANALYZER_IMPLEMENTATION.md       ← Implementation summary
└── STAGE2_ANALYZER_ARCHITECTURE.md         ← This file
```