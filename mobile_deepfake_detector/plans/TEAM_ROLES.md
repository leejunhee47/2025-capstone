# 팀 역할 분담 계획 (3명)

**프로젝트**: 한국어 쇼츠 딥페이크 탐지 모바일 앱
**기간**: 2개월 (8주)
**팀원**: 3명

---

## 1. 역할 분담 전략

### 전략 A: 기능별 분담 (추천 ⭐)

```
팀원 1 (AI/ML Lead - 당신):
├─ 딥페이크 탐지 모델 개발
├─ Track 2 아키텍처 구현
├─ 모델 학습 및 최적화
└─ 성능 평가 및 논문 작성

팀원 2 (Backend/Server):
├─ Flask/FastAPI 서버 개발
├─ 전처리 파이프라인 (Wav2Vec2, MediaPipe)
├─ API 설계 및 구현
└─ 데이터베이스 및 캐싱

팀원 3 (Frontend/Mobile):
├─ 모바일 앱 개발 (Flutter/React Native)
├─ UI/UX 디자인
├─ 결과 시각화 (차트, 타임라인)
└─ 앱 배포 (Google Play/App Store)
```

**장점**:
- 명확한 책임 분리
- 병렬 작업 가능
- 각자 전문성 발휘

**단점**:
- 통합 시 마찰 가능
- 한 사람이 막히면 전체 지연

---

### 전략 B: 단계별 분담 (안정적)

```
Phase 1: 데이터 준비 (1주) - 전원 협업
├─ 팀원 1: 데이터셋 다운로드 및 분석
├─ 팀원 2: 전처리 파이프라인 구축
└─ 팀원 3: 데이터 증강 및 검증

Phase 2: 모델 개발 (3주)
├─ 팀원 1: MMMSBA Track 2 구현 (메인)
├─ 팀원 2: 서버 인프라 구축
└─ 팀원 3: 기본 UI 프로토타입

Phase 3: 통합 및 테스트 (2주)
├─ 팀원 1: 모델 최적화 및 테스트
├─ 팀원 2: API 통합 및 부하 테스트
└─ 팀원 3: 앱 완성 및 사용자 테스트

Phase 4: 배포 및 문서화 (2주)
├─ 팀원 1: 논문/보고서 작성
├─ 팀원 2: 서버 배포 (AWS/GCP)
└─ 팀원 3: 앱 스토어 배포
```

**장점**:
- 단계마다 검증 가능
- 리스크 관리 용이

**단점**:
- 병렬 작업 부족
- 일정 지연 위험

---

### 전략 C: 하이브리드 (최적화) ⭐⭐

```
Week 1-2: 기반 구축 (전원 협업)
├─ 팀원 1: Track 1 모델 구현 (빠른 프로토타입)
├─ 팀원 2: 전처리 파이프라인 + 간단한 Flask API
└─ 팀원 3: 기본 UI (업로드 + 결과 표시)

Week 3-4: 병렬 개발
├─ 팀원 1: Track 2 Audio Branch (Wav2Vec2)
├─ 팀원 2: Track 2 Visual Branch (MediaPipe)
└─ 팀원 3: Track 2 Lip Branch (Viseme Classifier)

Week 5-6: 통합 및 고도화
├─ 팀원 1: Bi-Modal Attention 통합 + 학습
├─ 팀원 2: 서버 최적화 (배치 처리, 캐싱)
└─ 팀원 3: 앱 고도화 (결과 해석, 타임라인)

Week 7-8: 완성 및 배포
├─ 팀원 1: 성능 평가 + 논문 작성
├─ 팀원 2: 서버 배포 + 모니터링
└─ 팀원 3: 앱 배포 + 시연 준비
```

**장점**:
- 초반 협업 → 빠른 프로토타입
- 중반 병렬 → 효율적 개발
- 후반 통합 → 안정적 완성

---

## 2. 상세 역할 정의

### 👨‍💻 팀원 1: AI/ML Lead (당신)

#### 주요 책임
- 딥페이크 탐지 모델 개발
- Track 2 아키텍처 설계 및 구현
- 모델 학습 및 하이퍼파라미터 튜닝
- 성능 평가 (Accuracy, F1, AUC)

#### 구체적 작업
```
Week 1-2:
- Track 1 MMMSBA 구현 완료 ✅ (이미 완료)
- 97.71% 정확도 달성 ✅
- Track 2 설계 문서 작성 ✅

Week 3-4:
- KoreanAudioBranch_Track2 구현
  - Wav2Vec2-Korean 통합
  - Phoneme Embedding
  - Prosody Feature Fusion
- 테스트: 음소 추출 정확도 검증

Week 5-6:
- MMMSBA_Korean_Track2 통합
  - Bi-Modal Attention 연결
  - End-to-end 학습
  - Korean Deepfake Dataset 학습
- 목표: 88-92% 정확도

Week 7-8:
- Ablation Study (각 모달의 기여도)
- Test 세트 최종 평가
- 논문/보고서 작성
- 발표 자료 준비
```

#### 필요 스킬
- PyTorch (필수)
- Transformers (Wav2Vec2)
- Python
- Git

#### 결과물
- `src/models/mmmsba_korean_track2.py`
- `models/checkpoints/track2_best.pth`
- `outputs/korean_track2/evaluation_report.json`
- 논문 초안 (LaTeX/Word)

---

### 🖥️ 팀원 2: Backend/Server Engineer

#### 주요 책임
- 전처리 파이프라인 구축
- 서버 API 개발
- 데이터베이스 및 캐싱
- 서버 배포 및 운영

#### 구체적 작업
```
Week 1-2:
- 전처리 파이프라인 최적화
  - preprocess_parallel.py 개선
  - Multiprocessing 최적화
  - 체크포인트 저장/복구
- Flask/FastAPI 기본 서버 구축
  - POST /api/detect (비디오 업로드)
  - GET /api/result/{id} (결과 조회)

Week 3-4:
- Track 2 전처리 통합
  - Wav2Vec2-Korean API
  - MediaPipe Face Mesh
  - Parselmouth Prosody
- Redis 캐싱 구현
  - 동일 영상 재분석 방지
  - 특징 벡터 캐싱

Week 5-6:
- 배치 처리 구현
  - Celery 비동기 작업 큐
  - 100개 영상 동시 처리
- PostgreSQL/MongoDB 통합
  - 분석 결과 저장
  - 사용자 히스토리

Week 7-8:
- AWS/GCP 배포
  - Docker 컨테이너화
  - Kubernetes 오케스트레이션
  - Load Balancer 설정
- 모니터링 (Prometheus + Grafana)
```

#### 필요 스킬
- Flask/FastAPI (필수)
- Docker/Kubernetes
- Redis/PostgreSQL
- AWS/GCP
- Git

#### 결과물
- `server/app.py` (Flask API)
- `server/preprocessing/` (전처리 모듈)
- `docker-compose.yml`
- `k8s/deployment.yaml`
- API 문서 (Swagger)

---

### 📱 팀원 3: Frontend/Mobile Developer

#### 주요 책임
- 모바일 앱 UI/UX
- 결과 시각화
- 앱 배포
- 사용자 테스트

#### 구체적 작업
```
Week 1-2:
- Flutter/React Native 프로젝트 초기화
- 기본 UI 구현
  - 홈 화면
  - 비디오 업로드 (카메라/갤러리)
  - 로딩 화면
  - 결과 화면 (Real/Fake)

Week 3-4:
- 서버 API 연동
  - HTTP 클라이언트 구현
  - 파일 업로드 (Multipart)
  - 결과 polling
- 에러 처리
  - 네트워크 오류
  - 타임아웃
  - 재시도 로직

Week 5-6:
- 고급 기능 구현
  - 결과 해석 화면
    - "t=3.2초, [ㅏ] 발음인데 입 닫힘"
    - 타임라인 시각화
    - 립싱크 불일치 그래프
  - 히스토리 화면
  - 설정 화면

Week 7-8:
- 앱 스토어 배포
  - Google Play Console 등록
  - App Store Connect 등록
  - 스크린샷 및 설명 작성
- 베타 테스트
  - TestFlight (iOS)
  - Google Play Beta (Android)
  - 사용자 피드백 수집
```

#### 필요 스킬
- Flutter/React Native (필수)
- Dart/JavaScript
- REST API 연동
- UI/UX 디자인
- Git

#### 결과물
- `mobile_app/` (Flutter/RN 프로젝트)
- `mobile_app/lib/screens/` (화면 구현)
- `mobile_app/lib/services/api_service.dart` (API 클라이언트)
- Google Play/App Store 링크
- 사용자 매뉴얼

---

## 3. 협업 도구 및 규칙

### Git 브랜치 전략

```
main (배포 가능 버전)
├─ develop (개발 통합)
│  ├─ feature/track2-audio (팀원 1)
│  ├─ feature/server-api (팀원 2)
│  └─ feature/mobile-ui (팀원 3)
└─ release/v1.0 (릴리즈 준비)
```

**규칙**:
- 각자 feature 브랜치에서 작업
- develop에 merge 전 코드 리뷰 필수
- main은 팀 리더만 merge

---

### 커뮤니케이션

#### 일일 스탠드업 (15분)
```
매일 오전 10시 (Discord/Slack)
- 어제 한 일
- 오늘 할 일
- 블로커(막힌 부분)
```

#### 주간 회의 (1시간)
```
매주 월요일 오후 2시
- 지난주 리뷰
- 이번주 계획
- 데모 (완성된 기능 시연)
```

#### 이슈 트래킹
```
GitHub Issues:
- Bug: 버그 수정
- Feature: 새 기능 구현
- Docs: 문서 작성
- Question: 질문/논의
```

---

### 코드 리뷰 규칙

```python
# Pull Request 템플릿

## 변경 사항
- [ ] Track 2 Audio Branch 구현
- [ ] Wav2Vec2 통합
- [ ] 테스트 코드 작성

## 테스트 결과
- Unit Test: 10/10 passed
- Integration Test: 5/5 passed

## 스크린샷 (있으면)
![결과 화면](screenshot.png)

## 체크리스트
- [ ] 코드 스타일 준수 (black, flake8)
- [ ] 문서 업데이트
- [ ] 테스트 통과
```

**리뷰 기준**:
- 24시간 내 리뷰 완료
- 2명 이상 Approve 필요
- 테스트 통과 필수

---

## 4. 일정표 (8주)

### Week 1-2: 기반 구축

| 팀원 | 월 | 화 | 수 | 목 | 금 |
|------|---|---|---|---|---|
| **팀원 1** | Track 1 검증 | Track 2 설계 | Audio Branch 설계 | 음소 추출 구현 | 테스트 |
| **팀원 2** | 전처리 최적화 | Flask 서버 구축 | API 설계 | 파일 업로드 API | 통합 테스트 |
| **팀원 3** | Flutter 초기화 | 홈 화면 UI | 업로드 화면 | 결과 화면 | 통합 테스트 |

**마일스톤**: Track 1 + 기본 서버 + 기본 앱 통합 완료

---

### Week 3-4: 병렬 개발

| 팀원 | 월 | 화 | 수 | 목 | 금 |
|------|---|---|---|---|---|
| **팀원 1** | Wav2Vec2 통합 | Phoneme Embedding | Prosody Fusion | Audio Branch 완성 | 테스트 |
| **팀원 2** | MediaPipe 통합 | Visual Feature | Redis 캐싱 | 배치 처리 | 통합 테스트 |
| **팀원 3** | Viseme UI | 타임라인 UI | API 연동 | 에러 처리 | 통합 테스트 |

**마일스톤**: Track 2 각 Branch 완성

---

### Week 5-6: 통합 및 최적화

| 팀원 | 월 | 화 | 수 | 목 | 금 |
|------|---|---|---|---|---|
| **팀원 1** | Bi-Modal Attention | 통합 학습 | 하이퍼파라미터 튜닝 | 정확도 평가 | Ablation Study |
| **팀원 2** | DB 통합 | 성능 최적화 | 부하 테스트 | Docker 컨테이너 | K8s 준비 |
| **팀원 3** | 결과 해석 UI | 히스토리 UI | 설정 UI | 사용자 테스트 | 피드백 반영 |

**마일스톤**: End-to-end 통합 완료, 88-92% 정확도 달성

---

### Week 7-8: 배포 및 마무리

| 팀원 | 월 | 화 | 수 | 목 | 금 |
|------|---|---|---|---|---|
| **팀원 1** | Test 평가 | 논문 초안 | 논문 완성 | 발표 준비 | 발표 리허설 |
| **팀원 2** | AWS 배포 | 모니터링 설정 | 부하 테스트 | 문서 작성 | 최종 점검 |
| **팀원 3** | 앱 스토어 등록 | 베타 테스트 | 버그 수정 | 매뉴얼 작성 | 최종 점검 |

**마일스톤**: 논문, 서버, 앱 모두 배포 완료

---

## 5. 리스크 관리

### 예상 리스크 및 대응

| 리스크 | 확률 | 영향 | 대응 방안 |
|-------|------|------|---------|
| **팀원 1이 Track 2 구현 실패** | 중 | 높음 | Track 1으로 폴백 (97.71% 정확도) |
| **서버 구축 지연** | 중 | 중 | 로컬 테스트 서버로 시연 |
| **앱 배포 승인 지연** | 높음 | 낮음 | APK 직접 배포 (Google Play 우회) |
| **데이터셋 부족** | 낮음 | 높음 | Data Augmentation 강화 |
| **GPU 자원 부족** | 중 | 중 | Google Colab Pro / AWS 무료 크레딧 |

---

### 백업 플랜

```
Plan A: Track 2 (88-92% 정확도)
├─ Wav2Vec2-Korean
├─ MediaPipe
└─ DTW Lip-sync

Plan B: Track 1 Enhanced (85-88% 정확도)
├─ MFCC + Data Augmentation
├─ Ensemble (3개 모델)
└─ Weighted Voting

Plan C: Track 1 Baseline (82-86% 정확도)
├─ 현재 구현 (97.71% validation) ✅
└─ Test 세트 평가
```

**결정 시점**: Week 5 (Track 2 통합 후)

---

## 6. 최종 산출물

### 팀원 1 (AI/ML)
```
✅ MMMSBA_Korean_Track2 모델
✅ models/checkpoints/track2_best.pth
✅ 학술 논문 (LaTeX, 8-10 페이지)
✅ 성능 평가 리포트 (JSON + PDF)
✅ 발표 자료 (PPT)
```

### 팀원 2 (Backend)
```
✅ Flask/FastAPI 서버 (Docker)
✅ 전처리 파이프라인 (parallel)
✅ PostgreSQL 데이터베이스
✅ AWS/GCP 배포 (URL)
✅ API 문서 (Swagger)
```

### 팀원 3 (Mobile)
```
✅ Flutter/React Native 앱
✅ Google Play 등록 (링크)
✅ App Store 등록 (링크)
✅ 사용자 매뉴얼 (PDF)
✅ 시연 영상 (YouTube)
```

---

## 7. 평가 기준

### 교수님 평가 기준 (예상)

| 항목 | 배점 | 평가 요소 |
|------|------|---------|
| **기술적 완성도** | 40% | 모델 정확도, 서버 안정성, 앱 완성도 |
| **창의성** | 20% | 한국어 특화, 립싱크 검증 |
| **문서화** | 20% | 논문, 보고서, 코드 주석 |
| **발표** | 20% | 시연, 질의응답 |

### 팀 내부 평가 (동료 평가)

```
각 팀원이 다른 팀원 평가:
- 기여도 (30%)
- 협업 능력 (30%)
- 코드 품질 (20%)
- 커뮤니케이션 (20%)
```

---

## 8. 추천: 하이브리드 전략 (전략 C)

### 이유

1. **초반 협업 (Week 1-2)**:
   - Track 1 프로토타입으로 빠른 검증
   - 전원이 시스템 이해
   - 리스크 조기 발견

2. **중반 병렬 (Week 3-4)**:
   - 각자 전문 영역 집중
   - 효율적 개발
   - 마일스톤 명확

3. **후반 통합 (Week 5-8)**:
   - End-to-end 통합
   - 안정적 완성
   - 여유 있는 배포

---

## 9. 첫 미팅 체크리스트

```
□ 역할 분담 합의
□ 개발 환경 통일 (Python 3.8, Flutter 3.x)
□ Git 저장소 생성 및 권한 설정
□ 커뮤니케이션 채널 (Discord/Slack)
□ 일정 공유 (Google Calendar)
□ 첫 주 목표 설정
□ 다음 미팅 일정 (주 2회)
```

---

## 10. 성공을 위한 팁

### DO ✅
- 매일 코드 커밋 (작은 변경이라도)
- 막히면 바로 공유 (하루 이상 혼자 고민 금지)
- 코드 리뷰 성실히 (24시간 내 리뷰)
- 마일스톤마다 데모 (성취감 + 피드백)

### DON'T ❌
- 대규모 변경 후 한 번에 커밋 (충돌 위험)
- 기능 추가 욕심 (Scope Creep)
- 문서화 미루기 (마지막에 몰아서 작성 금지)
- 테스트 생략 (나중에 버그 폭탄)

---

**작성일**: 2025-10-17
**버전**: 1.0
**다음 업데이트**: 첫 미팅 후
