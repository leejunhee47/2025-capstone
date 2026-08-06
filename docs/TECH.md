# SEO 최적화 블로그 기술 스택

## Frontend

### Core Framework
- **Next.js 14** (App Router)
  - React 기반 SSR/SSG 프레임워크
  - 자동 코드 스플리팅 및 최적화
  - SEO에 필수적인 서버 사이드 렌더링 지원
  - Image, Font 최적화 내장
  - Metadata API로 SEO 메타데이터 관리

### Styling
- **Tailwind CSS**
  - 유틸리티 퍼스트 CSS 프레임워크
  - 빠른 개발 속도
  - 최적화된 번들 사이즈

### Content Management
- **MDX**
  - 마크다운에 React 컴포넌트 임베딩
  - 정적 블로그 콘텐츠 관리
- **Contentlayer** (선택)
  - 타입 안전한 콘텐츠 관리
  - MDX 파일을 데이터로 변환

## SEO 최적화 도구

### SEO Core
- **next-sitemap**
  - 자동 sitemap.xml 생성
  - robots.txt 생성
- **@vercel/og**
  - 동적 OG 이미지 생성
- **next-seo**
  - SEO 메타태그 관리

### Analytics & Monitoring
- **Google Analytics 4**
  - 방문자 추적 및 분석
- **Google Search Console**
  - 검색 성능 모니터링
- **Vercel Analytics** (배포 시)
  - Core Web Vitals 측정

## Backend (선택사항)

### Database
- **PostgreSQL** + **Prisma**
  - 댓글, 조회수, 좋아요 등 동적 데이터
- **Supabase** (대안)
  - BaaS로 빠른 구축
  - PostgreSQL + Auth + Storage 통합

### API
- **Next.js API Routes**
  - 서버리스 API 엔드포인트
  - 댓글, 검색 등 기능 구현

## 배포 & 인프라

### Hosting
- **Vercel** (권장)
  - Next.js 최적화 호스팅
  - 자동 HTTPS, CDN
  - Edge Functions 지원
- **Netlify** (대안)

### Domain & DNS
- **Cloudflare**
  - DNS 관리
  - CDN 및 보안

## 개발 도구

### Package Manager
- **pnpm** 또는 **npm**

### Code Quality
- **TypeScript**
  - 타입 안전성
- **ESLint**
  - 코드 린팅
- **Prettier**
  - 코드 포맷팅

### Version Control
- **Git** + **GitHub**

## 성능 최적화

- **Sharp**: 이미지 최적화 (Next.js 내장)
- **SWC**: 빠른 컴파일러 (Next.js 내장)
- **React Server Components**: 번들 사이즈 감소

## SEO 체크리스트

✅ 서버 사이드 렌더링 (SSR/SSG)
✅ 메타 태그 최적화 (title, description, OG)
✅ Sitemap 및 robots.txt
✅ 구조화된 데이터 (JSON-LD)
✅ Core Web Vitals 최적화
✅ 모바일 반응형 디자인
✅ 빠른 로딩 속도
✅ 시맨틱 HTML
✅ 이미지 alt 태그
✅ 내부 링크 구조
