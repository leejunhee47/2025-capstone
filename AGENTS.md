# AGENTS.md

## Cursor Cloud specific instructions

### Overview
DeepGuard는 딥페이크 탐지 웹 애플리케이션으로, 3개의 서비스로 구성:

| Service | Path | Port | Build |
|---------|------|------|-------|
| Backend (Spring Boot) | `backend/` | 8080 | `./gradlew bootRun` |
| AI Server (Spring Boot) | `ai/` | 8081 | `./gradlew bootRun` |
| AI Model (Python) | `aimodel/` | subprocess | `python -m src.xai.hybrid_pipeline` |

### Prerequisites
- **Java 17** (Gradle toolchain requires exactly Java 17; `openjdk-17-jdk` must be installed)
- **MySQL 8.0** on `localhost:3306` (database: `deepfake_detection_app_db`, user: `root`, password: `02050205`)
- **FFmpeg** (system package, used for thumbnail extraction)
- **Python 3.x** with `aimodel/requirements.txt` installed (base dependencies)

### MySQL startup caveat
MySQL may fail to start via `systemctl` in this container environment. Start it manually:
```bash
sudo mkdir -p /var/run/mysqld && sudo chown mysql:mysql /var/run/mysqld
sudo mysqld --user=mysql --datadir=/var/lib/mysql &
```
Then create the database if needed:
```bash
sudo mysql -e "CREATE DATABASE IF NOT EXISTS deepfake_detection_app_db;"
```

### Running services
```bash
# Backend (port 8080)
cd /workspace/backend && ./gradlew bootRun

# AI Server (port 8081)
cd /workspace/ai && ./gradlew bootRun
```

### Tests
```bash
# Backend tests
cd /workspace/backend && ./gradlew test

# AI Server tests
cd /workspace/ai && ./gradlew test

# AI Model structure test (no GPU needed)
cd /workspace/aimodel/mobile_deepfake_detector && python3 test_structure.py
```

### Configuration
- `application-dev.properties` files under `backend/` and `ai/` have been adjusted for local paths (`/workspace/...`). Original paths point to `/Users/woo-in/...` and `/home/ec2-user/...` and won't work in cloud VM.
- AI Server's `backend.url.request` is set to `http://localhost:8080/api/v1/detection/` for local development.
- Backend's `ai.url.request` is set to `http://localhost:8081/api/ai/` for local development.

### AI Model limitations
- The Python AI model requires CUDA GPU and model checkpoint files (`.pth`) which are not available in the cloud VM.
- CPU fallback is available (`--device cpu`) but extremely slow and requires the full ML dependency stack.
- Model checkpoints must be downloaded from Google Drive (see `aimodel/mobile_deepfake_detector/README.md`).

### API quick reference
- Sign up: `POST /api/v1/users` with JSON `{username, password, passwordConfirm, name}`
- Login: `POST /api/v1/auth/login` with JSON `{username, password}`
- Upload video: `POST /api/v1/detection/upload` (multipart: file + callbackUrl, requires session)
- AI endpoint: `POST /api/ai/request` (multipart: requestId + file)
