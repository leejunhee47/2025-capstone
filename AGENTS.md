# Repository Guidelines

## Project Structure & Module Organization
`mobile_deepfake_detector/` is the primary package; keep reusable logic in `src/` (`models/`, `data/`, `utils/`, `xai/`) and keep preprocessing helpers inside `av_module/`. Root `scripts/`, `test_simple_model.py`, and `test_proper_split.py` handle quick orchestration, while `mobile_deepfake_detector/scripts/` covers download, preprocessing, and training. Large artifacts (`dataset_sample/`, `preprocessed_data*/`, `models/`, `mobile_deepfake_detector/outputs/`) stay git ignored and should be referenced through configs.

## Build, Test, and Development Commands
- `python -m venv .venv ; .\.venv\Scripts\activate` - bootstrap a clean Python 3.10+ shell.
- `pip install -r requirements.txt && pip install -r mobile_deepfake_detector/requirements.txt` - install top level plus training dependencies.
- `python mobile_deepfake_detector/scripts/download_datasets.py --dataset av_deepfake1m` - download the canonical corpus (needs `ffmpeg`).
- `python mobile_deepfake_detector/scripts/train_preprocessed.py --config mobile_deepfake_detector/configs/train_teacher.yaml` - run teacher training on cached tensors.
- `python mobile_deepfake_detector/scripts/test_from_urls.py --json test_urls.json` - URL smoke test; fall back to `python quick_test.py` offline.

## Coding Style & Naming Conventions
Follow PEP8 (4 spaces, <=100 characters) and keep modules, functions, and config keys in `snake_case`, reserving PascalCase for models like `MobileMMSBA`. Annotate public APIs with type hints, prefer dataclasses or typed dicts for config payloads, and route logging through `mobile_deepfake_detector/src/utils/logger.py`. Name tensors by modality (`audio_batch`, `lip_mask`) to keep fusion code self explanatory.

## Testing Guidelines
Run `pytest mobile_deepfake_detector/tests` for deterministic unit coverage (phoneme extraction, MFA alignment, MAR checks). Use scenario scripts for end to end sanity: `python mobile_deepfake_detector/test_model.py` (model wiring), `python scripts/check_dataset.py` (metadata), `python test_proper_split.py` (leakage). Wrap GPU only logic with `if torch.cuda.is_available()` and document expected metrics in your PR whenever training or preprocessing changes.

## Commit & Pull Request Guidelines
Favor concise Conventional Commit subjects (`feat:`, `fix:`, `chore:`) as in `2cfc007 feat: Add complete deepfake detection training pipeline`; keep them <=72 characters and explain the why plus data provenance in the body. Every PR should include a scope summary, the exact `python ...` commands you ran, links to updated markdowns in `docs/`, and screenshots or plots from `mobile_deepfake_detector/visualize_*` helpers when behavior shifts. Tag module owners (audio, preprocessing, training) and call out follow ups whenever metrics regress.

## Security & Configuration Tips
Never commit `.env`, dataset licenses, or raw media; keep bulky files under `real_deepfake_dataset/` or `dataset_sample/` and reference them through configs. Share reproduction info with the sanitized `test_urls_example.json`, and store checkpoints in `models/` or `mobile_deepfake_detector/models/` with SHA256 sums captured inside `docs/`. Before long CUDA jobs, dry run on the tiny URL batches in `mobile_deepfake_detector/outputs/url_test/` or temporarily aim configs at `dataset_sample/` to verify credentials, storage, and logging.