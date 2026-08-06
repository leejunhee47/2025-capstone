"""
3-Way Evaluation: MMMS-BA standalone / PIA standalone / Ensemble

실행 방법:
    cd F:\\capstone\\mobile_deepfake_detector
    conda activate deepfake_fixed
    python ..\\evaluate_3way.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/mobile_deepfake_detector")

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm

from src.data.dataset import MMSBDataset, collate_fn
from src.data.phoneme_dataset import KoreanPhonemeDataset, collate_phoneme_batch
from src.models.teacher import MMMSBA
from src.models.pia_model import PIAModel
from src.utils.config import load_config

# ─── 경로 설정 ───────────────────────────────────────────────────────────────
BASE_DIR        = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mobile_deepfake_detector")
MMMS_CKPT       = os.path.join(BASE_DIR, "models/checkpoints/mmms-ba_fulldata_best.pth")
PIA_CKPT        = os.path.join(BASE_DIR, "models/checkpoints/pia-best.pth")
MMMS_DATA_ROOT  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "preprocessed_mmms-ba")
PIA_DATA_DIR    = "F:/preprocessed_data_pia_optimized"
MMMS_CONFIG     = os.path.join(BASE_DIR, "configs/train_teacher_korean.yaml")

# ─── 앙상블 상수 (result_aggregator.py line 58 그대로) ───────────────────────
STRONG_THRESHOLD = 0.90
W_MMMS, W_PIA    = 0.7, 0.3

# ─── 메트릭 계산 ─────────────────────────────────────────────────────────────
def compute_metrics(preds, labels):
    return {
        "acc":  accuracy_score(labels, preds),
        "prec": precision_score(labels, preds, zero_division=0),
        "rec":  recall_score(labels, preds, zero_division=0),
        "f1":   f1_score(labels, preds, zero_division=0),
    }


# ─── MMMS-BA 모델 로드 ────────────────────────────────────────────────────────
def load_mmms_model(device):
    config       = load_config(MMMS_CONFIG)
    model_config = config.get("model", {})

    model = MMMSBA(
        audio_dim      = config.get("dataset", {}).get("audio", {}).get("n_mfcc", 40),
        visual_dim     = 256,   # stage1_scanner.py 하드코딩 값
        lip_dim        = 128,   # stage1_scanner.py 하드코딩 값
        gru_hidden_dim = model_config.get("gru", {}).get("hidden_size", 300),
        gru_num_layers = model_config.get("gru", {}).get("num_layers", 1),
        gru_dropout    = model_config.get("gru", {}).get("dropout", 0.3),
        dense_hidden_dim = model_config.get("dense", {}).get("hidden_size", 100),
        dense_dropout    = model_config.get("dense", {}).get("dropout", 0.3),
        attention_type   = model_config.get("attention", {}).get("type", "bi_modal"),
        num_classes      = 2,
    ).to(device)

    ckpt = torch.load(MMMS_CKPT, map_location=device)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    print(f"[MMMS-BA] Loaded checkpoint: {MMMS_CKPT}")
    return model


# ─── PIA 모델 로드 ─────────────────────────────────────────────────────────────
def load_pia_model(device):
    model = PIAModel(
        num_phonemes       = 14,
        frames_per_phoneme = 5,
        arcface_dim        = 512,
        geo_dim            = 1,
        embed_dim          = 128,
        num_heads          = 4,
        num_classes        = 2,
    ).to(device)

    ckpt = torch.load(PIA_CKPT, map_location=device)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    print(f"[PIA]     Loaded checkpoint: {PIA_CKPT}")
    return model


# ─── MMMS-BA 추론 ─────────────────────────────────────────────────────────────
def run_mmms_eval(device):
    dataset = MMSBDataset(data_root=MMMS_DATA_ROOT, split="test")
    # test_index.json의 video_id는 순번(e.g.'00271')이고 원본 파일명은 NPZ 내부에 저장됨
    # NPZ 내부 video_id를 읽어 PIA 키와 맞춤 (shuffle=False 유지 필수)
    video_ids_ordered = []
    for s in dataset.samples:
        npz_path = os.path.join(MMMS_DATA_ROOT, s["npz_path"])
        npz = np.load(npz_path, allow_pickle=True)
        vid = str(npz["video_id"]) if "video_id" in npz else s["video_id"]
        video_ids_ordered.append(vid.replace(".mp4", ""))

    loader = DataLoader(
        dataset, batch_size=8, shuffle=False,   # shuffle=False 필수
        collate_fn=collate_fn, num_workers=0
    )

    model = load_mmms_model(device)

    all_probs, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="MMMS-BA eval"):
            if batch is None:
                continue
            audio       = batch["audio"].to(device)
            frames      = batch["frames"].to(device)
            lip         = batch["lip"].to(device)
            audio_mask  = batch["audio_mask"].to(device)
            frames_mask = batch["frames_mask"].to(device)

            logits = model(audio, frames, lip, audio_mask, frames_mask)
            probs  = torch.softmax(logits, dim=1)
            all_probs.extend(probs[:, 1].cpu().numpy())
            all_labels.extend(batch["label"].numpy())

    results = {
        vid: (prob, lbl)
        for vid, prob, lbl in zip(video_ids_ordered, all_probs, all_labels)
    }
    print(f"[MMMS-BA] Evaluated {len(results)} videos")
    return results


# ─── PIA 추론 ─────────────────────────────────────────────────────────────────
def run_pia_eval(device):
    dataset = KoreanPhonemeDataset(data_dir=PIA_DATA_DIR, split="test")
    loader  = DataLoader(
        dataset, batch_size=4, shuffle=False,   # batch_size=4: VRAM 절약
        collate_fn=collate_phoneme_batch, num_workers=0
    )

    model = load_pia_model(device)

    pia_results = {}
    with torch.no_grad():
        for batch in tqdm(loader, desc="PIA eval"):
            geoms = batch["geometry"].to(device)
            imgs  = batch["images"].to(device)
            arcs  = batch["arcface"].to(device)
            mask  = batch["mask"].to(device)

            logits, _ = model(geoms, imgs, arcs, mask)
            probs = torch.softmax(logits, dim=1)

            for vid, prob, lbl in zip(
                batch["video_ids"],
                probs[:, 1].cpu().numpy(),
                batch["label"].numpy()
            ):
                pia_results[vid.replace(".mp4", "")] = (prob, lbl)

    print(f"[PIA]     Evaluated {len(pia_results)} videos")
    return pia_results


# ─── 앙상블 + 비교표 출력 ──────────────────────────────────────────────────────
def run_ensemble_and_report(mmms_results, pia_results):
    # 교집합만 사용
    common_ids = sorted(set(mmms_results.keys()) & set(pia_results.keys()))
    mmms_only  = len(mmms_results) - len(common_ids)
    pia_only   = len(pia_results)  - len(common_ids)

    print(f"\nMatched: {len(common_ids)} videos "
          f"(MMMS-BA only: {mmms_only}, PIA only: {pia_only})")

    mmms_probs, pia_probs, ensemble_probs, labels = [], [], [], []

    for vid in common_ids:
        m_prob, lbl = mmms_results[vid]
        p_prob, _   = pia_results[vid]

        # 앙상블 (result_aggregator.py STRONG_THRESHOLD=0.90, W=0.7/0.3)
        if m_prob > STRONG_THRESHOLD:
            e_prob = m_prob
        elif p_prob > STRONG_THRESHOLD:
            e_prob = p_prob
        else:
            e_prob = W_MMMS * m_prob + W_PIA * p_prob

        mmms_probs.append(m_prob)
        pia_probs.append(p_prob)
        ensemble_probs.append(e_prob)
        labels.append(lbl)

    labels = np.array(labels)

    # 이진 판정 (threshold=0.5 명시)
    mmms_preds     = (np.array(mmms_probs) > 0.5).astype(int)
    pia_preds      = (np.array(pia_probs) > 0.5).astype(int)
    ensemble_preds = (np.array(ensemble_probs) > 0.5).astype(int)

    results = {
        "MMMS-BA":  compute_metrics(mmms_preds, labels),
        "PIA":      compute_metrics(pia_preds, labels),
        "Ensemble": compute_metrics(ensemble_preds, labels),
    }

    print(f"\n{'='*52}")
    print(f"  3-Way Evaluation  (N={len(common_ids)} videos)")
    print(f"{'='*52}")
    print(f"{'Model':<12} {'ACC':>7} {'Prec':>7} {'Recall':>7} {'F1':>7}")
    print(f"{'-'*52}")
    for name, m in results.items():
        print(f"{name:<12} {m['acc']:>6.1%} {m['prec']:>6.1%} {m['rec']:>6.1%} {m['f1']:>6.1%}")
    print(f"{'='*52}")


# ─── 메인 ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    mmms_results = run_mmms_eval(device)
    pia_results  = run_pia_eval(device)
    run_ensemble_and_report(mmms_results, pia_results)
