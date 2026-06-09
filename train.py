"""
train.py — End-to-end Training Pipeline
Multimodal Customer Churn Predictor

Pipeline:
  1. Generate synthetic support tickets from Telco CSV
  2. Fine-tune DistilBERT on tickets
  3. Extract BERT embeddings for all customers
  4. Fit + train TabularEncoder on structured features
  5. Train CrossAttentionFusion model
  6. Evaluate: accuracy, precision, recall, F1, AUC-ROC
  7. Compute SHAP values for explainability
  8. Save predictions + plots

Usage:
    python train.py

BUDT 751 · Maryland Smith School of Business
"""

import os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve,
)
import shap

# ── Local imports ─────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    TELCO_CSV, TICKETS_CSV, PROCESSED_CSV, PREDICTIONS_CSV,
    PLOTS_DIR, MODEL_SAVE_DIR, BERT_MODEL_DIR, FUSION_MODEL,
    CATEGORICAL_COLS, NUMERICAL_COLS, TARGET_COL, ID_COL,
    RANDOM_SEED, TEST_SIZE, VAL_SIZE,
    BERT_EMBED_DIM, TABULAR_EMBED_DIM,
)
from data.generate_tickets import preprocess_telco, generate_tickets
from models.bert_encoder    import train_bert, extract_bert_embeddings
from models.tabular_encoder import (
    build_tabular_encoder, fit_encoders, encode_customers, to_tensors
)
from models.fusion_model    import (
    CrossAttentionFusion, train_fusion, load_fusion_model, predict_proba
)

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Load & Preprocess
# ─────────────────────────────────────────────────────────────────────────────
def step1_load_data() -> pd.DataFrame:
    print("\n" + "═" * 60)
    print("  STEP 1 — Load & Preprocess Telco Data")
    print("═" * 60)

    if not os.path.exists(TELCO_CSV):
        print(f"\n[ERROR] telco_churn.csv not found at:\n  {TELCO_CSV}")
        print("\nDownload it from Kaggle:")
        print("  https://www.kaggle.com/datasets/blastchar/telco-customer-churn")
        print("  Save as: data/raw/telco_churn.csv\n")
        sys.exit(1)

    raw = pd.read_csv(TELCO_CSV)
    df  = preprocess_telco(raw)
    os.makedirs(os.path.dirname(PROCESSED_CSV), exist_ok=True)
    df.to_csv(PROCESSED_CSV, index=False)

    print(f"  Customers  : {len(df):,}")
    print(f"  Churners   : {df[TARGET_COL].sum():,}  ({df[TARGET_COL].mean()*100:.1f}%)")
    print(f"  Features   : {len(CATEGORICAL_COLS)} categorical + {len(NUMERICAL_COLS)} numerical")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Generate Tickets
# ─────────────────────────────────────────────────────────────────────────────
def step2_generate_tickets(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "═" * 60)
    print("  STEP 2 — Generate Synthetic Support Tickets")
    print("═" * 60)

    if os.path.exists(TICKETS_CSV):
        print(f"  Tickets already exist → {TICKETS_CSV}")
        tickets = pd.read_csv(TICKETS_CSV)
    else:
        tickets = generate_tickets(df, tickets_per_customer=2)
        tickets.to_csv(TICKETS_CSV, index=False)
        print(f"  Generated {len(tickets):,} tickets")

    print(f"  Ticket CSV → {TICKETS_CSV}")
    return tickets


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Fine-tune BERT
# ─────────────────────────────────────────────────────────────────────────────
def step3_finetune_bert():
    print("\n" + "═" * 60)
    print("  STEP 3 — Fine-tune DistilBERT on Support Tickets")
    print("═" * 60)

    bert_ckpt = os.path.join(BERT_MODEL_DIR, "bert_churn_encoder.pt")
    if os.path.exists(bert_ckpt):
        print(f"  BERT already fine-tuned → {bert_ckpt}")
        return

    train_bert(tickets_csv=TICKETS_CSV, save_dir=BERT_MODEL_DIR)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Extract BERT Embeddings
# ─────────────────────────────────────────────────────────────────────────────
def step4_extract_bert_embeddings(df: pd.DataFrame,
                                   tickets: pd.DataFrame) -> np.ndarray:
    print("\n" + "═" * 60)
    print("  STEP 4 — Extract BERT Sentiment Embeddings")
    print("═" * 60)

    # Aggregate: one ticket text per customer (concatenate all their tickets)
    agg = (
        tickets.groupby("customerID")["ticket_text"]
        .apply(lambda x: " ".join(x))
        .reset_index()
    )
    merged = df[[ID_COL]].merge(agg, on=ID_COL, how="left")
    merged["ticket_text"] = merged["ticket_text"].fillna(
        "No support tickets recorded."
    )

    texts  = merged["ticket_text"].tolist()
    print(f"  Extracting embeddings for {len(texts):,} customers ...")
    embs   = extract_bert_embeddings(texts, model_dir=BERT_MODEL_DIR)
    print(f"  BERT embeddings shape: {embs.shape}")
    return embs, merged["ticket_text"].tolist()


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Tabular Encoder
# ─────────────────────────────────────────────────────────────────────────────
def step5_tabular_encoder(df: pd.DataFrame):
    print("\n" + "═" * 60)
    print("  STEP 5 — Fit Tabular Encoder")
    print("═" * 60)

    tab_model, label_encoders, scaler = build_tabular_encoder(df)
    cat_np, num_np = encode_customers(df, label_encoders, scaler)
    print(f"  Categorical matrix : {cat_np.shape}")
    print(f"  Numerical matrix   : {num_np.shape}")
    return tab_model, label_encoders, scaler, cat_np, num_np


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Train Fusion Model
# ─────────────────────────────────────────────────────────────────────────────
def step6_train_fusion(bert_embs: np.ndarray,
                       tab_cat:   np.ndarray,
                       tab_num:   np.ndarray,
                       labels:    np.ndarray,
                       tab_model: nn.Module) -> CrossAttentionFusion:
    print("\n" + "═" * 60)
    print("  STEP 6 — Train Cross-Attention Fusion Model")
    print("═" * 60)

    if os.path.exists(FUSION_MODEL):
        print(f"  Fusion model already trained → {FUSION_MODEL}")
        return load_fusion_model(FUSION_MODEL)

    model = train_fusion(
        bert_embs  = bert_embs,
        tab_cat    = tab_cat,
        tab_num    = tab_num,
        labels     = labels,
        tab_model  = tab_model,
        val_split  = VAL_SIZE,
    )
    return model


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — Evaluate
# ─────────────────────────────────────────────────────────────────────────────
def step7_evaluate(fusion_model:  CrossAttentionFusion,
                   tab_model:     nn.Module,
                   bert_embs:     np.ndarray,
                   tab_cat:       np.ndarray,
                   tab_num:       np.ndarray,
                   labels:        np.ndarray,
                   df:            pd.DataFrame):
    print("\n" + "═" * 60)
    print("  STEP 7 — Evaluate on Test Set")
    print("═" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tab_model.eval().to(device)
    fusion_model.eval().to(device)

    # Get tabular embeddings
    with torch.no_grad():
        tab_embs = tab_model(
            torch.tensor(tab_cat, dtype=torch.long).to(device),
            torch.tensor(tab_num, dtype=torch.float32).to(device),
        ).cpu().numpy()

    # Train/test split (same seed as training)
    idx       = np.arange(len(labels))
    _, te_idx = train_test_split(idx, test_size=TEST_SIZE, random_state=RANDOM_SEED,
                                 stratify=labels)

    te_bert = bert_embs[te_idx]
    te_tab  = tab_embs[te_idx]
    te_y    = labels[te_idx]

    probs = predict_proba(fusion_model, te_bert, te_tab)
    preds = (probs >= 0.5).astype(int)

    acc  = accuracy_score(te_y, preds)
    prec = precision_score(te_y, preds, zero_division=0)
    rec  = recall_score(te_y, preds, zero_division=0)
    f1   = f1_score(te_y, preds, zero_division=0)
    auc  = roc_auc_score(te_y, probs)

    print(f"\n  ┌─────────────────────────────┐")
    print(f"  │  TEST SET RESULTS           │")
    print(f"  ├─────────────────────────────┤")
    print(f"  │  Accuracy  : {acc*100:6.2f}%        │")
    print(f"  │  Precision : {prec*100:6.2f}%        │")
    print(f"  │  Recall    : {rec*100:6.2f}%        │")
    print(f"  │  F1 Score  : {f1*100:6.2f}%        │")
    print(f"  │  AUC-ROC   : {auc:.4f}          │")
    print(f"  └─────────────────────────────┘")

    # ── Confusion Matrix ───────────────────────────────────────────────────────
    cm = confusion_matrix(te_y, preds)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Retained", "Churned"],
                yticklabels=["Retained", "Churned"], ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    # ── ROC Curve ─────────────────────────────────────────────────────────────
    fpr, tpr, _ = roc_curve(te_y, probs)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="#6366f1", lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0,1],[0,1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "roc_curve.png"), dpi=150)
    plt.close()

    print(f"\n  Plots saved → {PLOTS_DIR}")
    return probs, tab_embs, {
        "accuracy": acc, "precision": prec,
        "recall": rec, "f1": f1, "auc": auc
    }


# ─────────────────────────────────────────────────────────────────────────────
# STEP 8 — SHAP Explainability
# ─────────────────────────────────────────────────────────────────────────────
def step8_shap(fusion_model: CrossAttentionFusion,
               bert_embs:    np.ndarray,
               tab_embs:     np.ndarray,
               feature_names: list[str]):
    print("\n" + "═" * 60)
    print("  STEP 8 — SHAP Feature Importance")
    print("═" * 60)

    device = next(fusion_model.parameters()).device

    def model_fn(X):
        """SHAP-compatible wrapper: X is concatenated [bert | tab] embeddings."""
        X_t = torch.tensor(X, dtype=torch.float32).to(device)
        b   = X_t[:, :BERT_EMBED_DIM]
        t   = X_t[:, BERT_EMBED_DIM:]
        with torch.no_grad():
            logit, _ = fusion_model(b, t)
        return torch.sigmoid(logit).cpu().numpy()

    # Concatenate for SHAP
    X_combined = np.hstack([bert_embs, tab_embs])

    # Use a small background sample
    bg_size    = min(100, len(X_combined))
    background = shap.sample(X_combined, bg_size, random_state=RANDOM_SEED)
    explainer  = shap.KernelExplainer(model_fn, background)

    sample_size = min(200, len(X_combined))
    sample_idx  = np.random.choice(len(X_combined), sample_size, replace=False)
    shap_values = explainer.shap_values(X_combined[sample_idx], nsamples=50)

    # Save SHAP values
    from config import SHAP_VALUES
    np.save(SHAP_VALUES, shap_values)

    # Feature importance bar chart (top 20 fused dims + human-readable names)
    mean_abs = np.abs(shap_values).mean(axis=0)
    n_show   = min(20, len(mean_abs))
    top_idx  = np.argsort(mean_abs)[::-1][:n_show]
    top_vals = mean_abs[top_idx]
    top_names = [feature_names[i] if i < len(feature_names) else f"dim_{i}"
                 for i in top_idx]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors  = ["#6366f1" if v > np.median(top_vals) else "#94a3b8" for v in top_vals]
    ax.barh(range(n_show), top_vals[::-1], color=colors[::-1])
    ax.set_yticks(range(n_show))
    ax.set_yticklabels(top_names[::-1], fontsize=9)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Top Feature Importance (SHAP)")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "shap_importance.png"), dpi=150)
    plt.close()

    print(f"  SHAP values saved → {SHAP_VALUES}")
    print(f"  Feature importance plot → {PLOTS_DIR}/shap_importance.png")
    return shap_values


# ─────────────────────────────────────────────────────────────────────────────
# STEP 9 — Save Full Predictions
# ─────────────────────────────────────────────────────────────────────────────
def step9_save_predictions(df: pd.DataFrame,
                            probs: np.ndarray,
                            ticket_texts: list[str]):
    print("\n" + "═" * 60)
    print("  STEP 9 — Save Predictions")
    print("═" * 60)

    from models.llama_explainer import get_risk_tier
    from models.bert_encoder    import get_ticket_sentiment_score

    tiers   = [get_risk_tier(p)[0] for p in probs]
    emojis  = [get_risk_tier(p)[1] for p in probs]

    # Sentiment scores from BERT
    print("  Computing sentiment scores ...")
    try:
        sentiments = get_ticket_sentiment_score(ticket_texts, BERT_MODEL_DIR)
    except Exception:
        sentiments = probs  # Fallback to churn prob as proxy

    out = df[[ID_COL] + CATEGORICAL_COLS + NUMERICAL_COLS + [TARGET_COL]].copy()
    out["churn_probability"] = np.round(probs, 4)
    out["risk_tier"]         = tiers
    out["risk_emoji"]        = emojis
    out["sentiment_score"]   = np.round(sentiments, 4)
    out["ticket_text"]       = ticket_texts

    out.to_csv(PREDICTIONS_CSV, index=False)
    print(f"  Predictions saved → {PREDICTIONS_CSV}")
    print(f"  Total customers  : {len(out):,}")
    print(f"  High risk 🔴     : {(out['risk_tier']=='High').sum():,}")
    print(f"  Medium risk 🟡   : {(out['risk_tier']=='Medium').sum():,}")
    print(f"  Low risk 🟢      : {(out['risk_tier']=='Low').sum():,}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    print("\n" + "█" * 60)
    print("  MULTIMODAL CHURN PREDICTOR — TRAINING PIPELINE")
    print("  BUDT 751 · Maryland Smith School of Business")
    print("█" * 60)

    # 1. Data
    df = step1_load_data()

    # 2. Tickets
    tickets = step2_generate_tickets(df)

    # 3. BERT fine-tune
    step3_finetune_bert()

    # 4. BERT embeddings
    bert_embs, ticket_texts = step4_extract_bert_embeddings(df, tickets)

    # 5. Tabular encoder
    tab_model, label_encoders, scaler, cat_np, num_np = step5_tabular_encoder(df)

    # 6. Fusion model
    labels      = df[TARGET_COL].values
    fusion_model = step6_train_fusion(bert_embs, cat_np, num_np, labels, tab_model)

    # 7. Evaluate
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tab_model.eval().to(device)
    with torch.no_grad():
        tab_embs = tab_model(
            torch.tensor(cat_np, dtype=torch.long).to(device),
            torch.tensor(num_np, dtype=torch.float32).to(device),
        ).cpu().numpy()

    all_probs = predict_proba(fusion_model.to(device), bert_embs, tab_embs)
    _, _, metrics = step7_evaluate(
        fusion_model, tab_model, bert_embs, cat_np, num_np, labels, df
    )

    # 8. SHAP
    bert_feat_names = [f"bert_dim_{i}" for i in range(BERT_EMBED_DIM)]
    tab_feat_names  = CATEGORICAL_COLS + NUMERICAL_COLS
    all_feat_names  = bert_feat_names + tab_feat_names
    step8_shap(fusion_model, bert_embs, tab_embs, all_feat_names)

    # 9. Save predictions
    step9_save_predictions(df, all_probs, ticket_texts)

    elapsed = time.time() - t0
    print("\n" + "█" * 60)
    print(f"  TRAINING COMPLETE  ({elapsed/60:.1f} min)")
    print(f"  AUC-ROC : {metrics['auc']:.4f}")
    print(f"  F1 Score: {metrics['f1']*100:.1f}%")
    print("\n  Next: streamlit run app/main.py")
    print("█" * 60 + "\n")


if __name__ == "__main__":
    main()
