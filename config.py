"""
config.py — Central configuration for Multimodal Churn Predictor
BUDT 751 · Maryland Smith School of Business
"""

import os

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_RAW        = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED  = os.path.join(BASE_DIR, "data", "processed")
MODEL_SAVE_DIR  = os.path.join(BASE_DIR, "models", "saved")
PLOTS_DIR       = os.path.join(BASE_DIR, "outputs", "plots")

TELCO_CSV       = os.path.join(DATA_RAW,       "telco_churn.csv")
TICKETS_CSV     = os.path.join(DATA_PROCESSED, "support_tickets.csv")
PROCESSED_CSV   = os.path.join(DATA_PROCESSED, "processed_customers.csv")
FUSION_MODEL    = os.path.join(MODEL_SAVE_DIR, "fusion_model.pt")
BERT_MODEL_DIR  = os.path.join(MODEL_SAVE_DIR, "bert_encoder")
SCALER_PATH     = os.path.join(MODEL_SAVE_DIR, "scaler.joblib")
ENCODERS_PATH   = os.path.join(MODEL_SAVE_DIR, "label_encoders.joblib")
SHAP_VALUES     = os.path.join(DATA_PROCESSED, "shap_values.npy")
PREDICTIONS_CSV = os.path.join(DATA_PROCESSED, "predictions.csv")

# ── BERT / Text ────────────────────────────────────────────────────────────────
BERT_BASE_MODEL = "distilbert-base-uncased"
MAX_TOKEN_LEN   = 128
BERT_EMBED_DIM  = 128      # Projected CLS dim
BERT_LR         = 2e-5
BERT_EPOCHS     = 3
BERT_BATCH_SIZE = 16

# ── Tabular Encoder ────────────────────────────────────────────────────────────
TABULAR_EMBED_DIM = 128    # Output embedding dim
TABULAR_HIDDEN    = [256, 128]
TABULAR_DROPOUT   = 0.3

# ── Fusion Model ───────────────────────────────────────────────────────────────
FUSION_DIM        = 256    # 128 + 128 after cross-attention
FUSION_HEADS      = 4
FUSION_DROPOUT    = 0.3
FUSION_LR         = 1e-3
FUSION_EPOCHS     = 30
FUSION_BATCH_SIZE = 64

# ── Training ───────────────────────────────────────────────────────────────────
RANDOM_SEED       = 42
TEST_SIZE         = 0.15
VAL_SIZE          = 0.15
CHURN_POS_WEIGHT  = 2.5    # Upweight minority churn class

# ── LLaMA / Ollama ─────────────────────────────────────────────────────────────
# Choose based on your RAM:
#   8 GB  → "llama3.2:3b"
#   16 GB → "llama3.1:8b"   (recommended)
#   32 GB → "llama3.1:70b"
LLAMA_MODEL       = "llama3.1:8b"
OLLAMA_HOST       = "http://localhost:11434"

# ── Feature Definitions ────────────────────────────────────────────────────────
CATEGORICAL_COLS = [
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
NUMERICAL_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
TARGET_COL     = "Churn"
ID_COL         = "customerID"

# ── Risk Tiers ─────────────────────────────────────────────────────────────────
RISK_HIGH   = 0.65    # ≥65% → High Risk 🔴
RISK_MEDIUM = 0.35    # 35–65% → Medium Risk 🟡
                      # <35%  → Low Risk 🟢
