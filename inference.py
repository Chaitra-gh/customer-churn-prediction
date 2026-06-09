"""
inference.py — Single-Customer Churn Inference
Run a prediction on any customer record after training.

Usage:
    python inference.py --customer_id "7590-VHVEG"
    python inference.py --interactive

BUDT 751 · Maryland Smith School of Business
"""

import os, sys, argparse
import pandas as pd
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    PREDICTIONS_CSV, PROCESSED_CSV, BERT_MODEL_DIR,
    FUSION_MODEL, SCALER_PATH, ENCODERS_PATH,
    CATEGORICAL_COLS, NUMERICAL_COLS, ID_COL,
)
from models.bert_encoder    import extract_bert_embeddings, get_ticket_sentiment_score
from models.tabular_encoder import load_encoders, encode_customers
from models.fusion_model    import load_fusion_model, predict_proba
from models.llama_explainer import explain_churn, get_risk_tier


def predict_customer(customer_id: str = None,
                     customer_row: pd.Series = None) -> dict:
    """
    Run full inference pipeline on a single customer.

    Args:
        customer_id : Look up from predictions CSV by ID
        customer_row: Alternatively pass a raw pandas Series

    Returns:
        dict with: customer_id, churn_probability, risk_tier,
                   sentiment_score, explanation, top_features
    """
    # ── Load from CSV if predictions available ────────────────────────────────
    if customer_id and os.path.exists(PREDICTIONS_CSV):
        df  = pd.read_csv(PREDICTIONS_CSV)
        row = df[df[ID_COL] == customer_id]
        if len(row) == 0:
            print(f"[ERROR] Customer ID '{customer_id}' not found.")
            return None
        row = row.iloc[0]

        prob = row["churn_probability"]
        sent = row.get("sentiment_score", 0.5)
        risk, em = get_risk_tier(prob)

        # Approximate top features from known high-impact columns
        tab_feats = {
            "MonthlyCharges":   (row["MonthlyCharges"] - df["MonthlyCharges"].mean()) / df["MonthlyCharges"].std(),
            "Tenure":          -(row["tenure"] - df["tenure"].mean()) / df["tenure"].std(),
            "Contract":         0.4 if "Month" in str(row["Contract"]) else -0.3,
            "InternetService":  0.2 if "Fiber" in str(row.get("InternetService", "")) else -0.1,
            "BERT Sentiment":   sent * 0.5,
        }
        top_features = sorted(tab_feats.items(), key=lambda x: abs(x[1]), reverse=True)

        explanation = explain_churn(
            customer        = row.to_dict(),
            churn_prob      = prob,
            top_features    = top_features,
            sentiment_score = sent,
        )

        return {
            "customer_id":       customer_id,
            "churn_probability": prob,
            "risk_tier":         risk,
            "risk_emoji":        em,
            "sentiment_score":   sent,
            "top_features":      top_features,
            "explanation":       explanation,
            "row":               row.to_dict(),
        }

    # ── Full pipeline inference (from raw row) ────────────────────────────────
    if customer_row is None:
        print("[ERROR] Provide either customer_id or customer_row.")
        return None

    le, scaler = load_encoders()
    cat_np, num_np = encode_customers(pd.DataFrame([customer_row]), le, scaler)

    tab_model    = None   # Would need to reload
    fusion_model = load_fusion_model(FUSION_MODEL)

    ticket_text = "No support tickets recorded."
    bert_embs   = extract_bert_embeddings([ticket_text], BERT_MODEL_DIR)
    sent        = get_ticket_sentiment_score([ticket_text], BERT_MODEL_DIR)[0]

    # Would need tab embeddings from tab_model here
    # This path requires the tabular model to be serialised separately
    print("[WARNING] Full raw-row inference requires saved TabularEncoder.")
    print("          Use customer_id lookup for now.")
    return None


def print_result(result: dict):
    """Pretty-print a prediction result to the console."""
    if not result:
        return

    print("\n" + "═" * 60)
    print(f"  {result['risk_emoji']} CHURN PREDICTION RESULT")
    print("═" * 60)
    print(f"  Customer ID     : {result['customer_id']}")
    print(f"  Churn Prob      : {result['churn_probability']*100:.1f}%")
    print(f"  Risk Tier       : {result['risk_emoji']} {result['risk_tier']}")
    print(f"  Sentiment Score : {result['sentiment_score']:.2f}/1.0  "
          f"({'Frustrated' if result['sentiment_score'] > 0.5 else 'Satisfied'})")
    print("\n  TOP RISK DRIVERS:")
    for feat, val in result["top_features"][:3]:
        arrow = "↑" if val > 0 else "↓"
        print(f"    {arrow} {feat:25s}  impact={val:+.3f}")
    print("\n  🦙 LLaMA EXPLANATION:")
    print("  " + result["explanation"].replace("\n", "\n  "))
    print("═" * 60 + "\n")


def interactive_mode():
    """Interactive CLI: pick a customer and see their full prediction."""
    if not os.path.exists(PREDICTIONS_CSV):
        print("[ERROR] No predictions file found. Run `python train.py` first.")
        return

    df = pd.read_csv(PREDICTIONS_CSV)
    df_sorted = df.sort_values("churn_probability", ascending=False)

    print("\n" + "═" * 60)
    print("  INTERACTIVE INFERENCE MODE")
    print("═" * 60)
    print("  Top 10 At-Risk Customers:")
    print(df_sorted[["customerID", "churn_probability", "risk_tier",
                     "Contract", "MonthlyCharges"]].head(10).to_string(index=False))

    cid = input("\n  Enter Customer ID (or press Enter for top-risk): ").strip()
    if not cid:
        cid = df_sorted.iloc[0][ID_COL]

    result = predict_customer(customer_id=cid)
    print_result(result)


def main():
    parser = argparse.ArgumentParser(description="Churn Predictor — Inference")
    parser.add_argument("--customer_id",  type=str, help="Customer ID to predict")
    parser.add_argument("--interactive",  action="store_true",
                        help="Run interactive CLI mode")
    parser.add_argument("--top_n",        type=int, default=5,
                        help="Show top N high-risk customers")
    args = parser.parse_args()

    if args.interactive or (not args.customer_id):
        interactive_mode()
    else:
        result = predict_customer(customer_id=args.customer_id)
        print_result(result)

    if args.top_n and not args.customer_id:
        if os.path.exists(PREDICTIONS_CSV):
            df = pd.read_csv(PREDICTIONS_CSV)
            top = df.sort_values("churn_probability", ascending=False).head(args.top_n)
            print(f"\nTop {args.top_n} At-Risk Customers:")
            print(top[["customerID", "churn_probability", "risk_tier",
                        "Contract", "MonthlyCharges", "tenure"]].to_string(index=False))


if __name__ == "__main__":
    main()
