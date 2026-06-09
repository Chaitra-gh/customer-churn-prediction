"""
data/generate_tickets.py
Generates realistic synthetic customer support tickets for each customer
based on their behavioral profile and churn label.

Since real support tickets are proprietary, we synthesize them using
deterministic templates + randomness seeded on customer features.
This gives us the unstructured text modality for BERT training.

BUDT 751 · Maryland Smith School of Business
"""

import os
import sys
import random
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TELCO_CSV, TICKETS_CSV, PROCESSED_CSV, RANDOM_SEED

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ── Ticket templates (churn = 1 → frustrated tone) ────────────────────────────

CHURNER_TEMPLATES = [
    # Billing complaints
    "I've been a customer for {tenure} months and my bill keeps going up. "
    "This month I was charged ${charge:.0f} which is completely unreasonable. "
    "I've called three times and nothing changes. Very disappointed.",

    "My monthly charges have become absurd. Paying ${charge:.0f} every month "
    "and the service quality keeps declining. I'm seriously considering switching "
    "to a competitor. This is not acceptable.",

    "Bill went up again without any explanation. ${charge:.0f} a month for this "
    "quality of service is a joke. I want to cancel unless something changes immediately.",

    # Service complaints
    "The internet keeps dropping every few days. I work from home and this is "
    "unacceptable. I've been dealing with this for {tenure} months and support "
    "has been zero help. Looking at other providers.",

    "Terrible customer support experience. Waited 45 minutes on hold just to be "
    "told nothing can be done. I've been loyal for {tenure} months but I'm done "
    "if this isn't fixed this week.",

    "Streaming constantly buffers even though I'm paying for the highest tier. "
    "My neighbor switched to a competitor and says it's night and day. "
    "I'm starting to think I should do the same.",

    # Contract / cancellation intent
    "I'm on a month-to-month plan and I'm using that flexibility to leave. "
    "Too many outages, too many billing errors. I've sent 3 complaint emails. "
    "Will be cancelling by end of this month.",

    "After {tenure} months I finally decided enough is enough. Service is unreliable, "
    "price is too high at ${charge:.0f}/month. Reaching out one last time before cancelling.",

    "I was promised certain features when I signed up. None of them work properly. "
    "Customer service keeps saying 'we're working on it.' It's been months. Cancel my account.",

    # Mixed frustration
    "Not sure I'll stay much longer. The value for ${charge:.0f}/month just isn't there. "
    "Speeds are inconsistent, billing is confusing, and support is unhelpful. "
    "Please escalate this or I'm switching.",
]

RETAINED_TEMPLATES = [
    # Positive / satisfied
    "Just wanted to say the service has been great for the past {tenure} months. "
    "The internet is fast, billing is clear, and the few times I've called support "
    "they were helpful. Happy to stay as a customer.",

    "Really appreciate the reliability. ${charge:.0f}/month feels fair given the speeds "
    "I'm getting. Had a minor billing question last month and it was resolved quickly.",

    "Been with you for {tenure} months now and no major complaints. "
    "The streaming quality is excellent and uptime has been solid. Keep it up.",

    # Neutral / minor issue resolved
    "Had a small issue with my router last week but the tech support was excellent — "
    "sorted it out in under 20 minutes. Happy with the overall experience so far.",

    "The recent upgrade to my plan was seamless. Great communication from the team "
    "and the speeds improved noticeably. ${charge:.0f}/month is reasonable for this quality.",

    "Small billing discrepancy this month but support fixed it immediately. "
    "Overall I'm satisfied with the service. No plans to switch.",

    # Long-term loyal
    "After {tenure} months I'm still happy with my choice. Services work reliably, "
    "nothing major has gone wrong, and the price has stayed stable. Thank you.",

    "Renewed my contract for another year. The bundled services are convenient and "
    "the pricing is competitive. Happy customer here.",

    "Calling to upgrade my plan actually — want to add streaming services. "
    "The existing connection has been solid for {tenure} months so I'm comfortable expanding.",

    "I referred two friends this month because I'm genuinely satisfied. "
    "Keep the good service coming and I'll stay a customer long-term.",
]


def _pick_template(is_churner: bool, tenure: int, charge: float, rng: random.Random) -> str:
    """Select and fill a ticket template for a given customer."""
    templates = CHURNER_TEMPLATES if is_churner else RETAINED_TEMPLATES
    template = rng.choice(templates)
    return template.format(tenure=tenure, charge=charge)


def _add_noise(text: str, rng: random.Random) -> str:
    """Add minor realistic noise: typos, filler phrases."""
    fillers = [
        " Please help.", " Thank you.", " This is frustrating.",
        " I hope this gets resolved.", " Looking forward to your response.",
        " Appreciate your time.", "",
    ]
    return text + rng.choice(fillers)


def generate_tickets(df: pd.DataFrame, tickets_per_customer: int = 2) -> pd.DataFrame:
    """
    Generate synthetic support tickets for all customers.

    Args:
        df: Preprocessed customer dataframe with 'customerID', 'Churn',
            'tenure', 'MonthlyCharges' columns.
        tickets_per_customer: Number of tickets to generate per customer (1–3).

    Returns:
        DataFrame with columns: customerID, ticket_text, ticket_num, churn_label
    """
    records = []

    for _, row in df.iterrows():
        cid     = row["customerID"]
        churn   = int(row["Churn"])
        tenure  = int(row["tenure"])
        charge  = float(row["MonthlyCharges"])

        # Seed RNG on customer ID for reproducibility
        seed_val = abs(hash(cid)) % (2**31)
        rng = random.Random(seed_val)

        n_tickets = rng.randint(1, tickets_per_customer)
        for t in range(n_tickets):
            text = _pick_template(bool(churn), tenure, charge, rng)
            text = _add_noise(text, rng)
            records.append({
                "customerID":  cid,
                "ticket_num":  t + 1,
                "ticket_text": text,
                "churn_label": churn,
            })

    return pd.DataFrame(records)


def preprocess_telco(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and prepare the raw Telco CSV.

    - Convert TotalCharges to float
    - Map Churn Yes/No → 1/0
    - Fill missing TotalCharges with 0
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)
    return df


def main():
    print("=" * 60)
    print("  Synthetic Ticket Generator")
    print("=" * 60)

    if not os.path.exists(TELCO_CSV):
        print(f"\n[ERROR] Telco CSV not found at:\n  {TELCO_CSV}")
        print("\n  Download it from Kaggle:")
        print("  https://www.kaggle.com/datasets/blastchar/telco-customer-churn")
        print("  Rename file to 'telco_churn.csv' and place in data/raw/\n")
        sys.exit(1)

    print(f"\n[1/3] Loading {TELCO_CSV} ...")
    raw_df = pd.read_csv(TELCO_CSV)
    print(f"      Loaded {len(raw_df):,} customers")

    print("[2/3] Preprocessing ...")
    df = preprocess_telco(raw_df)
    os.makedirs(os.path.dirname(PROCESSED_CSV), exist_ok=True)
    df.to_csv(PROCESSED_CSV, index=False)
    print(f"      Saved → {PROCESSED_CSV}")

    churn_rate = df["Churn"].mean() * 100
    print(f"      Churn rate: {churn_rate:.1f}%  "
          f"({df['Churn'].sum()} churners / {len(df)} total)")

    print("[3/3] Generating support tickets ...")
    tickets_df = generate_tickets(df, tickets_per_customer=2)
    tickets_df.to_csv(TICKETS_CSV, index=False)
    print(f"      Generated {len(tickets_df):,} tickets for {df['customerID'].nunique():,} customers")
    print(f"      Saved → {TICKETS_CSV}")

    print("\n  Sample tickets:")
    print("  ── CHURNER ──")
    churner = tickets_df[tickets_df["churn_label"] == 1].iloc[0]["ticket_text"]
    print(f"  {churner[:200]}...")
    print("\n  ── RETAINED ──")
    retained = tickets_df[tickets_df["churn_label"] == 0].iloc[0]["ticket_text"]
    print(f"  {retained[:200]}...")
    print("\n  Done!\n")


if __name__ == "__main__":
    main()
