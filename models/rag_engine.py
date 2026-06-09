"""
models/rag_engine.py
RAG (Retrieval-Augmented Generation) Engine for ChurnAI Chatbot

How it works:
  1. UNDERSTAND  — detect intent from user's question (keyword + pattern matching)
  2. RETRIEVE    — pull relevant rows/stats from the predictions DataFrame
  3. CONTEXT     — format retrieved data as a clean text context block
  4. GENERATE    — pass context + question to LLaMA 3 (local, via Ollama)
  5. RESPOND     — return natural language answer + optional chart data

Supported intents:
  top_risk        → "Who are my most at-risk customers?"
  customer_lookup → "Tell me about customer 7590-VHVEG"
  segment_query   → "Which fiber optic customers are high risk?"
  statistics      → "What's the overall churn rate?"
  strategy        → "How do I reduce churn?"
  comparison      → "Compare churn by contract type"
  revenue_impact  → "How much revenue am I losing?"
  sentiment       → "Which customers are most frustrated?"
  prediction      → "What if I offer discounts to month-to-month customers?"
  general         → Anything else

BUDT 751 · Maryland Smith School of Business
"""

import os, sys, re
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PREDICTIONS_CSV, RISK_HIGH, RISK_MEDIUM, LLAMA_MODEL


# ── Intent patterns ────────────────────────────────────────────────────────────

INTENT_PATTERNS = {
    "top_risk": [
        r"top.*(risk|churn|leaving|cancel)",
        r"who.*(leav|churn|at risk|cancel)",
        r"most.*(at risk|likely|dangerous|critical)",
        r"highest.*(churn|risk|prob)",
        r"which customers.*(leav|churn|cancel)",
        r"at.risk customers",
        r"show me.*(risk|churn)",
    ],
    "customer_lookup": [
        r"\b[A-Z0-9]{4}-[A-Z0-9]{5}\b",        # customer ID pattern e.g. 7590-VHVEG
        r"customer\s+id",
        r"tell me about customer",
        r"what about customer",
        r"look up",
        r"find customer",
        r"specific customer",
    ],
    "segment_query": [
        r"fiber optic",
        r"month.to.month",
        r"two.year|one.year",
        r"electronic check",
        r"senior citizen",
        r"no.tech.support",
        r"dsl customer",
        r"which (contract|plan|service|payment)",
        r"customers (with|who have|on|using)",
    ],
    "statistics": [
        r"how many",
        r"what.*(percent|rate|number|count|total)",
        r"overall.*(churn|risk|stat)",
        r"average.*(charge|tenure|prob)",
        r"churn rate",
        r"breakdown",
        r"summary",
        r"statistics|stats",
        r"distribution",
    ],
    "revenue_impact": [
        r"revenue|money|dollar|\$",
        r"how much.*(losing|lost|cost|impact)",
        r"financial.*(impact|loss|risk)",
        r"lifetime value|ltv",
        r"cost of churn",
        r"save.*money|money.*save",
    ],
    "sentiment": [
        r"frustrat|angry|upset|dissatisf|unhappy",
        r"sentiment|complaint|ticket",
        r"most.*(frustrated|negative|unhappy)",
        r"worst.*(experience|service)",
        r"happy.*(customer|base)",
    ],
    "comparison": [
        r"compar|versus|vs\.?|differ",
        r"which.*(better|worse|higher|lower|more|less)",
        r"between.*(contract|plan|service|payment)",
        r"rank.*by|sort.*by",
        r"breakdown.*by",
    ],
    "strategy": [
        r"how (to|do|can|should)",
        r"what (should|can|do) (i|we)",
        r"strateg|recommend|suggest|action",
        r"reduce.*(churn|risk|cancel)",
        r"retain|retention|keep.*(customer)",
        r"what.*offer|offer.*what",
        r"improve",
        r"best.*(approach|way|method)",
    ],
    "prediction": [
        r"what if|if (i|we)",
        r"scenario|hypothetical",
        r"predict.*(if|when|after)",
        r"impact of|effect of",
        r"discount|offer|incentive",
        r"would.*help|help.*would",
    ],
}


# ── Intent detector ────────────────────────────────────────────────────────────

def detect_intent(question: str) -> tuple[str, dict]:
    """
    Detect the primary intent of a user question.

    Returns:
        (intent_name, meta) where meta contains extracted entities
        e.g. ("customer_lookup", {"customer_id": "7590-VHVEG"})
    """
    q = question.lower()
    meta = {}

    # Extract customer ID if present
    cid_match = re.search(r'\b([A-Z0-9]{4}-[A-Z0-9]{5})\b', question.upper())
    if cid_match:
        meta["customer_id"] = cid_match.group(1)

    # Score each intent
    scores = {}
    for intent, patterns in INTENT_PATTERNS.items():
        score = sum(1 for p in patterns if re.search(p, q))
        if score > 0:
            scores[intent] = score

    if not scores:
        return "general", meta

    best_intent = max(scores, key=scores.get)

    # Override: if customer ID found, always customer_lookup
    if "customer_id" in meta:
        best_intent = "customer_lookup"

    return best_intent, meta


# ── Data retrieval functions ───────────────────────────────────────────────────

def _load_df() -> pd.DataFrame:
    """Load predictions with basic cleaning."""
    if not os.path.exists(PREDICTIONS_CSV):
        return None
    df = pd.read_csv(PREDICTIONS_CSV)
    df["churn_pct"] = (df["churn_probability"] * 100).round(1)
    return df


def retrieve_top_risk(df: pd.DataFrame, n: int = 10) -> str:
    """Get top N highest-risk customers as a formatted context string."""
    top = df.nlargest(n, "churn_probability")[
        ["customerID","churn_pct","risk_tier","Contract",
         "MonthlyCharges","tenure","InternetService"]
    ]
    lines = []
    for _, r in top.iterrows():
        lines.append(
            f"  • {r['customerID']}: {r['churn_pct']}% churn risk ({r['risk_tier']}) | "
            f"{r['Contract']} | ${r['MonthlyCharges']}/mo | {int(r['tenure'])} months"
        )
    return "\n".join(lines)


def retrieve_customer(df: pd.DataFrame, customer_id: str) -> str:
    """Get full profile of a specific customer."""
    row = df[df["customerID"].str.upper() == customer_id.upper()]
    if row.empty:
        return f"Customer {customer_id} not found in the database."
    r = row.iloc[0]
    sent_desc = ("highly frustrated" if r.get("sentiment_score",0)>0.6
                 else "mildly concerned" if r.get("sentiment_score",0)>0.35
                 else "generally satisfied")
    ticket = str(r.get("ticket_text","No ticket data."))[:200]
    return (
        f"Customer ID: {r['customerID']}\n"
        f"Churn Risk: {r['churn_pct']}% ({r['risk_tier']} risk)\n"
        f"Tenure: {int(r['tenure'])} months\n"
        f"Monthly Charges: ${r['MonthlyCharges']:.2f}\n"
        f"Contract: {r['Contract']}\n"
        f"Internet: {r['InternetService']}\n"
        f"Payment: {r['PaymentMethod']}\n"
        f"Tech Support: {r.get('TechSupport','N/A')}\n"
        f"Support Sentiment: {sent_desc} (score: {r.get('sentiment_score',0.5):.2f})\n"
        f"Last Ticket: \"{ticket}...\"\n"
    )


def retrieve_statistics(df: pd.DataFrame) -> str:
    """Compute and return overall churn statistics."""
    n          = len(df)
    n_high     = (df["risk_tier"] == "High").sum()
    n_med      = (df["risk_tier"] == "Medium").sum()
    n_low      = (df["risk_tier"] == "Low").sum()
    avg_prob   = df["churn_probability"].mean() * 100
    avg_charge = df["MonthlyCharges"].mean()
    avg_tenure = df["tenure"].mean()

    rev_at_risk = (df[df["risk_tier"]=="High"]["MonthlyCharges"].sum())

    return (
        f"Total customers: {n:,}\n"
        f"High risk (≥65%): {n_high:,} ({n_high/n*100:.1f}%)\n"
        f"Medium risk (35–65%): {n_med:,} ({n_med/n*100:.1f}%)\n"
        f"Low risk (<35%): {n_low:,} ({n_low/n*100:.1f}%)\n"
        f"Average churn probability: {avg_prob:.1f}%\n"
        f"Average monthly charges: ${avg_charge:.2f}\n"
        f"Average tenure: {avg_tenure:.1f} months\n"
        f"Monthly revenue at risk (High risk customers): ${rev_at_risk:,.2f}\n"
    )


def retrieve_segment(df: pd.DataFrame, question: str) -> str:
    """Filter customers by a segment mentioned in the question."""
    q = question.lower()
    segments = []

    # Contract type
    if "month-to-month" in q or "month to month" in q:
        seg = df[df["Contract"] == "Month-to-month"]
        segments.append(("Month-to-month contracts", seg))
    if "one year" in q or "one-year" in q:
        seg = df[df["Contract"] == "One year"]
        segments.append(("One year contracts", seg))
    if "two year" in q or "two-year" in q:
        seg = df[df["Contract"] == "Two year"]
        segments.append(("Two year contracts", seg))

    # Internet service
    if "fiber" in q:
        seg = df[df["InternetService"] == "Fiber optic"]
        segments.append(("Fiber optic customers", seg))
    if "dsl" in q:
        seg = df[df["InternetService"] == "DSL"]
        segments.append(("DSL customers", seg))

    # Payment
    if "electronic" in q:
        seg = df[df["PaymentMethod"] == "Electronic check"]
        segments.append(("Electronic check payers", seg))

    # Senior
    if "senior" in q:
        seg = df[df["SeniorCitizen"].astype(str) == "1"]
        segments.append(("Senior citizens", seg))

    if not segments:
        # Fallback: contract breakdown
        segments = [(c, df[df["Contract"]==c])
                    for c in df["Contract"].unique()]

    lines = []
    for name, seg in segments:
        if len(seg) == 0:
            continue
        n_high = (seg["risk_tier"] == "High").sum()
        avg_p  = seg["churn_probability"].mean() * 100
        lines.append(
            f"  {name}: {len(seg):,} customers | "
            f"avg churn risk {avg_p:.1f}% | "
            f"{n_high:,} high-risk ({n_high/len(seg)*100:.1f}%)"
        )
    return "\n".join(lines)


def retrieve_comparison(df: pd.DataFrame, question: str) -> str:
    """Compare churn across a dimension mentioned in the question."""
    q = question.lower()

    if "payment" in q:
        col = "PaymentMethod"
    elif "internet" in q or "service" in q:
        col = "InternetService"
    elif "senior" in q:
        col = "SeniorCitizen"
    elif "partner" in q:
        col = "Partner"
    elif "gender" in q:
        col = "gender"
    else:
        col = "Contract"   # default

    grp = (df.groupby(col)
             .agg(customers=("customerID","count"),
                  avg_risk =("churn_probability","mean"),
                  high_risk=("risk_tier",lambda x:(x=="High").sum()))
             .reset_index()
             .sort_values("avg_risk", ascending=False))

    lines = [f"Churn risk comparison by {col}:"]
    for _, r in grp.iterrows():
        bar = "█" * int(r["avg_risk"] * 20)
        lines.append(
            f"  {str(r[col]):<30} {r['avg_risk']*100:5.1f}%  {bar}  "
            f"({int(r['customers'])} customers, {int(r['high_risk'])} high-risk)"
        )
    return "\n".join(lines)


def retrieve_revenue_impact(df: pd.DataFrame) -> str:
    """Calculate financial impact of churn."""
    high = df[df["risk_tier"] == "High"]
    med  = df[df["risk_tier"] == "Medium"]

    monthly_loss_high = high["MonthlyCharges"].sum()
    monthly_loss_med  = med["MonthlyCharges"].mean() * len(med) * 0.4  # ~40% expected to churn
    annual_loss       = (monthly_loss_high + monthly_loss_med) * 12
    avg_ltv           = df["MonthlyCharges"].mean() * 24   # 24-month avg LTV

    return (
        f"Monthly revenue at immediate risk (High tier): ${monthly_loss_high:,.2f}\n"
        f"Estimated monthly loss from Medium tier: ${monthly_loss_med:,.2f}\n"
        f"Projected annual revenue loss: ${annual_loss:,.2f}\n"
        f"Average customer LTV (24-month): ${avg_ltv:,.2f}\n"
        f"High-risk customers count: {len(high):,}\n"
        f"Avg monthly charge of at-risk customers: ${high['MonthlyCharges'].mean():.2f}\n"
        f"\nRetention ROI insight: Saving just 10% of high-risk customers "
        f"would recover ${monthly_loss_high*0.10:,.2f}/month.\n"
    )


def retrieve_sentiment(df: pd.DataFrame, n: int = 8) -> str:
    """Find most frustrated customers by BERT sentiment score."""
    if "sentiment_score" not in df.columns:
        return "Sentiment scores not available — run train.py first."

    frustrated = (df.nlargest(n, "sentiment_score")
                    [["customerID","sentiment_score","churn_pct",
                      "risk_tier","Contract","MonthlyCharges"]])
    lines = ["Most frustrated customers (by BERT sentiment score):"]
    for _, r in frustrated.iterrows():
        bar = "█" * int(r["sentiment_score"] * 10)
        lines.append(
            f"  • {r['customerID']}: sentiment={r['sentiment_score']:.2f} {bar} | "
            f"churn={r['churn_pct']}% ({r['risk_tier']}) | "
            f"${r['MonthlyCharges']}/mo | {r['Contract']}"
        )
    return "\n".join(lines)


# ── Context builder ────────────────────────────────────────────────────────────

def build_context(question: str, df: pd.DataFrame) -> tuple[str, str, dict]:
    """
    Detect intent, retrieve relevant data, and build a context string.

    Returns:
        (intent, context_text, chart_data)
    """
    intent, meta = detect_intent(question)
    chart_data   = {}

    if intent == "top_risk":
        # Extract N if mentioned
        n_match = re.search(r'\b(\d+)\b', question)
        n = int(n_match.group(1)) if n_match and int(n_match.group(1)) <= 50 else 10
        context = f"Top {n} highest churn risk customers:\n" + retrieve_top_risk(df, n)
        chart_data = {"type": "top_risk", "n": n}

    elif intent == "customer_lookup":
        cid     = meta.get("customer_id", "")
        context = retrieve_customer(df, cid) if cid else "No customer ID found in your question."
        chart_data = {"type": "customer", "id": cid}

    elif intent == "statistics":
        context = "Overall churn statistics:\n" + retrieve_statistics(df)
        chart_data = {"type": "stats"}

    elif intent == "segment_query":
        context = retrieve_segment(df, question)
        chart_data = {"type": "segment", "question": question}

    elif intent == "comparison":
        context = retrieve_comparison(df, question)
        chart_data = {"type": "comparison", "question": question}

    elif intent == "revenue_impact":
        context = "Revenue impact analysis:\n" + retrieve_revenue_impact(df)
        chart_data = {"type": "revenue"}

    elif intent == "sentiment":
        context = retrieve_sentiment(df)
        chart_data = {"type": "sentiment"}

    elif intent == "strategy":
        # Combine stats + top risk for strategy advice
        stats   = retrieve_statistics(df)
        top5    = retrieve_top_risk(df, 5)
        context = f"Current situation:\n{stats}\n\nMost urgent cases:\n{top5}"
        chart_data = {"type": "strategy"}

    elif intent == "prediction":
        # What-if scenario
        high    = df[df["risk_tier"]=="High"]
        mtm     = df[df["Contract"]=="Month-to-month"]
        context = (
            f"Current high-risk customers: {len(high):,}\n"
            f"Month-to-month customers: {len(mtm):,} "
            f"(avg churn risk: {mtm['churn_probability'].mean()*100:.1f}%)\n"
            f"If a 20% discount converts 30% of high-risk to medium-risk:\n"
            f"  - Customers retained: ~{int(len(high)*0.30):,}\n"
            f"  - Monthly revenue saved: ~${high['MonthlyCharges'].mean()*len(high)*0.30:,.2f}\n"
            f"  - Cost of discount: ~${high['MonthlyCharges'].mean()*len(high)*0.30*0.20:,.2f}\n"
        )
        chart_data = {"type": "prediction"}

    else:  # general
        context = retrieve_statistics(df)
        chart_data = {"type": "general"}

    return intent, context, chart_data


# ── LLaMA call ────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are ChurnAI Assistant, an expert AI analyst for a telecom company.
You have access to real customer churn predictions generated by a multimodal deep learning model
(DistilBERT + Cross-Attention Fusion + SHAP explainability).

Your job: Answer the analyst's question using the data context provided.
- Be conversational, confident, and specific — use the actual numbers from the context
- Keep answers concise (3–5 sentences max unless a list is needed)
- When listing customers, use bullet points
- Always end with ONE specific actionable recommendation
- Do not make up numbers not in the context
- Refer to yourself as "ChurnAI" not "I" when introducing findings"""


def generate_response(question: str,
                       context:  str,
                       intent:   str,
                       history:  list[dict] = None,
                       model:    str = LLAMA_MODEL) -> str:
    """
    Call LLaMA 3 locally (via Ollama) with the retrieved context.

    Args:
        question : User's question
        context  : Retrieved data context
        intent   : Detected intent (used to tune the prompt)
        history  : Previous (question, answer) pairs for multi-turn context
        model    : Ollama model name

    Returns:
        LLaMA's natural language response string
    """
    # Build multi-turn history string
    history_text = ""
    if history:
        for turn in history[-3:]:  # last 3 turns only
            history_text += f"Analyst: {turn['q']}\nChurnAI: {turn['a']}\n\n"

    user_prompt = f"""{history_text}DATA CONTEXT:
{context}

ANALYST QUESTION: {question}

Answer based strictly on the data above. Be specific with numbers."""

    try:
        import ollama
        response = ollama.chat(
            model   = model,
            messages= [
                {"role": "system",  "content": SYSTEM_PROMPT},
                {"role": "user",    "content": user_prompt},
            ],
            options = {"temperature": 0.4, "num_predict": 350},
        )
        return response["message"]["content"].strip()

    except ImportError:
        return _fallback_response(intent, context)
    except Exception as e:
        if "connection" in str(e).lower() or "refused" in str(e).lower():
            return (
                "⚠️ **Ollama not running.** Start it with `ollama serve` in your terminal.\n\n"
                + _fallback_response(intent, context)
            )
        return _fallback_response(intent, context)


def _fallback_response(intent: str, context: str) -> str:
    """Rule-based fallback when LLaMA is offline."""
    lines = context.strip().split("\n")[:6]
    summary = "\n".join(lines)
    tips = {
        "top_risk":      "👉 **Action:** Call the top 3 customers this week with a personalised retention offer.",
        "statistics":    "👉 **Action:** Focus retention budget on the High-risk tier first — highest ROI.",
        "revenue_impact":"👉 **Action:** Saving even 15% of high-risk customers has significant monthly impact.",
        "strategy":      "👉 **Action:** Start with month-to-month, fiber optic customers — they churn fastest.",
        "sentiment":     "👉 **Action:** Frustrated customers need a human call, not an email.",
    }
    tip = tips.get(intent, "👉 **Action:** Review the Risk Overview page for full customer details.")
    return f"Here's what the data shows:\n\n{summary}\n\n{tip}"


# ── Main pipeline ──────────────────────────────────────────────────────────────

def ask(question: str,
        history:  list[dict] = None) -> tuple[str, str, dict]:
    """
    Full RAG pipeline: question → intent → retrieve → LLaMA → answer.

    Args:
        question : Natural language question from the analyst
        history  : Conversation history [{q:..., a:...}, ...]

    Returns:
        (answer_text, intent, chart_data)
    """
    df = _load_df()
    if df is None:
        return ("⚠️ No prediction data found. Run `python train.py` first "
                "to generate predictions.", "error", {})

    intent, context, chart_data = build_context(question, df)
    answer = generate_response(question, context, intent, history)

    return answer, intent, chart_data
