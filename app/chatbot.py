"""
app/chatbot.py — ChurnAI Conversational Assistant
RAG-powered chatbot for Telco analysts powered by LLaMA 3 (local)

Run standalone:
    streamlit run app/chatbot.py

Or access via the main dashboard sidebar.

BUDT 751 · Maryland Smith School of Business
"""

import os, sys, time
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PREDICTIONS_CSV, RISK_HIGH, RISK_MEDIUM
from models.rag_engine import ask, detect_intent, _load_df

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnAI Chat",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;900&display=swap');

:root {
  --purple  : #7c3aed;
  --pink    : #ec4899;
  --cyan    : #06b6d4;
  --green   : #10b981;
  --bg      : #030712;
  --bg-card : rgba(15,23,42,0.9);
  --border  : rgba(124,58,237,0.2);
  --muted   : #64748b;
  --text    : #f1f5f9;
}
html, body, [class*="css"] {
  font-family: 'Inter', sans-serif !important;
  background-color: var(--bg) !important;
  color: var(--text) !important;
}
.stApp {
  background:
    radial-gradient(ellipse at 15% 40%, rgba(124,58,237,0.07) 0%, transparent 55%),
    radial-gradient(ellipse at 85% 20%, rgba(6,182,212,0.05) 0%,  transparent 55%),
    radial-gradient(ellipse at 50% 90%, rgba(236,72,153,0.05) 0%, transparent 55%),
    #030712 !important;
}
[data-testid="stSidebar"] {
  background: rgba(3,7,18,0.97) !important;
  border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ── Chat container ── */
.chat-wrap {
  max-width: 860px;
  margin: 0 auto;
  padding-bottom: 120px;
}

/* ── User bubble ── */
.bubble-user {
  display: flex;
  justify-content: flex-end;
  margin: 12px 0;
  animation: fadeUp 0.3s ease;
}
.bubble-user .msg {
  background: linear-gradient(135deg, #7c3aed, #ec4899);
  color: white;
  border-radius: 20px 20px 4px 20px;
  padding: 12px 18px;
  max-width: 72%;
  font-size: 0.92rem;
  line-height: 1.6;
  box-shadow: 0 4px 20px rgba(124,58,237,0.35);
}
.avatar-user {
  width: 34px; height: 34px;
  background: linear-gradient(135deg,#7c3aed,#ec4899);
  border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  font-size: 1rem; margin-left: 10px; flex-shrink: 0;
}

/* ── AI bubble ── */
.bubble-ai {
  display: flex;
  justify-content: flex-start;
  margin: 12px 0;
  animation: fadeUp 0.4s ease;
}
.bubble-ai .msg {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 20px 20px 20px 4px;
  padding: 14px 18px;
  max-width: 78%;
  font-size: 0.91rem;
  line-height: 1.75;
  color: #e2e8f0;
  box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}
.avatar-ai {
  width: 34px; height: 34px;
  background: linear-gradient(135deg,#06b6d4,#7c3aed);
  border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  font-size: 1rem; margin-right: 10px; flex-shrink: 0;
}

/* ── Typing indicator ── */
.typing {
  display: flex; align-items: center; gap: 5px;
  padding: 14px 18px;
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 20px 20px 20px 4px;
  width: fit-content;
}
.dot {
  width: 7px; height: 7px;
  background: #7c3aed; border-radius: 50%;
  animation: bounce 1.2s infinite;
}
.dot:nth-child(2) { animation-delay: 0.2s; }
.dot:nth-child(3) { animation-delay: 0.4s; }
@keyframes bounce { 0%,60%,100%{transform:translateY(0)} 30%{transform:translateY(-8px)} }
@keyframes fadeUp { from{opacity:0;transform:translateY(10px)} to{opacity:1;transform:translateY(0)} }

/* ── Suggestion chips ── */
.chip-wrap { display: flex; flex-wrap: wrap; gap: 8px; margin: 14px 0 6px; }
.chip {
  background: rgba(124,58,237,0.1);
  border: 1px solid rgba(124,58,237,0.3);
  color: #a78bfa;
  border-radius: 99px;
  padding: 6px 14px;
  font-size: 0.78rem;
  cursor: pointer;
  transition: all 0.2s;
  white-space: nowrap;
}
.chip:hover {
  background: rgba(124,58,237,0.25);
  border-color: #7c3aed;
  color: #c4b5fd;
}

/* ── Intent badge ── */
.intent-badge {
  display: inline-block;
  background: rgba(6,182,212,0.1);
  border: 1px solid rgba(6,182,212,0.3);
  color: #67e8f9;
  border-radius: 99px;
  padding: 2px 10px;
  font-size: 0.68rem;
  letter-spacing: 1px;
  text-transform: uppercase;
  margin-bottom: 6px;
}

/* ── Input area ── */
.stTextInput > div > div > input {
  background: rgba(15,23,42,0.95) !important;
  border: 1px solid rgba(124,58,237,0.4) !important;
  border-radius: 14px !important;
  color: #f1f5f9 !important;
  font-size: 0.95rem !important;
  padding: 14px 18px !important;
}
.stTextInput > div > div > input:focus {
  border-color: #7c3aed !important;
  box-shadow: 0 0 0 3px rgba(124,58,237,0.15) !important;
}
.stButton > button {
  background: linear-gradient(135deg,#7c3aed,#ec4899) !important;
  color: white !important; border: none !important;
  border-radius: 12px !important; font-weight: 600 !important;
  box-shadow: 0 4px 15px rgba(124,58,237,0.3) !important;
  transition: all 0.2s !important;
}
.stButton > button:hover {
  transform: translateY(-2px) !important;
  box-shadow: 0 8px 25px rgba(124,58,237,0.5) !important;
}

/* ── Stat mini-card ── */
.stat-row { display:flex; gap:10px; flex-wrap:wrap; margin:10px 0; }
.stat-mini {
  background: rgba(124,58,237,0.08);
  border: 1px solid rgba(124,58,237,0.2);
  border-radius: 10px; padding: 8px 14px;
  font-size: 0.8rem; flex: 1; min-width: 100px;
  text-align: center;
}
.stat-mini .sv { font-size:1.3rem; font-weight:800; color:#a78bfa; }
.stat-mini .sl { color:#64748b; font-size:0.7rem; margin-top:2px; }

/* Scrollbar */
::-webkit-scrollbar { width:4px; }
::-webkit-scrollbar-thumb { background:#7c3aed; border-radius:99px; }

/* Sidebar */
.sidebar-logo {
  font-size:1.4rem; font-weight:900;
  background:linear-gradient(135deg,#7c3aed,#ec4899);
  -webkit-background-clip:text; -webkit-text-fill-color:transparent;
}
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.3} }
.pulse { animation: pulse 2s infinite; }
</style>
""", unsafe_allow_html=True)


# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    return _load_df()

df = load_data()


# ── Session state ─────────────────────────────────────────────────────────────
if "messages"   not in st.session_state: st.session_state.messages   = []
if "history"    not in st.session_state: st.session_state.history    = []
if "input_val"  not in st.session_state: st.session_state.input_val  = ""
if "pending_q"  not in st.session_state: st.session_state.pending_q  = None


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-logo">🤖 ChurnAI Chat</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size:0.7rem;color:#475569;letter-spacing:1.5px;text-transform:uppercase;">Powered by LLaMA 3 · Ollama · RAG</div>', unsafe_allow_html=True)
    st.divider()

    # Live stats
    if df is not None:
        n_high = (df["risk_tier"]=="High").sum()
        n_med  = (df["risk_tier"]=="Medium").sum()
        st.markdown(f"""
        <div style="font-size:0.8rem;">
          <div style="color:#64748b;letter-spacing:1px;text-transform:uppercase;font-size:0.68rem;margin-bottom:8px;">Live Stats</div>
          <div style="display:flex;justify-content:space-between;margin-bottom:5px;">
            <span style="color:#94a3b8;">Total Customers</span>
            <span style="color:#e2e8f0;font-weight:700;">{len(df):,}</span>
          </div>
          <div style="display:flex;justify-content:space-between;margin-bottom:5px;">
            <span style="color:#94a3b8;">🔴 High Risk</span>
            <span style="color:#ef4444;font-weight:700;">{n_high:,}</span>
          </div>
          <div style="display:flex;justify-content:space-between;margin-bottom:5px;">
            <span style="color:#94a3b8;">🟡 Medium Risk</span>
            <span style="color:#f59e0b;font-weight:700;">{n_med:,}</span>
          </div>
          <div style="display:flex;justify-content:space-between;">
            <span style="color:#94a3b8;">Avg Churn Prob</span>
            <span style="color:#a78bfa;font-weight:700;">{df['churn_probability'].mean()*100:.1f}%</span>
          </div>
        </div>
        """, unsafe_allow_html=True)
        st.divider()

    st.markdown('<div style="font-size:0.7rem;color:#475569;letter-spacing:1px;text-transform:uppercase;margin-bottom:8px;">Quick Questions</div>', unsafe_allow_html=True)
    suggestions = [
        "Who are my top 10 at-risk customers?",
        "How much revenue am I losing to churn?",
        "Compare churn rates by contract type",
        "Which customers are most frustrated?",
        "What retention strategy should I use?",
        "Show me fiber optic customers at risk",
        "What if I offer discounts to month-to-month customers?",
        "Give me a full churn statistics summary",
    ]
    for s in suggestions:
        if st.button(s, key=f"side_{s}", use_container_width=True):
            st.session_state.pending_q = s

    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.history  = []
        st.rerun()

    st.markdown("""
    <div style="font-size:0.7rem;color:#334155;margin-top:1rem;">
    <span class="pulse" style="color:#10b981;">●</span> LLaMA 3 running locally<br>
    Zero API cost · Private data stays local
    </div>
    """, unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────────────────────
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown("""
    <div style="margin-bottom:4px;">
      <span style="font-size:2.2rem;font-weight:900;
                   background:linear-gradient(135deg,#7c3aed,#ec4899,#06b6d4);
                   -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
        ChurnAI Assistant
      </span>
    </div>
    <div style="color:#64748b;font-size:0.88rem;letter-spacing:0.5px;">
      Ask anything about your customer churn data · Powered by RAG + LLaMA 3
    </div>
    """, unsafe_allow_html=True)


# ── Welcome message ───────────────────────────────────────────────────────────
if not st.session_state.messages:
    if df is not None:
        n_high = (df["risk_tier"]=="High").sum()
        rev    = df[df["risk_tier"]=="High"]["MonthlyCharges"].sum()
        welcome = (
            f"👋 Hello! I'm **ChurnAI**, your AI-powered customer intelligence assistant.\n\n"
            f"I've analysed **{len(df):,} customers** and found **{n_high:,} at high churn risk**, "
            f"representing **${rev:,.0f}/month** in revenue exposure.\n\n"
            f"Ask me anything — which customers are leaving, why they're leaving, "
            f"how much it's costing you, and exactly what to do about it."
        )
    else:
        welcome = "👋 Hi! I'm ChurnAI. Run `python train.py` first to load customer data, then I can help you analyse churn risk."

    st.session_state.messages.append({"role":"ai","content":welcome,"intent":"welcome"})


# ── Render chat history ───────────────────────────────────────────────────────
chat_container = st.container()

with chat_container:
    st.markdown('<div class="chat-wrap">', unsafe_allow_html=True)

    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f"""
            <div class="bubble-user">
              <div class="msg">{msg['content']}</div>
              <div class="avatar-user">👤</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            intent = msg.get("intent","")
            badge  = f'<div class="intent-badge">{intent.replace("_"," ")}</div>' if intent and intent != "welcome" else ""
            content = msg["content"].replace("\n","<br>").replace("**","<b>",1).replace("**","</b>",1)
            # Fix all bold
            import re
            content = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', msg["content"].replace("\n","<br>"))

            st.markdown(f"""
            <div class="bubble-ai">
              <div class="avatar-ai">🤖</div>
              <div class="msg">
                {badge}
                {content}
              </div>
            </div>
            """, unsafe_allow_html=True)

            # Show inline chart if available
            chart_data = msg.get("chart_data", {})
            if chart_data and df is not None:
                _render_inline_chart(chart_data, df) if False else None  # placeholder

    st.markdown('</div>', unsafe_allow_html=True)


# ── Inline chart renderer ─────────────────────────────────────────────────────
def render_chart(chart_data: dict, df: pd.DataFrame):
    """Render a compact inline Plotly chart based on the intent."""
    ctype = chart_data.get("type","")

    if ctype == "stats":
        tier_counts = df["risk_tier"].value_counts()
        fig = go.Figure(go.Pie(
            labels=tier_counts.index, values=tier_counts.values,
            marker=dict(colors=["#ef4444","#f59e0b","#10b981"],
                        line=dict(color="#030712",width=2)),
            hole=0.55, textinfo="label+percent",
            textfont=dict(size=10,color="#e2e8f0"),
        ))
        fig.update_layout(
            height=220, paper_bgcolor="rgba(0,0,0,0)",
            showlegend=False, font=dict(color="#e2e8f0"),
            margin=dict(t=10,b=10,l=10,r=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    elif ctype == "comparison":
        q = chart_data.get("question","")
        col = ("PaymentMethod" if "payment" in q.lower()
               else "InternetService" if "internet" in q.lower()
               else "Contract")
        grp = df.groupby(col)["churn_probability"].mean().sort_values(ascending=False) * 100
        fig = go.Figure(go.Bar(
            x=grp.index, y=grp.values,
            marker=dict(
                color=grp.values,
                colorscale=[[0,"#10b981"],[0.5,"#f59e0b"],[1,"#ef4444"]],
            ),
            text=[f"{v:.1f}%" for v in grp.values],
            textposition="outside",
        ))
        fig.update_layout(
            height=220, paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#e2e8f0"),
            margin=dict(t=10,b=40,l=10,r=10),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        )
        st.plotly_chart(fig, use_container_width=True)

    elif ctype == "revenue":
        high = df[df["risk_tier"]=="High"]
        med  = df[df["risk_tier"]=="Medium"]
        fig  = go.Figure(go.Bar(
            x=["High Risk","Medium Risk","Low Risk"],
            y=[high["MonthlyCharges"].sum(),
               med["MonthlyCharges"].sum() * 0.40,
               df[df["risk_tier"]=="Low"]["MonthlyCharges"].sum() * 0.05],
            marker_color=["#ef4444","#f59e0b","#10b981"],
            text=[f"${v:,.0f}" for v in [
                high["MonthlyCharges"].sum(),
                med["MonthlyCharges"].sum()*0.40,
                df[df["risk_tier"]=="Low"]["MonthlyCharges"].sum()*0.05
            ]],
            textposition="outside",
        ))
        fig.update_layout(
            height=200, paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#e2e8f0"),
            yaxis_title="Revenue at Risk ($)",
            margin=dict(t=10,b=10,l=10,r=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    elif ctype == "top_risk":
        n   = chart_data.get("n", 10)
        top = df.nlargest(n, "churn_probability")
        fig = go.Figure(go.Bar(
            x=top["churn_probability"]*100,
            y=top["customerID"],
            orientation="h",
            marker=dict(
                color=top["churn_probability"]*100,
                colorscale=[[0,"#f59e0b"],[1,"#ef4444"]],
            ),
            text=[f"{v:.0f}%" for v in top["churn_probability"]*100],
            textposition="outside",
        ))
        fig.update_layout(
            height=max(180, n*26), paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#e2e8f0"),
            xaxis_title="Churn Probability (%)",
            margin=dict(t=10,b=10,l=10,r=60),
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig, use_container_width=True)

    elif ctype == "sentiment" and "sentiment_score" in df.columns:
        top = df.nlargest(8, "sentiment_score")
        fig = go.Figure(go.Bar(
            x=top["sentiment_score"],
            y=top["customerID"],
            orientation="h",
            marker=dict(color="#ec4899",opacity=0.85),
        ))
        fig.update_layout(
            height=220, paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#e2e8f0"),
            xaxis_title="Frustration Score (BERT)",
            margin=dict(t=10,b=10,l=10,r=10),
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig, use_container_width=True)


# ── Suggestion chips (above input) ────────────────────────────────────────────
st.markdown('<hr style="border-color:rgba(124,58,237,0.15);margin:10px 0;"/>', unsafe_allow_html=True)

chip_questions = [
    "Who are my top 10 at-risk customers?",
    "How much revenue am I losing?",
    "Compare churn by contract type",
    "Which customers are most frustrated?",
    "Best retention strategy?",
    "Fiber optic risk breakdown",
]

chip_cols = st.columns(len(chip_questions))
for i, (col, q) in enumerate(zip(chip_cols, chip_questions)):
    with col:
        if st.button(q, key=f"chip_{i}", use_container_width=True):
            st.session_state.pending_q = q


# ── Input row ─────────────────────────────────────────────────────────────────
input_col, btn_col = st.columns([6, 1])
with input_col:
    user_input = st.text_input(
        "Ask ChurnAI anything about your customers...",
        key="chat_input",
        placeholder="e.g. Who are my top 10 at-risk customers? · How much am I losing? · What should I do?",
        label_visibility="collapsed",
    )
with btn_col:
    send_clicked = st.button("Send ➤", type="primary", use_container_width=True)


# ── Process message ───────────────────────────────────────────────────────────
question = None
if send_clicked and user_input.strip():
    question = user_input.strip()
elif st.session_state.pending_q:
    question = st.session_state.pending_q
    st.session_state.pending_q = None

if question:
    # Add user message
    st.session_state.messages.append({"role":"user","content":question})

    # Show typing indicator + get response
    with st.spinner("🤖 ChurnAI is thinking..."):
        answer, intent, chart_data = ask(question, st.session_state.history)

    # Add to history for multi-turn context
    st.session_state.history.append({"q": question, "a": answer})

    # Add AI response
    st.session_state.messages.append({
        "role":       "ai",
        "content":    answer,
        "intent":     intent,
        "chart_data": chart_data,
    })

    # Render the chart immediately after response
    if chart_data and df is not None:
        render_chart(chart_data, df)

    st.rerun()

# Render charts for existing messages (on reload)
for msg in st.session_state.messages:
    if msg["role"] == "ai" and msg.get("chart_data") and df is not None:
        # Only render chart for the LAST AI message to avoid duplication
        if msg == [m for m in st.session_state.messages if m["role"]=="ai"][-1]:
            render_chart(msg.get("chart_data",{}), df)
            break
