import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.helper_functions import (
    load_model, load_data,
    build_input_df, predict,
    get_feature_importances, get_price_estimate, build_explanation,
    CUT_ORDER, COLOR_ORDER, CLARITY_ORDER,
    CATEGORY_COLORS, NUMERIC_FEATURES,
)
from utils.scoring import calculate_investment_score, get_risk_level, get_recommendation
from utils.recommendations import get_buyer_recommendation, PURPOSES

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ProDiamond Intelligence",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Inter:wght@300;400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.hero { text-align: center; padding: 2rem 0 0.5rem; }
.hero h1 {
    font-family: 'Playfair Display', serif;
    font-size: 3.2rem;
    background: linear-gradient(135deg, #C9A84C, #f0e6ff, #C9A84C);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.hero .tagline {
    color: #707090;
    font-size: 0.9rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-top: 0.3rem;
}

.lbl {
    color: #C9A84C;
    font-size: 0.68rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    font-weight: 600;
    margin-bottom: 0.4rem;
}

.card {
    background: #16162a;
    border: 1px solid #2e2e44;
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 0.8rem;
}
.card-gold { border-color: #C9A84C55; background: linear-gradient(145deg,#1a1510,#16162a); }

.result-card {
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    font-family: 'Playfair Display', serif;
    box-shadow: 0 8px 40px rgba(0,0,0,0.35);
    margin: 1rem 0;
}
.score-num {
    font-family: 'Playfair Display', serif;
    font-size: 5.5rem;
    font-weight: 700;
    line-height: 1;
    background: linear-gradient(135deg, #C9A84C, #f0e6ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.badge {
    display: inline-block;
    padding: 0.35rem 1.1rem;
    border-radius: 50px;
    font-size: 0.85rem;
    font-weight: 600;
    letter-spacing: 0.06em;
}
.metric-box {
    background: #16162a;
    border: 1px solid #2e2e44;
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
}
.metric-val { font-family:'Playfair Display',serif; font-size:1.8rem; color:#C9A84C; }
.metric-lbl { color:#606080; font-size:0.74rem; letter-spacing:0.1em; text-transform:uppercase; }

hr { border-color: #2a2a3a; margin: 1.2rem 0; }
</style>
""", unsafe_allow_html=True)

# ── Cached resource loading ────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def _load_model():
    return load_model()

@st.cache_data(show_spinner=False)
def _load_data():
    return load_data()

model, model_err = _load_model()
df, data_err     = _load_data()
df_stats         = df[NUMERIC_FEATURES].describe() if df is not None else None
importances      = get_feature_importances(model) if model else {}

# ── Hero ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>💎 ProDiamond Intelligence</h1>
  <div class="tagline">AI-Powered Diamond Valuation · Investment · Market Insights</div>
</div>
""", unsafe_allow_html=True)
st.markdown("---")

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💎  Price Prediction",
    "📈  Investment Score",
    "📊  Market Insights",
    "🛒  Buyer Recommendation",
    "ℹ️  About",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — PRICE PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    if model_err:
        st.warning(f"**Model unavailable:** {model_err}")

    st.markdown('<p class="lbl">Diamond Specifications</p>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        carat = st.number_input("Carat",      min_value=0.2,  max_value=5.0,  value=1.0, step=0.01, help="Weight of the diamond (0.2–5.0)")
        depth = st.number_input("Depth %",    min_value=55.0, max_value=65.0, value=61.0, step=0.1,  help="Total depth percentage")
    with c2:
        table = st.number_input("Table %",    min_value=50.0, max_value=70.0, value=57.0, step=0.1,  help="Width of the top facet vs widest point")
        x     = st.number_input("Length x mm",min_value=0.7,  max_value=37.3, value=6.5, step=0.01)
    with c3:
        y = st.number_input("Width y mm",     min_value=0.7,  max_value=37.4, value=6.5, step=0.01)
        z = st.number_input("Height z mm",    min_value=0.4,  max_value=29.9, value=4.0, step=0.01)

    c4, c5, c6 = st.columns(3)
    with c4:
        cut     = st.selectbox("Cut",     CUT_ORDER,     index=4, help="Fair → Ideal")
    with c5:
        color   = st.selectbox("Color",   COLOR_ORDER,   index=3, help="D (best) → J (worst)")
    with c6:
        clarity = st.selectbox("Clarity", CLARITY_ORDER, index=4, help="IF (best) → I1 (worst)")

    st.markdown("---")
    analyse = st.button("✦  Analyse Diamond", use_container_width=True, type="primary")

    if analyse:
        if model is None:
            st.error("Model not loaded — see warning above.")
        elif x <= 0 or y <= 0 or z <= 0:
            st.error("Dimensions x, y, z must all be greater than 0.")
        else:
            try:
                input_df = build_input_df(carat, depth, table, x, y, z, cut, color, clarity)
                prediction, probs = predict(model, input_df)
                est_price = get_price_estimate(probs)

                # Persist to session state for Tab 2
                st.session_state["inputs"]     = dict(carat=carat, depth=depth, table=table,
                                                       x=x, y=y, z=z, cut=cut, color=color, clarity=clarity)
                st.session_state["prediction"] = (prediction, probs)

                # ── Result card ──────────────────────────────────────────────
                col_hex = CATEGORY_COLORS.get(prediction, "#888")
                icons   = {"Cheap": "🟡", "Medium": "🔵", "Expensive": "💎"}
                ranges  = {"Cheap": "< $2,000", "Medium": "$2,000 – $6,000", "Expensive": "> $6,000"}

                st.markdown(
                    f'<div class="result-card" style="background:{col_hex}18;border:1.5px solid {col_hex};">'
                    f'<div style="font-size:0.75rem;color:#888;letter-spacing:.12em;text-transform:uppercase;">Predicted Category</div>'
                    f'<div style="font-size:2rem;margin:.4rem 0;">{icons.get(prediction,"")}  {prediction}</div>'
                    f'<div style="color:#aaa;font-size:1rem;">{ranges.get(prediction,"")}</div>'
                    f'<div style="margin-top:1rem;font-size:1.1rem;color:#C9A84C;">Estimated Price: ~${est_price:,}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                # ── Confidence bars ──────────────────────────────────────────
                st.markdown('<p class="lbl" style="margin-top:1rem;">Confidence Breakdown</p>', unsafe_allow_html=True)
                for cat, prob in sorted(probs.items(), key=lambda kv: -kv[1]):
                    st.progress(float(prob), text=f"{cat}: {prob:.1%}")

                # ── AI Explanation ───────────────────────────────────────────
                if importances and df_stats is not None:
                    st.markdown("---")
                    st.markdown('<p class="lbl">AI Valuation Explanation</p>', unsafe_allow_html=True)

                    # Feature importance bar chart
                    imp_df = pd.DataFrame(importances.items(), columns=["Feature", "Importance"])
                    imp_df["Importance %"] = (imp_df["Importance"] * 100).round(1)
                    fig = px.bar(
                        imp_df.sort_values("Importance %"),
                        x="Importance %", y="Feature", orientation="h",
                        color="Importance %",
                        color_continuous_scale=[[0, "#1a1a2e"], [1, "#C9A84C"]],
                        template="plotly_dark",
                        title="What drives diamond prices in this model",
                    )
                    fig.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        coloraxis_showscale=False,
                        margin=dict(l=0, r=0, t=40, b=0),
                        height=280,
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    # Natural language bullets
                    bullets = build_explanation(input_df, importances, df_stats)
                    for b in bullets:
                        st.markdown(f"- {b}")

                    # Overall quality verdict
                    premium_cuts     = {"Ideal", "Premium"}
                    premium_clarity  = {"IF", "VVS1", "VVS2", "VS1"}
                    premium_colors   = {"D", "E", "F"}
                    premium_count    = sum([
                        cut     in premium_cuts,
                        clarity in premium_clarity,
                        color   in premium_colors,
                        carat   >= 2.0,
                    ])
                    verdict = (
                        "💎 **Premium Profile** — this diamond scores high across all quality dimensions."
                        if premium_count >= 3 else
                        "✦ **Average Profile** — solid quality with room for improvement in some areas."
                        if premium_count >= 1 else
                        "◇ **Entry Profile** — a budget-tier diamond; quality grades are on the lower end."
                    )
                    st.info(verdict)

            except Exception as e:
                st.error(f"Prediction failed: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — INVESTMENT SCORE
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<p class="lbl">Investment Intelligence</p>', unsafe_allow_html=True)
    st.markdown("Run a prediction in **Price Prediction** tab first, or enter specifications below.")

    # Pre-fill from session state if available
    saved = st.session_state.get("inputs", {})
    with st.expander("Diamond Specifications", expanded=("prediction" not in st.session_state)):
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            s_carat   = st.number_input("Carat",        min_value=0.2, max_value=5.0,  value=float(saved.get("carat", 1.0)),  step=0.01,  key="s_carat")
            s_cut     = st.selectbox("Cut",    CUT_ORDER,     index=CUT_ORDER.index(saved.get("cut","Ideal")),         key="s_cut")
        with sc2:
            s_color   = st.selectbox("Color",  COLOR_ORDER,   index=COLOR_ORDER.index(saved.get("color","G")),         key="s_color")
            s_clarity = st.selectbox("Clarity",CLARITY_ORDER, index=CLARITY_ORDER.index(saved.get("clarity","VS1")),   key="s_clarity")
        with sc3:
            s_depth = st.number_input("Depth %",  min_value=55.0, max_value=65.0, value=float(saved.get("depth",61.0)), step=0.1, key="s_depth")
            s_table = st.number_input("Table %",  min_value=50.0, max_value=70.0, value=float(saved.get("table",57.0)), step=0.1, key="s_table")
            s_x     = st.number_input("x mm",     min_value=0.7,  max_value=37.3, value=float(saved.get("x",6.5)),     step=0.01,key="s_x")
            s_y     = st.number_input("y mm",     min_value=0.7,  max_value=37.4, value=float(saved.get("y",6.5)),     step=0.01,key="s_y")
            s_z     = st.number_input("z mm",     min_value=0.4,  max_value=29.9, value=float(saved.get("z",4.0)),     step=0.01,key="s_z")

    score_btn = st.button("📈  Calculate Investment Score", use_container_width=True, type="primary")

    if score_btn:
        if model is None:
            st.error("Model not loaded. Cannot compute score.")
        else:
            try:
                inp_df = build_input_df(s_carat, s_depth, s_table, s_x, s_y, s_z, s_cut, s_color, s_clarity)
                _, s_probs = predict(model, inp_df)
                score, breakdown = calculate_investment_score(s_carat, s_cut, s_color, s_clarity, s_probs)
                risk_label, risk_color, risk_icon = get_risk_level(score)
                rec_label, rec_color, rec_text    = get_recommendation(score)

                # Score gauge
                gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=score,
                    number={"font": {"size": 48, "color": "#C9A84C", "family": "Playfair Display"}},
                    title={"text": "Investment Score", "font": {"color": "#aaa", "size": 14}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#444", "tickwidth": 1},
                        "bar":  {"color": "#C9A84C", "thickness": 0.25},
                        "bgcolor": "rgba(0,0,0,0)",
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0,  40], "color": "#2d0808"},
                            {"range": [40, 65], "color": "#2d2810"},
                            {"range": [65,100], "color": "#0d2d1a"},
                        ],
                        "threshold": {"line": {"color": "#C9A84C", "width": 3}, "value": score},
                    },
                ))
                gauge.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=280,
                    margin=dict(l=20, r=20, t=40, b=10),
                )
                g_col, info_col = st.columns([1.2, 1])
                with g_col:
                    st.plotly_chart(gauge, use_container_width=True)
                with info_col:
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown(
                        f'<div class="card card-gold" style="text-align:center;">'
                        f'<div class="lbl">Risk Level</div>'
                        f'<div style="font-size:1.3rem;color:{risk_color};font-weight:600;">{risk_icon} {risk_label}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f'<div class="card card-gold" style="text-align:center;">'
                        f'<div class="lbl">Recommendation</div>'
                        f'<div style="font-size:1.3rem;color:{rec_color};font-weight:600;">{rec_label}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                # Score breakdown bar chart
                st.markdown("---")
                st.markdown('<p class="lbl">Score Breakdown</p>', unsafe_allow_html=True)
                bd_df = pd.DataFrame(breakdown.items(), columns=["Component", "Points"])
                bd_df["Max"] = [50, 15, 10, 10, 15]
                fig2 = go.Figure()
                fig2.add_trace(go.Bar(
                    x=bd_df["Component"], y=bd_df["Max"],
                    name="Max Possible", marker_color="#2e2e44", opacity=0.6,
                ))
                fig2.add_trace(go.Bar(
                    x=bd_df["Component"], y=bd_df["Points"],
                    name="Your Score", marker_color="#C9A84C",
                ))
                fig2.update_layout(
                    barmode="overlay",
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    legend=dict(orientation="h", y=1.1),
                    margin=dict(l=0, r=0, t=10, b=0),
                    height=260,
                    yaxis_title="Points",
                )
                st.plotly_chart(fig2, use_container_width=True)

                # Written explanation
                st.info(f"**{rec_label}:** {rec_text}")

            except Exception as e:
                st.error(f"Scoring failed: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — MARKET INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    if data_err:
        st.warning(f"**Dataset unavailable:** {data_err}")
    else:
        # ── KPI row ─────────────────────────────────────────────────────────
        st.markdown('<p class="lbl">Market Overview</p>', unsafe_allow_html=True)
        k1, k2, k3, k4 = st.columns(4)
        kpis = [
            ("Total Diamonds",  f"{len(df):,}"),
            ("Avg Price",       f"${df['price'].mean():,.0f}"),
            ("Price Range",     f"${df['price'].min():,} – ${df['price'].max():,}"),
            ("Avg Carat",       f"{df['carat'].mean():.2f} ct"),
        ]
        for col, (lbl, val) in zip([k1, k2, k3, k4], kpis):
            col.markdown(
                f'<div class="metric-box"><div class="metric-val">{val}</div>'
                f'<div class="metric-lbl">{lbl}</div></div>',
                unsafe_allow_html=True,
            )

        # ── Filters ─────────────────────────────────────────────────────────
        st.markdown("---")
        st.markdown('<p class="lbl">Filters</p>', unsafe_allow_html=True)
        f1, f2, f3 = st.columns(3)
        sel_cut     = f1.multiselect("Cut",     CUT_ORDER,     default=CUT_ORDER)
        sel_color   = f2.multiselect("Color",   COLOR_ORDER,   default=COLOR_ORDER)
        sel_clarity = f3.multiselect("Clarity", CLARITY_ORDER, default=CLARITY_ORDER)

        fdf = df[
            df["cut"].isin(sel_cut) &
            df["color"].isin(sel_color) &
            df["clarity"].isin(sel_clarity)
        ]

        if fdf.empty:
            st.warning("No diamonds match the selected filters.")
        else:
            st.caption(f"Showing {len(fdf):,} of {len(df):,} diamonds")

            ch1, ch2 = st.columns(2)

            # 1. Average price by cut
            with ch1:
                avg_cut = (
                    fdf.groupby("cut")["price"].mean()
                    .reindex(CUT_ORDER).reset_index()
                )
                avg_cut.columns = ["Cut", "Avg Price"]
                fig_cut = px.bar(
                    avg_cut, x="Cut", y="Avg Price",
                    color="Avg Price",
                    color_continuous_scale=[[0,"#1a1a2e"],[1,"#C9A84C"]],
                    template="plotly_dark",
                    title="Average Price by Cut",
                )
                fig_cut.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                      coloraxis_showscale=False, margin=dict(l=0,r=0,t=40,b=0), height=320)
                st.plotly_chart(fig_cut, use_container_width=True)

            # 2. Average price by clarity
            with ch2:
                avg_clar = (
                    fdf.groupby("clarity")["price"].mean()
                    .reindex(CLARITY_ORDER).reset_index()
                )
                avg_clar.columns = ["Clarity", "Avg Price"]
                fig_clar = px.bar(
                    avg_clar, x="Clarity", y="Avg Price",
                    color="Avg Price",
                    color_continuous_scale=[[0,"#1a1a2e"],[1,"#C9A84C"]],
                    template="plotly_dark",
                    title="Average Price by Clarity",
                )
                fig_clar.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                       coloraxis_showscale=False, margin=dict(l=0,r=0,t=40,b=0), height=320)
                st.plotly_chart(fig_clar, use_container_width=True)

            ch3, ch4 = st.columns(2)

            # 3. Carat vs Price scatter
            with ch3:
                sample = fdf.sample(min(3000, len(fdf)), random_state=42)
                fig_sc = px.scatter(
                    sample, x="carat", y="price", color="cut",
                    category_orders={"cut": CUT_ORDER},
                    color_discrete_sequence=px.colors.sequential.Plasma_r,
                    template="plotly_dark",
                    title="Carat vs Price",
                    labels={"carat": "Carat", "price": "Price ($)"},
                    opacity=0.55,
                )
                fig_sc.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                     margin=dict(l=0,r=0,t=40,b=0), height=320)
                st.plotly_chart(fig_sc, use_container_width=True)

            # 4. Price distribution
            with ch4:
                fig_hist = px.histogram(
                    fdf, x="price", nbins=60,
                    color_discrete_sequence=["#C9A84C"],
                    template="plotly_dark",
                    title="Price Distribution",
                    labels={"price": "Price ($)"},
                )
                fig_hist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                       margin=dict(l=0,r=0,t=40,b=0), height=320)
                st.plotly_chart(fig_hist, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — BUYER RECOMMENDATION
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<p class="lbl">Smart Buyer Advisor</p>', unsafe_allow_html=True)
    st.markdown("Tell us your budget and goal — we'll recommend the ideal diamond profile.")

    b1, b2 = st.columns(2)
    budget  = b1.number_input("Your Budget ($)", min_value=200, max_value=100_000,
                               value=3_000, step=100)
    purpose = b2.selectbox("Purpose", PURPOSES, index=0)

    rec_btn = st.button("🛒  Find My Diamond", use_container_width=True, type="primary")

    if rec_btn:
        rec = get_buyer_recommendation(budget, purpose, df)
        if not rec:
            st.error("Could not generate a recommendation. Please adjust your budget or purpose.")
        else:
            source_tag = "📊 Data-driven" if rec.get("source") == "data-driven" else "📋 Expert rule-based"
            st.markdown(
                f'<div class="card card-gold">'
                f'<div class="lbl">Recommended Diamond Profile  <span style="color:#666;font-size:0.65rem;">— {source_tag}</span></div>'
                f'<div style="display:flex;gap:2rem;flex-wrap:wrap;margin:0.8rem 0;">'
                f'  <div><div class="lbl">Cut</div><div style="font-size:1.3rem;color:#e8e8f0;font-family:Playfair Display,serif;">{rec["cut"]}</div></div>'
                f'  <div><div class="lbl">Color</div><div style="font-size:1.3rem;color:#e8e8f0;font-family:Playfair Display,serif;">{rec["color"]}</div></div>'
                f'  <div><div class="lbl">Clarity</div><div style="font-size:1.3rem;color:#e8e8f0;font-family:Playfair Display,serif;">{rec["clarity"]}</div></div>'
                f'  <div><div class="lbl">Est. Price Range</div><div style="font-size:1.3rem;color:#C9A84C;font-family:Playfair Display,serif;">{rec["price_range"]}</div></div>'
                f'</div>'
                f'<hr style="border-color:#2a2a3a;margin:.8rem 0;">'
                f'<div style="color:#b0b0c8;font-size:0.95rem;">✦  {rec["note"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            # Show matching diamonds from dataset
            if df is not None:
                lo = budget * 0.7
                hi = budget * 1.3
                matches = df[
                    (df["cut"]     == rec["cut"]) &
                    (df["color"]   == rec["color"]) &
                    (df["clarity"] == rec["clarity"]) &
                    (df["price"]   >= lo) &
                    (df["price"]   <= hi)
                ].head(10)

                if not matches.empty:
                    st.markdown('<p class="lbl" style="margin-top:1rem;">Matching Diamonds from Dataset</p>', unsafe_allow_html=True)
                    disp = matches[["carat","cut","color","clarity","depth","table","price"]].copy()
                    disp["price"] = disp["price"].apply(lambda v: f"${v:,.0f}")
                    st.dataframe(disp, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — ABOUT
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    a1, a2 = st.columns([2, 1])
    with a1:
        st.markdown("""
### 💎 ProDiamond Intelligence

ProDiamond is an AI-powered diamond valuation and investment platform that goes beyond
simple price prediction. It combines machine learning, transparent scoring formulas,
and real market data to help users make smarter diamond decisions.

**What it does**
- Classifies any diamond into Cheap / Medium / Expensive with probability confidence
- Estimates a price point using probability-weighted category midpoints
- Explains predictions using model feature importances and dataset comparisons
- Scores investment potential (0–100) across five transparent dimensions
- Visualises real market trends from 53,940 diamonds
- Recommends the best diamond profile for any budget and purpose

**ML Model**
- Algorithm: Random Forest Classifier (tuned via RandomizedSearchCV)
- Accuracy: ~88% on a held-out test set of 10,788 diamonds
- Pipeline: StandardScaler (numeric) + OneHotEncoder (categorical) → RF
- Best params: `n_estimators=100`, `max_depth=8`, `min_samples_split=5`

**Tech Stack**
| Layer | Technology |
|-------|-----------|
| App | Streamlit |
| ML | scikit-learn |
| Charts | Plotly |
| Data | pandas / numpy |
| Serialisation | joblib |
""")

    with a2:
        st.markdown('<p class="lbl">Project Stats</p>', unsafe_allow_html=True)
        stats = [
            ("Model Accuracy", "~88%"),
            ("Training Samples", "43,152"),
            ("Features", "9"),
            ("Price Categories", "3"),
        ]
        for lbl, val in stats:
            st.markdown(
                f'<div class="metric-box" style="margin-bottom:.6rem;">'
                f'<div class="metric-val">{val}</div>'
                f'<div class="metric-lbl">{lbl}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.markdown(
        "<div style='text-align:center;color:#444;font-size:0.78rem;'>"
        "ProDiamond Intelligence · Random Forest · Streamlit · Built for GitHub & Streamlit Cloud"
        "</div>",
        unsafe_allow_html=True,
    )
