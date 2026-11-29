"""
PKR/USD Currency Hedging Decision Tool
Multinational Financial Management (MG-4040) - Final Project

Run with:  streamlit run hedging_app.py
"""

import math
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="PKR/USD Hedging Decision Tool", page_icon="💱", layout="wide")


# ----------------------------------------------------------------------
# FINANCE FUNCTIONS
# ----------------------------------------------------------------------
def norm_cdf(x):
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def forward_rate(spot, r_pkr, r_usd, days):
    """Forward rate from Interest Rate Parity (simple interest).
    F = S * (1 + r_domestic * T) / (1 + r_foreign * T)
    Rate is quoted as PKR per 1 USD."""
    t = days / 365
    return spot * (1 + r_pkr * t) / (1 + r_usd * t)


def garman_kohlhagen(spot, strike, r_dom, r_for, vol, days, option_type):
    """Price of a European FX option (Black-Scholes adapted for currencies).
    Returns premium in PKR per 1 USD.
    option_type: 'call' (right to BUY USD) or 'put' (right to SELL USD)."""
    t = days / 365
    if t <= 0 or vol <= 0:
        intrinsic = max(spot - strike, 0) if option_type == "call" else max(strike - spot, 0)
        return intrinsic
    d1 = (math.log(spot / strike) + (r_dom - r_for + 0.5 * vol**2) * t) / (vol * math.sqrt(t))
    d2 = d1 - vol * math.sqrt(t)
    disc_dom = math.exp(-r_dom * t)
    disc_for = math.exp(-r_for * t)
    if option_type == "call":
        return spot * disc_for * norm_cdf(d1) - strike * disc_dom * norm_cdf(d2)
    return strike * disc_dom * norm_cdf(-d2) - spot * disc_for * norm_cdf(-d1)


def simulate_future_spot(spot, drift, vol, days, n, seed=42):
    """Simulate the PKR/USD rate on the payment date (Geometric Brownian Motion)."""
    rng = np.random.default_rng(seed)
    t = days / 365
    z = rng.standard_normal(n)
    return spot * np.exp((drift - 0.5 * vol**2) * t + vol * math.sqrt(t) * z)


def strategy_outcomes(is_importer, amount, s_t, fwd, strike, premium_per_usd, r_pkr, days):
    """PKR outcome of each strategy for every simulated future spot rate.
    Importer: outcome = total PKR COST (lower is better).
    Exporter: outcome = total PKR RECEIPT (higher is better)."""
    t = days / 365
    premium_fv = premium_per_usd * amount * (1 + r_pkr * t)  # premium paid today, valued at maturity

    unhedged = amount * s_t
    forward = np.full_like(s_t, amount * fwd)
    if is_importer:
        option = amount * np.minimum(s_t, strike) + premium_fv  # call option caps the cost
    else:
        option = amount * np.maximum(s_t, strike) - premium_fv  # put option floors the receipt
    return {"Unhedged": unhedged, "Forward contract": forward, "Currency option": option}


def summarize(outcomes, is_importer, confidence):
    rows = []
    for name, x in outcomes.items():
        if is_importer:
            worst = np.percentile(x, confidence * 100)       # high cost is bad
        else:
            worst = np.percentile(x, (1 - confidence) * 100)  # low receipt is bad
        rows.append({
            "Strategy": name,
            "Expected outcome (PKR)": x.mean(),
            "Std deviation (PKR)": x.std(),
            f"Worst case @ {int(confidence*100)}% (PKR)": worst,
        })
    return pd.DataFrame(rows).set_index("Strategy")


def pkr(x):
    return f"PKR {x:,.0f}"


# ----------------------------------------------------------------------
# SIDEBAR - INPUTS
# ----------------------------------------------------------------------
st.sidebar.header("1. The transaction")
deal_type = st.sidebar.radio(
    "Who are you?",
    ["Importer (must PAY USD)", "Exporter (will RECEIVE USD)"],
)
is_importer = deal_type.startswith("Importer")
amount = st.sidebar.number_input("Amount (USD)", min_value=1_000, value=500_000, step=10_000)
days = st.sidebar.slider("Days until payment/receipt", 30, 365, 90, step=15)

st.sidebar.header("2. Market data")
st.sidebar.caption("Defaults are placeholders. Replace them with today's real figures (SBP / Investing.com).")
spot = st.sidebar.number_input("Spot rate (PKR per USD)", min_value=1.0, value=280.0, step=0.5)
r_pkr = st.sidebar.number_input("PKR interest rate (% p.a.)", min_value=0.0, value=11.0, step=0.25) / 100
r_usd = st.sidebar.number_input("USD interest rate (% p.a.)", min_value=0.0, value=4.5, step=0.25) / 100

st.sidebar.header("3. Risk assumptions")
uploaded = st.sidebar.file_uploader(
    "Optional: upload historical rates (CSV with columns Date, Rate)", type="csv"
)
default_vol = 8.0
if uploaded is not None:
    try:
        hist = pd.read_csv(uploaded)
        hist.columns = [c.strip().title() for c in hist.columns]
        hist["Date"] = pd.to_datetime(hist["Date"])
        hist = hist.sort_values("Date")
        rets = np.log(hist["Rate"] / hist["Rate"].shift(1)).dropna()
        default_vol = float(round(rets.std() * math.sqrt(252) * 100, 2))
        st.sidebar.success(f"Volatility calculated from your data: {default_vol}%")
    except Exception:
        st.sidebar.error("Could not read the file. It needs 'Date' and 'Rate' columns.")
        hist = None
else:
    hist = None

vol = st.sidebar.number_input("Exchange rate volatility (% p.a.)", min_value=0.5, value=default_vol, step=0.5) / 100
drift = st.sidebar.number_input(
    "Expected PKR depreciation (% p.a.)", value=8.0, step=0.5,
    help="Your forecast of how fast the rupee weakens against the dollar per year."
) / 100
strike_pct = st.sidebar.slider(
    "Option strike vs forward rate (%)", -5.0, 5.0, 0.0, step=0.5,
    help="0% = strike equals the forward rate. For an importer, a higher strike = cheaper option but less protection."
)
confidence = st.sidebar.selectbox("Confidence level for worst case", [0.90, 0.95, 0.99], index=1,
                                  format_func=lambda x: f"{int(x*100)}%")
risk_aversion = st.sidebar.select_slider(
    "How risk-averse is the company?", options=["Low", "Medium", "High"], value="Medium"
)
n_sims = st.sidebar.select_slider("Number of simulations", options=[1_000, 5_000, 10_000, 50_000], value=10_000)

# ----------------------------------------------------------------------
# CALCULATIONS
# ----------------------------------------------------------------------
fwd = forward_rate(spot, r_pkr, r_usd, days)
strike = fwd * (1 + strike_pct / 100)
opt_type = "call" if is_importer else "put"
premium = garman_kohlhagen(spot, strike, r_pkr, r_usd, vol, days, opt_type)

s_t = simulate_future_spot(spot, drift, vol, days, n_sims)
outcomes = strategy_outcomes(is_importer, amount, s_t, fwd, strike, premium, r_pkr, days)
summary = summarize(outcomes, is_importer, confidence)

lam = {"Low": 0.25, "Medium": 1.0, "High": 2.0}[risk_aversion]
worst_col = summary.columns[2]
if is_importer:
    # lower score = better (cost + penalty for risk)
    score = summary["Expected outcome (PKR)"] + lam * summary["Std deviation (PKR)"]
    best = score.idxmin()
else:
    # higher score = better (receipt - penalty for risk)
    score = summary["Expected outcome (PKR)"] - lam * summary["Std deviation (PKR)"]
    best = score.idxmax()

# ----------------------------------------------------------------------
# MAIN PAGE
# ----------------------------------------------------------------------
st.title("💱 PKR/USD Currency Hedging Decision Tool")
st.caption("Compare unhedged, forward and option strategies, simulate thousands of exchange rate scenarios, "
           "and get a recommendation.")

role_text = "pay" if is_importer else "receive"
st.info(f"**Situation:** The company will **{role_text} USD {amount:,.0f}** in **{days} days**. "
        f"Today's spot rate is **{spot:,.2f} PKR/USD**.")

tab1, tab2, tab3, tab4 = st.tabs(["📌 Recommendation", "📊 Strategy comparison", "🎲 Scenario analysis", "📚 How it works"])

# ---------------- Tab 1 ----------------
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Forward rate (from IRP)", f"{fwd:,.2f}", f"{(fwd/spot-1)*100:+.2f}% vs spot")
    c2.metric(f"Option strike ({'call' if is_importer else 'put'})", f"{strike:,.2f}")
    c3.metric("Option premium", f"{premium:,.2f} PKR/USD", f"{pkr(premium*amount)} total")

    st.subheader("✅ Recommended strategy")
    st.success(f"### {best}")

    # Build the explanation
    exp_best = summary.loc[best, "Expected outcome (PKR)"]
    exp_un = summary.loc["Unhedged", "Expected outcome (PKR)"]
    worst_best = summary.loc[best, worst_col]
    worst_un = summary.loc["Unhedged", worst_col]
    if is_importer:
        diff_exp = exp_un - exp_best      # positive = hedging saves money on average
        diff_worst = worst_un - worst_best
        word = "cost"
    else:
        diff_exp = exp_best - exp_un
        diff_worst = worst_best - worst_un
        word = "receipts"

    if best == "Unhedged":
        msg = (f"With a **{risk_aversion.lower()}** risk appetite, staying unhedged gives the best risk-adjusted result. "
               f"Hedging costs more on average than the protection it provides under your assumptions.")
    else:
        msg = (f"With a **{risk_aversion.lower()}** risk appetite, **{best.lower()}** gives the best risk-adjusted result. "
               f"Compared with staying unhedged, the average PKR {word} changes by **{pkr(abs(diff_exp))}** "
               f"({'better' if diff_exp > 0 else 'worse'} on average), and the {int(confidence*100)}% worst case improves by "
               f"**{pkr(diff_worst)}**." if diff_worst > 0 else
               f"With a **{risk_aversion.lower()}** risk appetite, **{best.lower()}** gives the best risk-adjusted result.")
    st.write(msg)

    st.markdown("**Risk-adjusted score by strategy** (the winner is highlighted above)")
    score_df = score.rename("Score (PKR)").to_frame()
    score_df["Score (PKR)"] = score_df["Score (PKR)"].map(pkr)
    st.dataframe(score_df)
    st.caption("Importer: score = expected cost + risk penalty (lower is better). "
               "Exporter: score = expected receipt - risk penalty (higher is better).")

# ---------------- Tab 2 ----------------
with tab2:
    st.subheader("Strategy comparison (simulated results)")
    show = summary.copy()
    for col in show.columns:
        show[col] = show[col].map(pkr)
    st.dataframe(show)

    st.markdown("**Distribution of outcomes**")
    all_vals = np.concatenate(list(outcomes.values()))
    bins = np.linspace(np.percentile(all_vals, 0.5), np.percentile(all_vals, 99.5), 41)
    centers = (bins[:-1] + bins[1:]) / 2
    dist = pd.DataFrame({name: np.histogram(x, bins=bins)[0] / len(x) * 100 for name, x in outcomes.items()},
                        index=np.round(centers / 1e6, 1))
    dist.index.name = "Total PKR (millions)"
    st.line_chart(dist)
    st.caption("The forward contract is a single vertical spike in theory (certain outcome), so it may appear as a "
               "single point. The unhedged line is wide: that width is your risk.")

# ---------------- Tab 3 ----------------
with tab3:
    st.subheader("What if the rupee moves? (scenario table)")
    moves = [-10, -5, 0, 5, 10, 15, 20, 30]
    rows = []
    for m in moves:
        st_rate = spot * (1 + m / 100)
        o = strategy_outcomes(is_importer, amount, np.array([st_rate]), fwd, strike, premium, r_pkr, days)
        rows.append({
            "PKR change vs spot": f"{m:+d}%",
            "Future spot": round(st_rate, 2),
            "Unhedged": float(o["Unhedged"][0]),
            "Forward contract": float(o["Forward contract"][0]),
            "Currency option": float(o["Currency option"][0]),
        })
    scen = pd.DataFrame(rows)
    st.caption("Positive % = the rupee weakens (more PKR per USD). Values are total PKR " +
               ("cost (lower is better)." if is_importer else "receipts (higher is better)."))
    st.dataframe(scen.style.format({"Future spot": "{:,.2f}", "Unhedged": "{:,.0f}",
                                    "Forward contract": "{:,.0f}", "Currency option": "{:,.0f}"}),
                 hide_index=True)

    chart_df = scen.set_index("Future spot")[["Unhedged", "Forward contract", "Currency option"]]
    st.line_chart(chart_df)
    st.caption("Look for the lines: unhedged moves with the rate, the forward is flat, and the option is flat on one side "
               "and follows the market on the other.")

    if hist is not None:
        st.subheader("Your uploaded historical rate")
        st.line_chart(hist.set_index("Date")["Rate"])

# ---------------- Tab 4 ----------------
with tab4:
    st.subheader("Concepts used from the course")
    st.markdown("""
**1. Interest Rate Parity (forward rate)**
`F = S × (1 + r_PKR × T) / (1 + r_USD × T)`
Because Pakistani interest rates are higher than US rates, the forward rate is higher than spot (the rupee trades at a forward discount).

**2. Forward contract hedge**
Lock a rate today. The outcome is certain, but you give up any benefit if the rupee moves in your favor.

**3. Currency option hedge (Garman-Kohlhagen pricing)**
Pay an upfront premium. The importer buys a **call** (a cap on cost); the exporter buys a **put** (a floor on receipts). You are protected on the bad side but keep the benefit on the good side.

**4. Exchange rate forecasting and risk**
The future rate is simulated with Monte Carlo (Geometric Brownian Motion), using your volatility and depreciation assumptions.
Risk is measured with standard deviation and a worst-case (Value-at-Risk style) figure.

**5. Decision rule**
Each strategy gets a risk-adjusted score = expected outcome ± a penalty for risk, scaled by the company's risk aversion.
""")
    st.warning("This is a decision-support tool built on simplified assumptions (constant volatility, no transaction fees "
               "or bank spreads). Real quotes from a bank will differ.")
