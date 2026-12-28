import pandas as pd
import altair as alt
import streamlit as st
from pathlib import Path

DATA = Path(__file__).parent / "data"
st.set_page_config(page_title="Customer Intelligence", layout="wide")


@st.cache_data
def load():
    sig = pd.read_csv(DATA / "daily_signal.csv", parse_dates=["date"])
    rev = pd.read_csv(DATA / "reviews_light.csv", parse_dates=["review_creation_date"])
    comp = pd.read_csv(DATA / "complaints.csv", parse_dates=["created_at"])
    return sig, rev, comp


def episodes(dates):
    out = []
    for d in sorted(dates):
        if out and (d - out[-1][1]).days <= 3:
            out[-1][1] = d
        else:
            out.append([d, d])
    return out


sig, rev, comp = load()

st.title("Customer Intelligence Dashboard")
st.caption("Olist e-commerce reviews, 2017-03 to 2018-08. Alerts use star ratings of all reviews; "
           "complaint categories come from text reviews only.")

# ---- Sidebar filters
dmin, dmax = sig["date"].min().date(), sig["date"].max().date()
picked = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
if not (isinstance(picked, (tuple, list)) and len(picked) == 2):
    st.info("Pick both a start and an end date in the sidebar.")
    st.stop()
start, end = picked
states = sorted(rev["customer_state"].dropna().unique())
chosen = st.sidebar.multiselect("States (filters KPIs, table, complaints; alerts are always national)", states)

start, end = pd.Timestamp(start), pd.Timestamp(end)
r = rev[(rev["review_creation_date"] >= start) & (rev["review_creation_date"] <= end)]
c = comp[(comp["created_at"] >= start) & (comp["created_at"] <= end)]
if chosen:
    r = r[r["customer_state"].isin(chosen)]
    c = c[c["state"].isin(chosen)]
s = sig[(sig["date"] >= start) & (sig["date"] <= end)]

# ---- KPIs
delivered = r[r["delay_days"].notna()]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Reviews", f"{len(r):,}")
k2.metric("Negative reviews (1-2 stars)", f"{r['is_negative'].mean() * 100:.1f}%" if len(r) else "-")
k3.metric("Late deliveries", f"{delivered['is_late'].mean() * 100:.1f}%" if len(delivered) else "-")
k4.metric("Alert days", int(s["alert"].sum()))

# ---- Trend with alerts
st.subheader("Negative review rate (7-day) with alerts")
line = alt.Chart(s).mark_line().encode(x=alt.X("date:T", title=None),
                                       y=alt.Y("rate7:Q", title="Negative %"))
basel = alt.Chart(s).mark_line(strokeDash=[4, 4], color="gray").encode(x="date:T", y="base:Q")
dots = alt.Chart(s[s["alert"]]).mark_point(color="red", filled=True, size=60).encode(
    x="date:T", y="rate7:Q", tooltip=["date:T", alt.Tooltip("rate7:Q", format=".1f"),
                                       alt.Tooltip("z:Q", format=".1f")])
st.altair_chart((line + basel + dots).properties(height=300), width="stretch")
st.caption("Dashed line: average of the previous 8 weeks. Red dots: more than 3 standard deviations above that "
           "average, with at least 150 reviews in the 7-day window.")

# ---- Alerts and evidence
st.subheader("Alerts and supporting evidence")
eps = episodes(s.loc[s["alert"], "date"])
if not eps:
    st.info("No alerts in this date range.")
else:
    labels = [f"{a:%Y-%m-%d} to {b:%Y-%m-%d}" for a, b in eps]
    pick = st.selectbox("Alert episode", labels)
    a, b = eps[labels.index(pick)]
    win = sig[(sig["date"] >= a) & (sig["date"] <= b)]
    m1, m2, m3 = st.columns(3)
    m1.metric("Peak negative rate (7-day)", f"{win['rate7'].max():.1f}%")
    m2.metric("Baseline at start", f"{win['base'].iloc[0]:.1f}%")
    m3.metric("Peak z-score", f"{win['z'].max():.1f}")

    w_rev = rev[(rev["review_creation_date"] >= a - pd.Timedelta(days=6)) & (rev["review_creation_date"] <= b)]
    w_del = w_rev[w_rev["delay_days"].notna()]
    left, right = st.columns(2)
    with left:
        st.markdown("**States with the highest late-delivery rate in this window** (at least 50 delivered reviews)")
        g = w_del.groupby("customer_state").agg(delivered=("is_late", "size"), late_pct=("is_late", "mean"))
        g = g[g["delivered"] >= 50].sort_values("late_pct", ascending=False).head(6)
        g["late_pct"] = (g["late_pct"] * 100).round(1)
        st.dataframe(g, width="stretch")
    with right:
        st.markdown("**Complaint mix: this window vs the 8 weeks before** (text reviews)")
        neg = comp[comp["sentiment"] == "negative"].dropna(subset=["complaint"])
        now = neg[(neg["created_at"] >= a - pd.Timedelta(days=6)) & (neg["created_at"] <= b)]
        before = neg[(neg["created_at"] >= a - pd.Timedelta(days=62)) & (neg["created_at"] < a - pd.Timedelta(days=6))]
        if len(now) and len(before):
            t = pd.DataFrame({"window_%": now["complaint"].value_counts(normalize=True) * 100,
                              "before_%": before["complaint"].value_counts(normalize=True) * 100}).fillna(0)
            t["change"] = t["window_%"] - t["before_%"]
            st.dataframe(t.round(1).sort_values("change", ascending=False), width="stretch")
        else:
            st.write("Not enough tagged reviews in this window.")
    st.warning("Suspected contributors only. Higher late-delivery rates and complaint shares coincide with the "
               "alert, but the dataset has no carrier or warehouse records to verify a cause.")

# ---- Complaint mix over time
st.subheader("Complaint categories over time (text reviews, predicted)")
neg = c[c["sentiment"] == "negative"].dropna(subset=["complaint"]).copy()
if len(neg):
    neg["month"] = neg["created_at"].dt.to_period("M").dt.to_timestamp()
    cnt = neg.groupby(["month", "complaint"]).size().reset_index(name="reviews")
    st.altair_chart(alt.Chart(cnt).mark_bar().encode(
        x=alt.X("month:T", title=None), y=alt.Y("reviews:Q", stack="normalize", title="Share of complaints"),
        color="complaint:N", tooltip=["month:T", "complaint:N", "reviews:Q"]).properties(height=300),
        width="stretch")
else:
    st.write("No tagged complaints for this selection.")

# ---- State table
st.subheader("By state")
sg = r.groupby("customer_state").agg(reviews=("is_negative", "size"), negative_pct=("is_negative", "mean"))
late = delivered.groupby("customer_state")["is_late"].mean().rename("late_pct")
sg = sg.join(late)
sg = sg[sg["reviews"] >= 100].copy()
sg[["negative_pct", "late_pct"]] = (sg[["negative_pct", "late_pct"]] * 100).round(1)
st.dataframe(sg.sort_values("negative_pct", ascending=False), width="stretch")