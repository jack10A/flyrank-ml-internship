"""FlyRank refresh-opportunity dashboard.

Reads the committed artifacts of the refresh pipeline: the 30,000-row
anonymized starter dataset, the 200-row queue sample and the model report.
It does not retrain anything.
"""

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
RAW = ROOT / "data/raw/content_refresh_anonymized.csv"
QUEUE = ROOT / "outputs/refresh_queue_sample.csv"
REPORT = ROOT / "outputs/model_report.md"

for _path in (RAW, QUEUE, REPORT):
    if not _path.exists():
        st.error(
            f"Missing pipeline artifact: `{_path.relative_to(ROOT)}`. This dashboard reads the "
            "committed outputs; run the pipeline first, then reload."
        )
        st.stop()

ACTION_LABEL = {
    "refresh_and_review_ctr": "Refresh + review CTR",
    "refresh_and_review_engagement": "Refresh + review engagement",
    "refresh": "Refresh",
    "expand_and_refresh": "Expand + refresh",
    "monitor": "Monitor",
}
SHORT_LABEL = {
    "refresh_and_review_ctr": "CTR review",
    "refresh_and_review_engagement": "Engagement review",
    "refresh": "Refresh",
    "expand_and_refresh": "Expand",
    "monitor": "Monitor",
}
CONF_COLOR = {"high": "#2e9e5b", "medium": "#e08a1e", "low": "#9aa8b6"}
TREND_COLOR = {"down": "#d1495b", "stable": "#9aa8b6", "up": "#2e9e5b",
               "flat": "#c9d3de", "new": "#2f7dd1"}
BLUE, ORANGE, GREEN = "#2f7dd1", "#e08a1e", "#2e9e5b"

CSS = """
<style>
:root{ --ink:#1b2733; --muted:#5b6b7c; --line:#e3e8ee; --bg:#fff;
       --panel:#f7f9fc; --brand:#2f7dd1; --radius:12px; }
.stApp{ background:var(--bg); }
html, body, [class*="css"]{ font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }
h1,h2,h3{ color:var(--ink); letter-spacing:-0.01em; }
h1{ font-size:1.9rem; margin-bottom:.15rem; }
h2{ font-size:1.15rem; margin:.2rem 0 .6rem 0; }
.lede{ color:var(--muted); font-size:1rem; margin:0 0 1.1rem 0; max-width:64ch; }
.block-container{ padding-top:2.4rem; padding-bottom:3rem; max-width:1240px; }
section[data-testid="stSidebar"]{ background:var(--panel); border-right:1px solid var(--line); }
[data-testid="stMetric"]{ background:var(--bg); border:1px solid var(--line); border-radius:var(--radius);
  padding:14px 16px; box-shadow:0 1px 2px rgba(16,32,48,.05); }
[data-testid="stMetricLabel"] p{ color:var(--muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; }
[data-testid="stMetricValue"]{ color:var(--ink); font-size:1.45rem; }
.note{ background:var(--panel); border:1px solid var(--line); border-left:3px solid var(--brand);
  border-radius:8px; padding:12px 14px; color:var(--muted); font-size:.9rem; }
.note b{ color:var(--ink); }
.sect{ color:var(--muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; margin:.4rem 0 .1rem 0; }
hr{ border:none; border-top:1px solid var(--line); margin:1.3rem 0; }
.stSlider [data-baseweb="slider"] div[role="slider"]{ background:var(--brand); }
</style>
"""


@st.cache_data
def load_all():
    raw = pd.read_csv(RAW)
    queue = pd.read_csv(QUEUE)
    report = REPORT.read_text(encoding="utf-8")
    return raw, queue, report


@st.cache_data
def parse_report(text):
    """Pull the model comparison table and the top features out of the report."""
    models = []
    block = re.search(r"\| Model \|.*?\n\|[-: |]+\n((?:\|.*\n)+)", text)
    if block:
        for line in block.group(1).strip().splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 6:
                models.append({"model": cells[0], "roc_auc": cells[1], "avg_precision": cells[2],
                               "precision_at_50": cells[3], "recall": cells[4], "f1": cells[5]})
    feats = []
    fb = re.search(r"## Top Features\n\n((?:- `.*\n)+)", text)
    if fb:
        for line in fb.group(1).strip().splitlines():
            m = re.match(r"- `([^`]+)`: ([0-9.]+)", line.strip())
            if m:
                feats.append((m.group(1), float(m.group(2))))
    counts = {}
    for key, pat in (("rows", r"Rows scored: ([\d,]+)"),
                     ("declining_rate", r"Declining-label rate: ([0-9.]+)"),
                     ("split", r"Split strategy used for validation: (\w+)"),
                     ("best", r"Best model: `(\w+)`")):
        m = re.search(pat, text)
        if m:
            counts[key] = m.group(1)
    return models, feats, counts


def hbar(labels, values, color, height=3.0, xlabel="", fmt="{:.2f}"):
    fig, ax = plt.subplots(figsize=(5.6, height), dpi=160)
    ypos = range(len(labels))[::-1]
    ax.barh(list(ypos), values, color=color, height=0.62)
    ax.set_yticks(list(ypos))
    ax.set_yticklabels(labels, fontsize=9.5, color="#1b2733")
    ax.set_xlabel(xlabel, fontsize=9.5, color="#5b6b7c")
    ax.tick_params(axis="x", labelsize=9, colors="#5b6b7c")
    for y, v in zip(ypos, values):
        ax.text(v, y, " " + fmt.format(v), va="center", fontsize=9, color="#5b6b7c")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c9d3de")
    ax.grid(axis="x", color="#eef1f5", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def trend_chart(raw, queue):
    order = ["down", "stable", "up", "new", "flat"]
    counts = raw["trend_direction"].value_counts().reindex(order).fillna(0)
    share = (counts / counts.sum() * 100).round(1)
    fig, ax = plt.subplots(figsize=(7.6, 2.9), dpi=160)
    bars = ax.bar(order, counts.values, color=[TREND_COLOR[o] for o in order], width=0.62)
    for b, s, c in zip(bars, share.values, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, c, f"{s:.1f}%", ha="center", va="bottom",
                fontsize=9.5, color="#1b2733")
    ax.set_ylabel("Content items", fontsize=9.5, color="#5b6b7c")
    ax.tick_params(labelsize=9.5, colors="#5b6b7c")
    ax.set_ylim(0, counts.max() * 1.16)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9d3de")
    ax.grid(axis="y", color="#eef1f5", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def action_chart(queue):
    counts = queue["suggested_action"].value_counts()
    labels = [SHORT_LABEL.get(a, a) for a in counts.index]
    fig, ax = plt.subplots(figsize=(7.6, 2.5), dpi=160)
    ypos = range(len(labels))[::-1]
    ax.barh(list(ypos), counts.values, color=BLUE, height=0.6)
    ax.set_yticks(list(ypos))
    ax.set_yticklabels(labels, fontsize=9.5, color="#1b2733")
    for y, v in zip(ypos, counts.values):
        ax.text(v, y, f" {v}", va="center", fontsize=9, color="#5b6b7c")
    ax.set_xlabel("Items in the committed queue", fontsize=9.5, color="#5b6b7c")
    ax.tick_params(axis="x", labelsize=9, colors="#5b6b7c")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c9d3de")
    ax.grid(axis="x", color="#eef1f5", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def main():
    st.set_page_config(page_title="FlyRank refresh queue", page_icon="🔁", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    raw, queue, report = load_all()
    models, feats, meta = parse_report(report)

    st.title("Content refresh queue")
    st.markdown(
        '<p class="lede">Which pages are worth refreshing, in the order the model puts them. '
        'Built from the committed 30,000-row anonymized dataset, the 200-row queue sample and '
        'the model report. Nothing is retrained here: this is the pipeline\'s own output, '
        'read back.</p>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows scored", f"{len(raw):,}")
    c2.metric("In this queue", f"{len(queue)}")
    c3.metric("Declining in the data", f"{float(meta.get('declining_rate', 0))*100:.1f}%")
    c4.metric("Best model P@50", next((m["precision_at_50"] for m in models
                                      if m["model"] == meta.get("best")), "n/a"))

    with st.sidebar:
        st.markdown("### Filter the queue")
        acts = st.multiselect("Action", sorted(queue["suggested_action"].unique()),
                              default=sorted(queue["suggested_action"].unique()),
                              format_func=lambda a: SHORT_LABEL.get(a, a))
        confs = st.multiselect("Confidence", ["high", "medium", "low"],
                               default=["high", "medium", "low"])
        min_impr = st.slider("Minimum impressions (90d)", 0, 20000, 0, step=1000)
        st.caption("The queue is already ordered by final_refresh_score; filters only hide rows.")

    view = queue[queue["suggested_action"].isin(acts)
                 & queue["confidence"].isin(confs)
                 & (queue["impressions_90d"] >= min_impr)].sort_values("final_rank")

    st.markdown('<div class="sect">The queue</div>', unsafe_allow_html=True)
    st.markdown(f"**{len(view)} of {len(queue)} items** · sorted by `final_rank`")

    show = view[["final_rank", "content_id", "final_refresh_score",
                 "suggested_action", "confidence",
                 "impressions_90d", "sessions_90d", "trend_direction"]].copy()
    show["suggested_action"] = show["suggested_action"].map(lambda a: ACTION_LABEL.get(a, a))
    # the two codes below are on every row, so they separate nothing: show what is left
    always = {"model_decline_risk", "visible_model_opportunity"}
    view = view.copy()
    codes_raw = view["final_reason_codes"].fillna("")          # pipe-separated, untouched
    view["final_reason_codes"] = view["final_reason_codes"].fillna("").map(
        lambda s: " · ".join(c for c in s.split("|") if c and c not in always) or "—")
    st.dataframe(
        show, hide_index=True, height=380, use_container_width=True,
        column_config={
            "final_rank": st.column_config.NumberColumn("#", width="small"),
            "content_id": st.column_config.TextColumn("Content", width="medium"),
            "final_refresh_score": st.column_config.ProgressColumn(
                "Score", min_value=0, max_value=100, format="%.1f"),
            "suggested_action": st.column_config.TextColumn("Action", width="medium"),
            "confidence": st.column_config.TextColumn("Conf.", width="small"),
            "impressions_90d": st.column_config.NumberColumn("Impr.", format="%d", width="small"),
            "sessions_90d": st.column_config.NumberColumn("Sess.", format="%d", width="small"),
            "trend_direction": st.column_config.TextColumn("Trend", width="small"),
        },
    )
    st.markdown("**Why the first ten are queued**")
    lines = ["**" + str(int(r.final_rank)) + ".** " + str(r.final_reason_codes)
             for r in view.head(10).itertuples()]
    st.markdown("  \n".join(lines))

    st.caption("Scores sit in a narrow band (76.8 to 81.6 across the sample) because they are a "
               "ranking, not a probability that a refresh will work. Reason codes shown are the "
               "distinguishing ones: model_decline_risk and visible_model_opportunity are on all "
               "200 rows and are left out of the column.")

    st.markdown("---")
    left, right = st.columns(2)
    with left:
        st.markdown('<div class="sect">Why items are queued</div>', unsafe_allow_html=True)
        st.markdown("**Reason codes** on the items currently shown")
        exploded = codes_raw.str.split("|").explode()
        counts = exploded[exploded != ""].value_counts()
        if len(counts):
            share = (counts / len(view) * 100).round(0).astype(int)
            st.dataframe(
                pd.DataFrame({"Items": counts.values,
                              "Share": [f"{v}%" for v in share],
                              "Reason code": counts.index}),
                hide_index=True, use_container_width=True,
                height=min(320, 38 + 35 * len(counts)),
                column_config={
                    "Items": st.column_config.NumberColumn("Items", width="small", format="%d"),
                    "Share": st.column_config.TextColumn("Share", width="small"),
                    "Reason code": st.column_config.TextColumn("Reason code", width="large"),
                },
            )
        st.caption("`model_decline_risk` and `visible_model_opportunity` are on every row, so they "
                   "order the queue but do not separate one item from another.")
    with right:
        st.markdown('<div class="sect">What the model leans on</div>', unsafe_allow_html=True)
        st.markdown("**Feature importance** (random forest, from the report)")
        if feats:
            names, vals = zip(*feats[:10])
            st.pyplot(hbar(list(names), list(vals), BLUE, height=4.8,
                           xlabel="Importance", fmt="{:.3f}"), use_container_width=True)

    st.markdown("---")
    left2, right2 = st.columns(2)
    with left2:
        st.markdown('<div class="sect">Trend mix</div>', unsafe_allow_html=True)
        st.markdown("**All 30,000 rows**, by `trend_direction`")
        st.pyplot(trend_chart(raw, queue), use_container_width=True)
    with right2:
        st.markdown('<div class="sect">What the queue asks for</div>', unsafe_allow_html=True)
        st.markdown("**Actions** in the committed 200-row sample")
        st.pyplot(action_chart(queue), use_container_width=True)

    st.markdown("---")
    st.markdown('<div class="sect">How the model was chosen</div>', unsafe_allow_html=True)
    if models:
        mdf = pd.DataFrame(models).rename(columns={
            "model": "Model", "roc_auc": "ROC AUC", "avg_precision": "Avg precision",
            "precision_at_50": "Precision@50", "recall": "Recall", "f1": "F1"})
        st.dataframe(mdf, hide_index=True, use_container_width=True)
        st.caption(f"Split: {meta.get('split', 'n/a')}. Best model: {meta.get('best', 'n/a')}, "
                   "picked on precision@50 — the share of the top 50 that really are declining.")

    st.markdown("---")
    st.markdown(
        '<div class="note"><b>What this dashboard cannot tell you.</b> '
        'The dataset is anonymized: there are no titles, URLs, domains or client names, so the '
        'queue shows content IDs and numbers, not the pages themselves. The committed queue is '
        '200 of the 30,000 scored rows — the report puts the full queue at 13,093 monitor, 8,178 '
        'refresh and 6,657 refresh-and-review-CTR items, so treat the action mix above as the top '
        'of the list, not the whole list. The label is <i>declining</i>, defined from '
        'trend_direction, and precision@50 of 0.74 means 37 of the top 50 were declining in the '
        'holdout client — a ranking that is useful, not a guarantee. A high score says the page '
        'is worth a look; it says nothing about what to change once you open it.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
