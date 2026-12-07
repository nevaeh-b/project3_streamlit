"""Data 1 tab: Does workplace size matter? (port of Data1/app_data1.R)"""
import textwrap

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data1_calc as C
from common import box, html_table, load_data1, plotly_base

D = load_data1()
rate, d1, std = D["rate"], D["d1"], D["std"]
SL = C.SIZE_LEVELS
EN_V = {"감소": "Decreasing", "불분명": "Unclear", "증가": "Increasing"}
EN_G = {"① 둘 다 감소 (확실)": "1. Both methods: decreasing", "② 방법에 따라 다름": "2. Methods differ",
        "③ 둘 다 불분명": "3. Both methods: unclear"}
YEARS = sorted(rate["year"].unique())
PERIOD_ALL = f"{YEARS[0]}–{YEARS[-1]}"
IND_CHOICES = sorted(d1["cell"]["industry_en"].unique())
irr, irr0 = d1["irr"], d1["irr0"]
U5 = "size_f<5"


def slider_max(x, step, lo, hi):
    return int(min(hi, max(lo, np.ceil(np.nanquantile(x, 0.75) / step) * step)))


MAX_CASES = slider_max(d1["cell"]["cases"], 5, 50, 500)
MAX_WORKERS = slider_max(d1["cell"]["workers"], 500, 2000, 100000)
_o = rate[rate["size_available"] & (rate["workers"] > 0) & (rate["warning_level_en"] == "No warning")]
_o = _o.groupby(["year", "size_en"])[["cases", "workers"]].sum()
Y_TOP = float((_o["cases"] / _o["workers"] * 100).max() * 1.15)


def wrap(s, n=30):
    return "<br>".join(textwrap.wrap(s, n))


def intro(why, how):
    box(f"<b>Why we ask:</b> {why}<br><b>How:</b> {how}", "intro")


def finding(text, nxt=None):
    box(f"<b>Finding:</b> {text}" + (f"<br><span style='color:#0b4f7a'><b>→ Next:</b> {nxt}</span>" if nxt else ""), "finding")


def next_line(text):
    st.markdown(f"<p style='color:#0b4f7a'><b>→ Next:</b> {text}</p>", unsafe_allow_html=True)


def pv_txt(p):
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def rot45(fig):
    fig.update_xaxes(tickangle=-45, categoryorder="array", categoryarray=SL)
    return fig


st.header("Does workplace size matter?")
st.write("Industrial injuries in Korea, 2020–2024. Accident rate = injured workers / workers × 100 (%). "
         "Occupational diseases are excluded.")
st.markdown("""**How this page is organised:** each section starts from a question left open by the one before it.
1. Project 2 revisited: rates fall with size, with a few exceptions.
2. Is that just industry mix? (direct standardization)
3. Can we trust the extreme rates? (source rows with zero workers)
4. Is the trend statistically supported, and is it the same in every industry? (regression)
5. Do a few industries drive the average? (leave-one-industry-out)""")

# ========== 1 ==========
with st.container(border=True):
    st.subheader("1. Project 2 revisited: a pattern with exceptions")
    intro("In Project 2 we saw that injury rates tend to fall as workplace size grows, although a few industries did not follow this pattern.",
          "Pool all industries and compare the injury rate across the ten size groups. Switch to a single year to check that the pattern is not a one-year accident.")

    @st.fragment
    def section1():
        pick = st.radio("Period", ["all"] + [str(y) for y in YEARS], horizontal=True,
                        format_func=lambda v: "All years pooled" if v == "all" else v, key="d1_year")
        d = rate[rate["size_available"] & (rate["workers"] > 0) & (rate["warning_level_en"] == "No warning")]
        if pick != "all":
            d = d[d["year"].astype(str) == pick]
        o = d.groupby("size_en")[["cases", "workers"]].sum().reindex(SL).reset_index()
        o["rate"] = o["cases"] / o["workers"] * 100
        period = PERIOD_ALL if pick == "all" else pick
        l, r = st.columns([2, 1])
        f = px.bar(o, x="size_en", y="rate", text=o["rate"].map("{:.2f}".format), color_discrete_sequence=["#0072B2"])
        f.update_traces(textposition="outside")
        plotly_base(f, 320, title=period, xaxis_title="Workplace size", yaxis=dict(range=[0, Y_TOP], title="Injury rate (%)"))
        l.plotly_chart(rot45(f), key="d1_bar")
        a, b = o.loc[o.size_en == "<5", "rate"].iloc[0], o.loc[o.size_en == "1,000+", "rate"].iloc[0]
        with r:
            st.markdown("#### Our starting point")
            box(f"In {period}, the under-five rate is {a:.2f}% versus {b:.2f}% for 1,000+ workers ({a / b:.1f} times).", "finding")
            st.write("Project 2 suggested that most industries follow this pattern and some do not. Before relying on it, "
                     "we ask three questions: is it just industry mix, can the data be trusted, and does the trend hold statistically?")
    section1()

# ========== 2 ==========
with st.container(border=True):
    st.subheader("2. Does industry composition explain the size gap?")
    intro("Small and large workplaces may sit in different industries. If small workplaces cluster in high-risk industries, size itself might not matter.",
          "Direct standardization: give every size group the same industry mix, then recompute its injury rate. We use industries "
          "represented in all ten size groups; warning rows and zero denominators are excluded, unstable rows are kept.")
    l, r = st.columns(2)
    with l:
        st.markdown("##### Observed industry composition")
        mix = std["mix"].copy()
        order = std["top5"] + ["Others"]
        f = px.area(mix, x="size_en", y="share", color="industry_plot", category_orders={"industry_plot": order, "size_en": SL},
                    color_discrete_sequence=["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#999999"])
        plotly_base(f, 400, legend=dict(orientation="h", y=-0.45, title=None), yaxis=dict(tickformat=".0%", title="Share of workers"),
                    xaxis_title="Workplace size")
        st.plotly_chart(rot45(f), key="d1_mix")
    with r:
        st.markdown("##### Direct standardization")
        res = std["result"]
        f = go.Figure()
        f.add_trace(go.Scatter(x=res.size_en, y=res.crude, name="Crude", line=dict(color="#999999", width=3)))
        f.add_trace(go.Scatter(x=res.size_en, y=res.standardized, name="Standardized", line=dict(color="#4E79A7", width=3)))
        plotly_base(f, 400, title="Crude vs. Standardized Injury Rates", legend=dict(orientation="h", y=1.1),
                    xaxis_title="Workplace Size", yaxis_title="Injury Rate (%)")
        st.plotly_chart(rot45(f), key="d1_std")
    x = std["result"]
    finding(f"Across {std['n']} common industries, the under-five rate changes from {x.crude[0]:.3f}% to {x.standardized[0]:.3f}% "
            "after standardization.<br>The overall decreasing pattern persists. Industry composition alone does not explain the size gap.")
    with st.expander("How direct standardization works"):
        st.write("Calculate each industry's share of the pooled workforce across all sizes and years. Multiply each size-specific "
                 "industry rate by that common weight and sum across industries. Others is used only for display, not for the calculation.")
    l, r = st.columns([2, 1])
    c = std["contribution"]
    c = c[c.size_en == "<5"].sort_values("contribution")
    f = go.Figure(go.Bar(x=c.contribution, y=c.industry_en, orientation="h",
                         marker_color=np.where(c.contribution > 0, "#0072B2", "#D55E00")))
    plotly_base(f, 380, xaxis_title="Contribution (percentage points)")
    l.plotly_chart(f, key="d1_contrib")
    with r:
        st.markdown("##### Why does the under-five rate rise?")
        st.write("Contribution = (common weight − observed share) × industry rate. Facility management and shipbuilding "
                 "contribute positively because their weights increase and their rates are high.")
    next_line("Some rates look extreme, and some source rows record injuries with zero workers. Before modelling, we check whether the data can be trusted (Section 3).")

# ========== 3 ==========
with st.container(border=True):
    st.subheader("3. Can we trust the extreme rates?")
    intro("In the industry-by-size data, metal smelting shows an unusually high rate in the largest size group (see the heatmap in "
          "Section 4). An extreme value is either a real finding or a data problem, so we check before modelling.",
          "Inspect source rows that record zero workers, and recompute the rate without their injuries.")
    st.markdown("#### 3.1. Is the extreme metal smelting rate reliable?")
    ms = d1["ms"]; big = ms[ms.size_en == "1,000+"].iloc[0]
    l, r = st.columns([7, 5])
    f = go.Figure()
    f.add_trace(go.Scatter(x=ms.size_en, y=ms.rate_fix, mode="lines+markers", line=dict(color="grey"),
                           marker=dict(color="#555", size=9), name="5-year pooled rate"))
    f.add_trace(go.Scatter(x=[big.size_en], y=[big.rate], mode="markers+text", marker=dict(color="#d94801", size=15),
                           text=[f"{big.rate:.2f}% (as in data)"], textposition="middle left", textfont=dict(color="#d94801"),
                           showlegend=False))
    f.add_annotation(x=big.size_en, y=big.rate_fix, ax=big.size_en, ay=big.rate, xref="x", yref="y", axref="x", ayref="y",
                     arrowcolor="#d94801", arrowwidth=2, arrowhead=2, text="")
    f.add_annotation(x=big.size_en, y=big.rate_fix, text=f"{big.rate_fix:.2f}% (0-worker cases removed)", showarrow=False,
                     xanchor="right", yshift=18)
    plotly_base(f, 340, showlegend=False, xaxis_title="Workplace size", yaxis_title="Injury rate (%)")
    l.plotly_chart(rot45(f), key="d1_ms")
    l.caption("Grey = 5-year pooled rate of metal smelting; small cells can be unstable.")
    r.markdown(f"""- As in the data, the 1,000+ rate is {big.rate:.2f}% ({int(big.cases):,} injured / {int(big.workers):,} workers).
- Most of those injured workers (324) come from rows with 0 workers, which have no workers in the denominator. Without them the rate is {big.rate_fix:.2f}%.
- **The extreme estimate is sensitive to denominator mismatch.** Facility management remains influential; the checks do not establish the cause of its high rate.""")
    finding("Most of the extreme rate comes from injuries recorded in rows with zero workers: a denominator mismatch rather than real risk. "
            "Two cells (metal smelting and other various businesses, 1,000+ workers) are therefore treated as suspect and excluded from the regression.",
            "Does the standardized trend from Section 2 also survive this problem? (3.2)")
    st.markdown("#### 3.2. Does the standardized trend survive denominator issues?")
    st.write("Subtract injuries from zero-worker source rows while retaining the original denominators and weights. "
             "This is a sensitivity scenario, not a verified correction.")
    l, r = st.columns([2, 1])
    s = std["sensitivity"]
    f = go.Figure()
    f.add_trace(go.Scatter(x=s.size_en, y=s.original_std, name="Original", line=dict(color="#0072B2", width=3)))
    f.add_trace(go.Scatter(x=s.size_en, y=s.adjusted_std, name="Excluding zero-worker cases", line=dict(color="#D55E00", width=3, dash="dash")))
    plotly_base(f, 340, title="Sensitivity Analysis of Standardized Injury Rates", legend=dict(orientation="h", y=-0.35),
                xaxis_title="Workplace Size", yaxis_title="Standardized Injury Rate (%)")
    l.plotly_chart(rot45(f), key="d1_sens")
    with r:
        st.markdown("##### Spearman rank correlation")
        st.dataframe(pd.DataFrame({"Scenario": ["Crude", "Standardized", "Sensitivity"], "Spearman": np.round(std["rho"], 3)}),
                     hide_index=True)
        st.write("Compare the direction and strength of the rank association across scenarios.")
    rr = std["rho"]
    finding(f"Spearman correlation between size rank and rate: crude {rr[0]:.2f}, standardized {rr[1]:.2f}, standardized with zero-worker "
            f"injuries removed {rr[2]:.2f}. Negative values mean the rate falls as size grows; if the three values stay similar, the trend "
            "does not depend on the zero-worker rows.",
            "With the data checked, we test whether the size effect is statistically supported, and whether every industry shows it (Section 4).")

# ========== 4 ==========
with st.container(border=True):
    st.subheader("4. Is the size effect statistically supported, and is it the same in every industry?")
    intro("Standardization shows that industry mix does not explain the gap, but not how large the size effect is, or whether every industry follows it. Project 2 already hinted at exceptions.",
          "Fit regression models on stable five-year cells, then examine each industry's own trend with two methods.")
    st.markdown("#### 4.1. Which data does each analysis use?")
    st.write("The two analyses deliberately use different data. A difference between their results can therefore come from the method or from which rows were included.")
    html_table(pd.DataFrame({
        "Analysis": ["Direct standardization (Section 2)", "Regression (Section 4)"],
        "Industries used": [f"{std['n']} industries present in all 10 size groups", f"{d1['n_ind']} industries with at least one stable cell"],
        "Data used": ["Industry × size, pooled over 5 years. Zero-worker rows and warning rows are dropped first.",
                      "Industry × size, pooled over 5 years. Zero-worker rows are dropped first; a cell with any warning year is dropped."],
        "Unstable data": ["Kept", "Excluded: fewer than 10 injuries or fewer than 1,000 workers (5-year totals), plus the 2 suspect cells"],
        "Why": ["The method needs the same industries at every size, so we keep as many rows as possible.",
                "Small, noisy cells can distort the fitted trend, so only reliable cells enter the model."]}))
    st.write("Standardization is strict about coverage (every size group must be present). Regression is strict about reliability (only stable cells). So the two can include different industries.")

    st.markdown("#### 4.2. Where do industries differ? (heatmap)")
    st.write("Each tile is the five-year injury rate of one industry at one workplace size. Grey tiles are unstable, warning or missing cells. "
             "The two suspect cells from Section 3 are coloured in the first view and grey in the second; the regression excludes them.")

    @st.fragment
    def section42():
        view = st.radio("Heatmap view", ["before", "after"], horizontal=True, key="d1_heat",
                        format_func={"before": "Before excluding suspect cells", "after": "After excluding suspect cells"}.get)
        st.write(f"Try the stability rule: a cell is 'unstable' when it has fewer than the minimum number of injuries or workers. "
                 f"Move the sliders to see how many cells stay coloured. The regression below keeps the default rule "
                 f"({C.DEFAULT_MIN_CASES} injuries, {C.DEFAULT_MIN_WORKERS:,} workers), so its results stay comparable.")

        def reset():
            st.session_state.d1_minc, st.session_state.d1_minw = C.DEFAULT_MIN_CASES, C.DEFAULT_MIN_WORKERS
        if "d1_minc" not in st.session_state:
            reset()
        a, b, c = st.columns(3)
        a.slider("Minimum injuries per cell", 0, MAX_CASES, step=5, key="d1_minc")
        b.slider("Minimum workers per cell (5-year total)", 0, MAX_WORKERS, step=500, key="d1_minw")
        cs = d1["cell"].copy()
        cs["status"] = C.status_of(cs, st.session_state.d1_minc, st.session_state.d1_minw)
        c.button("Reset to default rule", on_click=reset)
        c.caption(f"{(cs.status == 'ok').sum()} of {(cs.status != 'no data').sum()} cells with data pass the rule "
                  f"(at least {st.session_state.d1_minc} injuries and {st.session_state.d1_minw} workers, no warning year, not suspect).")

        ordr = d1["cell"].groupby("industry_en")["rate"].apply(lambda v: v.mean() if v.notna().any() else -1).sort_values().index.tolist()
        show = cs.status.isin(["ok", "suspect"]) if view == "before" else cs.status == "ok"
        z = cs.assign(v=np.where(show, cs.rate, np.nan)).pivot(index="industry_en", columns="size_en", values="v").reindex(index=ordr, columns=SL)
        raw = cs.pivot(index="industry_en", columns="size_en", values="rate").reindex(index=ordr, columns=SL)
        st_ = cs.pivot(index="industry_en", columns="size_en", values="status").reindex(index=ordr, columns=SL)
        hm = go.Figure()
        hm.add_trace(go.Heatmap(z=np.where(z.isna(), 0, np.nan), x=SL, y=ordr, colorscale=[[0, "#d9d9d9"], [1, "#d9d9d9"]],
                                showscale=False, hoverinfo="skip", xgap=1.5, ygap=1.5))
        hm.add_trace(go.Heatmap(z=z.clip(upper=5).values, x=SL, y=ordr, zmin=0, zmax=5, xgap=1.5, ygap=1.5,
                                colorscale=[[0, "#fff5eb"], [1, "#d94801"]], colorbar=dict(title="Rate (%)"),
                                customdata=np.dstack([raw.values, st_.values]),
                                hovertemplate="%{y} · %{x}<br>rate %{customdata[0]:.2f}% (%{customdata[1]})<extra></extra>"))
        plotly_base(hm, 520, xaxis=dict(tickangle=-45, title="Workplace size"))
        st.plotly_chart(hm, key="d1_hm")
        st.caption("Grey = unstable / warning / no data (suspect cells are shown as in the data)" if view == "before"
                   else "Grey = unstable / warning / suspect / no data")

        st.markdown("##### Explore one industry")
        st.write("Pick an industry to see its rate at each size, coloured by data quality, next to the all-industry average. The colours follow the stability sliders above.")
        l, r = st.columns([1, 2])
        with l:
            ind = st.selectbox("Industry", IND_CHOICES, index=IND_CHOICES.index("Metal smelting"), key="d1_ind")
            show_all = st.checkbox("Show the all-industry average", True, key="d1_showall")
            rr = d1["res"][d1["res"].industry == ind]
            if rr.empty:
                st.caption("Too few stable cells to fit a trend for this industry.")
            else:
                rr = rr.iloc[0]
                sp = ("Spearman: not available (fewer than five stable cells)" if pd.isna(rr.rho)
                      else f"Spearman: rho = {rr.rho:.2f} ({EN_V[rr.js]})")
                st.markdown(f"- Slope: {rr.slope:.2f}× per size step ({EN_V[rr.j1]})\n- {sp}\n- **Overall:** {EN_G[rr.group][3:]}")
        with r:
            dd = cs[cs.industry_en == ind]
            colors = {"ok": "#0072B2", "unstable": "#E69F00", "warning": "#D55E00", "suspect": "#CC79A7", "no data": "#999999"}
            labels = {"ok": "Stable", "unstable": "Unstable (small)", "warning": "Warning year", "suspect": "Suspect (zero-worker rows)", "no data": "No data"}
            f = go.Figure()
            if show_all:
                ok = cs[cs.status == "ok"].groupby("size_en")[["cases", "workers"]].sum().reindex(SL)
                f.add_trace(go.Scatter(x=SL, y=ok.cases / ok.workers * 100, name="All industries (stable cells)",
                                       line=dict(color="grey", dash="dash")))
            f.add_trace(go.Scatter(x=dd.size_en, y=dd.rate, mode="lines", line=dict(color="#0072B2"), showlegend=False, connectgaps=True))
            for k, colr in colors.items():
                e = dd[dd.status == k]
                f.add_trace(go.Scatter(x=e.size_en, y=e.rate, mode="markers", name=labels[k], marker=dict(color=colr, size=12)))
            plotly_base(f, 360, yaxis=dict(rangemode="tozero", title="Injury rate (%)"), xaxis_title="Workplace size",
                        legend=dict(title="Data quality"))
            st.plotly_chart(rot45(f), key="d1_indplot")
    section42()

    st.markdown("#### 4.3. What does each regression model ask?")

    def ci(m):
        return f"{m.loc[U5, 'IRR']:.1f} times (95% range {m.loc[U5, 'lo']:.1f}-{m.loc[U5, 'hi']:.1f})"
    html_table(pd.DataFrame({
        "Model": ["A. Size only", "B. Size + industry", "C. Shared size trend", "D. Industry-specific size trends"],
        "Variables used": ["Workplace size group", "Size group and industry", "Industry, plus size rank with one common slope",
                           "Industry, plus a separate size-rank slope for each industry"],
        "Question it answers": ["How much higher is the rate in small workplaces?", "Does the gap remain once industry is accounted for?",
                                "Baseline: size matters equally in every industry", "Does each industry have its own size trend?"],
        "Result": ["Under-5 vs 1,000+: " + ci(irr0), "Under-5 vs 1,000+: " + ci(irr), "Compared with D in the F-test",
                   f"F-test, D vs C: F = {d1['F']:.1f}, p {pv_txt(d1['p'])}. " +
                   ("Trends differ by industry." if d1["p"] < 0.05 else "No clear difference between industries.")]}))
    g = d1["groups"].values
    m = st.columns(4)
    m[0].metric("Under-5 vs 1,000+ (size only)", f"{irr0.loc[U5, 'IRR']:.1f} times")
    m[0].caption(f"Ignoring industry (95% range {irr0.loc[U5, 'lo']:.1f}-{irr0.loc[U5, 'hi']:.1f})")
    m[1].metric("Under-5 vs 1,000+ (size + industry)", f"{irr.loc[U5, 'IRR']:.1f} times")
    m[1].caption(f"Adjusted for industry (95% range {irr.loc[U5, 'lo']:.1f}-{irr.loc[U5, 'hi']:.1f})")
    m[2].metric("Same effect in every industry?", "No (p < 0.001)" if d1["p"] < 0.001 else f"No (p = {d1['p']:.3f})")
    m[2].caption(f"Industry-specific slopes differ (F = {d1['F']:.1f})")
    m[3].markdown(f"<div style='font-size:0.9rem'>Industry verdicts<br><b style='font-size:1.5rem'>{g[0]}</b> decreasing in both methods<br>"
                  f"<b style='font-size:1.5rem'>{g[1]}</b> methods disagree<br><b style='font-size:1.5rem'>{g[2]}</b> unclear in both</div>",
                  unsafe_allow_html=True)

    l, r = st.columns(2)
    with l:
        st.markdown("##### Rate ratios by workplace size")
        f = go.Figure()
        for mdl, lab, colr, sh in ((irr0, "Size only", "#999999", -0.15), (irr, "Size + industry", "#0072B2", 0.15)):
            sz = [n.replace("size_f", "") for n in mdl.index]
            xpos = [SL.index(s) + sh for s in sz]
            f.add_trace(go.Scatter(x=xpos, y=mdl.IRR, mode="markers", name=lab, marker=dict(color=colr, size=9),
                                   error_y=dict(type="data", symmetric=False, array=mdl.hi - mdl.IRR, arrayminus=mdl.IRR - mdl.lo)))
        f.add_hline(y=1, line_dash="dash")
        plotly_base(f, 360, legend=dict(orientation="h", y=1.1), yaxis_title="Ratio vs 1,000+ workplaces",
                    xaxis=dict(tickvals=list(range(9)), ticktext=SL[:9], tickangle=-45, title="Workplace size"))
        st.plotly_chart(f, key="d1_irr")
        st.caption("Ratios are relative to 1,000+ workplaces. Grey = size only; blue = size + industry. Intervals crossing 1 indicate "
                   "insufficient evidence of a difference from 1,000+.")
    with r:
        st.markdown("##### Industry-specific trends")
        res = d1["res"].copy()
        res["grp"] = res.group.map(EN_G)
        res = res.sort_values(["grp", "slope"], ascending=[True, False])
        fill = {"Decreasing": "#a9c4eb", "Unclear": "#e3e3e3", "Increasing": "#f0b27a"}

        def cell_html(v, lab):
            return f"<td style='background:{fill[EN_V[v]]};text-align:center'>{lab}</td>"
        rows, last = [], None
        for _, x in res.iterrows():
            if x.grp != last:
                rows.append(f"<tr><td colspan=3 style='font-weight:700;padding-top:10px'>{x.grp}</td></tr>"); last = x.grp
            sp = "-" if pd.isna(x.rho) else f"ρ={x.rho:.2f}"
            rows.append(f"<tr><td>{x.industry}</td>{cell_html(x.j1, f'{x.slope:.2f}x')}{cell_html(x.js, sp)}</tr>")
        legend = " ".join(f"<span style='background:{c};padding:2px 8px;border-radius:4px'>{k}</span>" for k, c in fill.items())
        st.markdown(f"{legend}<table class='tafs-table'><tr><th>Industry</th><th>Slope</th><th>Spearman</th></tr>{''.join(rows)}</table>",
                    unsafe_allow_html=True)
        st.caption("Slope: Decreasing if the 95% range of the ratio per size step lies entirely below 1, Increasing if entirely above 1, "
                   "otherwise Unclear. Spearman: Decreasing or Increasing if p < 0.05 with a negative or positive rho (needs at least five "
                   "stable cells), otherwise Unclear. Group: both Decreasing = 1, both Unclear = 3, any other combination = 2 (methods differ).")
    finding(f"Ignoring industry, under-5 workplaces have {irr0.loc[U5, 'IRR']:.1f} times the rate of 1,000+ workplaces. After accounting for "
            f"industry the ratio is {irr.loc[U5, 'IRR']:.1f} times, {'so the gap persists' if irr.loc[U5, 'lo'] > 1 else 'so the gap is no longer clear'}. "
            f"The size effect is {'not the same' if d1['p'] < 0.05 else 'not clearly different'} across industries (F-test p {pv_txt(d1['p'])}), "
            f"and {g[2]} of {g.sum()} industries show no clear trend in either method.<br>An unclear verdict does not establish the absence of a trend.",
            "An average can hide a few influential industries. We refit the model leaving out one industry at a time (Section 5).")
    with st.expander("Plain-language guide to the methods", expanded=True):
        st.markdown("""- **Why quasi-Poisson?** Injuries are counts (0, 1, 2, ...), and Poisson regression is the standard model for counts. The 'quasi' version also lets the data vary more than a plain Poisson assumes, so the confidence ranges are not too narrow.
- **What does the offset do?** A group with more workers has more injuries simply because it has more people. The offset, log(workers), tells the model to compare injuries per worker (the rate), not raw counts.
- **Why compare 'size only' with 'size + industry'?** If the under-5 vs 1,000+ ratio stays about the same once industry is added, industry mix is not what creates the gap. This is the question of Section 2, answered with a model.
- **What does the F-test compare?** Model C forces every industry to share one size trend; Model D gives each industry its own. If D fits clearly better, the size effect is not the same everywhere.
- **What is a 'ratio per size step'?** Moving up one size group multiplies the rate by this number. Below 1 means the rate falls as workplaces get larger.
- **Why use both the slope and Spearman?** The slope uses injury counts and worker numbers, so large cells count more, and it gives an interpretable ratio. Spearman uses only the rank order of the rates, so extreme cells matter less. If both agree we are more confident; if they disagree, the verdict depends on the method.""")
    with st.expander("Technical details and full results"):
        st.write("Quasi-Poisson regression models injury counts with log(workers) as an offset and industry as a covariate. An F test "
                 "compares common and industry-specific size-rank slopes. Spearman measures monotonic rank association; the slope model "
                 "uses one step in the ordered size categories, not one additional worker.")
        t = d1["res"].sort_values(["group", "slope"])
        st.dataframe(pd.DataFrame({"Group": t.group.map(EN_G), "Industry": t.industry, "Ratio per size step": t.slope.round(2),
                                   "Slope verdict": t.j1.map(EN_V), "Spearman rho": t.rho.round(2), "Spearman verdict": t.js.map(EN_V)}),
                     hide_index=True)

# ========== 5 ==========
with st.container(border=True):
    st.subheader("5. Is the association driven by particular industries?")
    intro("An average can hide a few influential industries, and Section 4 showed that industries differ.",
          "Leave-one-industry-out: refit the size + industry model while excluding each industry in turn, and see how the under-5 vs 1,000+ ratio changes.")
    b = d1["base"]; loo = d1["loo"].copy()
    lv = ["Raises the average", "Little effect", "Lowers the average"]
    loo["effect"] = np.select([loo.ratio < b * 0.85, loo.ratio > b * 1.15], [lv[0], lv[2]], lv[1])
    loo = loo.sort_values("ratio")
    l, r = st.columns([7, 5])
    f = go.Figure()
    f.add_vrect(x0=b * 0.85, x1=b * 1.15, fillcolor="grey", opacity=0.2, line_width=0)
    f.add_vline(x=b, line_dash="dash")
    for k, colr in zip(lv, ["#d94801", "grey", "#2c7fb8"]):
        e = loo[loo.effect == k]
        f.add_trace(go.Scatter(x=e.ratio, y=[wrap(s) for s in e.industry], mode="markers+text", name=k,
                               marker=dict(color=colr, size=12), text=[f"{v:.1f}" if k != lv[1] else "" for v in e.ratio],
                               textposition="middle right"))
    plotly_base(f, 520, legend=dict(orientation="h", y=1.08), xaxis_title="Ratio (<5 vs 1,000+) when this industry is dropped",
                yaxis=dict(categoryorder="array", categoryarray=[wrap(s) for s in loo.industry]))
    l.plotly_chart(f, key="d1_loo")
    l.caption(f"Dashed line = all industries together ({b:.1f}). Grey band = within 15% of it.")
    up = loo[loo.ratio < b * 0.85].sort_values("ratio"); dn = loo[loo.ratio > b * 1.15].sort_values("ratio", ascending=False)
    n_ok = int(((loo.ratio >= b * 0.85) & (loo.ratio <= b * 1.15)).sum())
    cl = d1["cell"]; u5_total = cl.loc[cl.size_en == "<5", "workers"].sum()
    why = []
    for ind in up.industry:
        x = cl[(cl.industry_en == ind) & (cl.status == "ok")]
        a = x.loc[x.size_en == "<5", "rate"]; zz = x.loc[x.size_en == "1,000+", "rate"]
        sh = cl.loc[(cl.industry_en == ind) & (cl.size_en == "<5"), "workers"].sum() / u5_total * 100
        why.append(f"{ind}: own under-5 vs 1,000+ gap {a.iloc[0] / zz.iloc[0]:.1f} times, {sh:.0f}% of all under-5 workers"
                   if len(a) == 1 and len(zz) == 1 and zz.iloc[0] > 0 else f"{ind}: {sh:.0f}% of all under-5 workers")
    r.markdown(
        f"- <b style='color:#d94801'>Orange:</b> these industries raise the average. Without them the ratio falls: "
        + "; ".join(f"{i} ({v:.1f})" for i, v in zip(up.industry, up.ratio)) + ".\n"
        + (f"- **Why they raise it:** an industry pulls the pooled ratio ({b:.1f} times) up when it combines a wide small-vs-large gap "
           f"with many workers in small workplaces. " + "; ".join(why) + ".\n" if len(up) else "")
        + "- <b style='color:#2c7fb8'>Blue:</b> these industries lower the average (a smaller size gap than most). Without them the ratio rises: "
        + "; ".join(f"{i} ({v:.1f})" for i, v in zip(dn.industry, dn.ratio)) + ".\n"
        + f"- **Grey:** dropping any of the other {n_ok} industries changes the ratio by less than 15%, so no single one of them drives it.\n"
        + f"- So {b:.1f} times is an average, not a rule for every industry. Even so, the ratio stays well above 1 in every case.",
        unsafe_allow_html=True)
    next_line("Put the pieces together (Section 6).")

# ========== 6 ==========
with st.container(border=True):
    st.subheader("6. Conclusion")
    fac = d1["loo"].loc[d1["loo"].industry.str.startswith("Facility"), "ratio"].iloc[0]
    st.markdown(f"""1. Injury rates generally decrease with workplace size. This association persists after accounting for industry (about {b:.1f} times for <5 vs 1,000+ workers).
2. **But this is an average, not every industry.** Dropping facility management alone lowers the ratio to about {fac:.1f} times, and {g[2]} of {g.sum()} industries show no clear size effect. The pooled association should not be treated as a universal industry pattern.
3. Size effects differ by industry: {g[0]} decreasing in both methods, {g[1]} depend on the method, {g[2]} unclear.
4. From about 300 workers, rates cannot be told apart from 1,000+. Two cells (metal smelting and other various businesses, 1,000+ workers) mix in injured workers from rows with 0 workers, so they were excluded as suspect.
5. **Charts show where to look; the data tells whether it is real.** Metal smelting stood out most in the heatmap but its extreme rate was sensitive to injuries recorded in zero-worker rows. Facility management also stands out in the charts, and dropping it alone lowers the pooled ratio noticeably.""")
    st.markdown("##### Limitations")
    st.write("These are aggregated industry-by-size data, not individual workplace or worker risks. The data do not establish why size is "
             "associated with injury rates. Denominator mismatch may remain; regression excludes two suspect pooled cells, whereas "
             "standardization tests removal of zero-worker cases within its common industries.")
    st.write("Industries highlighted in other tabs were chosen from the Project 2 charts. Metal smelting is one of them, yet the checks in "
             "Section 3 show that its extreme rate is sensitive to data problems, so those selections should be read with this in mind.")
    st.markdown("##### Next question")
    st.write("What kinds of accidents and working conditions characterize high-risk groups?")
