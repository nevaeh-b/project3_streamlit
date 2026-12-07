"""Data 2 tab: Text analysis of accident reports (port of Data2/)."""
import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data2_calc as C
from common import DATA, GREEN, big_card, box, html_table, learn, load_data1, load_data2, next_q, plotly_base

D = load_data2()
META = D["meta"]
TEXT = META["재해개요"].astype(str).values
G4, HT, EN_I, EN_T = C.G4, C.HEAT_TYPES, C.EN_INDUSTRY, C.EN_TYPE


@st.cache_resource
def overview_stats():
    X = D["X"]["raw"]
    f = np.array(D["feats"]["raw"])
    n, p = X.shape
    doc_freq = np.asarray((X > 0).sum(axis=0)).ravel()
    mean_tfidf = np.asarray(X.mean(axis=0)).ravel()
    nz_mean = np.asarray(X.sum(axis=0)).ravel() / doc_freq
    top = np.argsort(-nz_mean, kind="stable")[:20]
    means = {k: pd.Series(np.asarray(D["X"][k].mean(axis=0)).ravel(), index=D["feats"][k]) for k in ("raw", "clean", "final")}
    return dict(n=n, p=p, f=f, doc_freq=pd.Series(doc_freq, f), mean_tfidf=pd.Series(mean_tfidf, f),
                nz_mean=pd.Series(nz_mean, f), sparsity=(1 - X.nnz / (n * p)) * 100,
                avg_features=float(np.asarray((X > 0).sum(axis=1)).mean()),
                rare_count=int((doc_freq == 1).sum()), rare_ratio=(doc_freq == 1).mean() * 100,
                nonzero_table=pd.DataFrame({"Feature": f[top], "DF": doc_freq[top], "Nonzero_Mean_TFIDF": nz_mean[top]}),
                means=means, preview=np.asarray(X[:50, :100].todense()))


@st.cache_resource
def heat_tables():
    left = C.row_share(C.heat_table(D, "tok"))
    right = C.row_share(C.heat_table(D, "re"))
    gap = left.copy(); gap["값"] = right["값"].values - left["값"].values
    return left, right, gap, {m: C.mix_table(D, m) for m in ("re", "tok")}, C.rank_table(D), C.kkim_split(D), C.explosion_split(D)


def hypothesis_note():
    st.markdown("**Hypothesis (from Data 1):** Smaller workplaces have higher accident rates. **Fit:** Food, Shipbuilding. "
                "**No fit:** Chemical & rubber, Metal smelting (larger workplaces had higher rates). "
                "Here we check how accidents differ between the two groups.")


def chart_note(t):
    st.markdown(f"<p style='color:#555;font-size:92%;margin:4px 0 10px'><b>About this chart:</b> {t}</p>", unsafe_allow_html=True)


def reports(idx, pattern, tok=None, height=380):
    rows = C.report_rows(D, idx, pattern, tok)
    df = pd.DataFrame({"Report": [r[0] for r in rows]})
    if tok is not None:
        df["Keyword score"] = ["Counted" if r[1] else "<b style='color:#c0392b'>Missed</b>" for r in rows]
    html_table(df, height)


st.header("Data 2: Text Analysis")
sub = st.segmented_control("Section", ["Data Overview", "Preprocessing", "Industry Comparison"], default="Data Overview",
                           key="d2_sub", label_visibility="collapsed") or "Data Overview"
S = overview_stats()

# =====================================================================
if sub == "Data Overview":
    st.subheader("01. Dataset & Vectorization")
    st.write("Industrial Accident High-Risk Factors (SIF) Archive")
    c = st.columns(3)
    with c[0]: big_card("Documents", f"{S['n']:,}")
    with c[1]: big_card("Original Variables", META.shape[1] - 1)
    with c[2]: big_card("TF-IDF Features", f"{S['p']:,}")
    st.caption("This dataset contains 2,573 industrial accident records from the SIF Archive. Each document describes the circumstances "
               "of an industrial accident. We use the accident descriptions for text analysis.")
    c = st.columns(3)
    for col, (t, d) in zip(c, [("Step 1. Original Text", "Accident descriptions"), ("Step 2. Tokenization", "Korean morphological analysis using Kiwi"),
                               ("Step 3. TF-IDF", "Document-term matrix with TF-IDF weights")]):
        with col: big_card(t, "", sub=d, bg="white")
    st.caption("A feature is a token used to represent a document numerically. TF-IDF assigns weights based on how frequently a token "
               "appears in a document and how rare it is across all documents.")
    st.markdown("#### TF-IDF Matrix Preview")
    st.caption("For visualization purposes, only the first 50 documents and 100 features of the full TF-IDF matrix are displayed. "
               "White indicates zero values, and darker green indicates higher TF-IDF weights.")
    hm = go.Figure(go.Heatmap(z=S["preview"], x=np.arange(1, 101), y=np.arange(1, 51), colorscale=[[0, "white"], [1, "seagreen"]],
                              hovertemplate="doc %{y}, feature %{x}: %{z:.3f}<extra></extra>"))
    st.plotly_chart(plotly_base(hm, 400, xaxis_title="Feature Index", yaxis_title="Document Index"), key="d2_prev")
    st.caption("The statistics below are calculated using the entire TF-IDF matrix.")
    c = st.columns(2)
    with c[0]: big_card("Zero Values (Sparsity)", f"{S['sparsity']:.2f}%", bg="white")
    with c[1]: big_card("Average Unique Features per Document", f"{S['avg_features']:.2f}", bg="white")
    learn("Most values are zero, indicating that the TF-IDF matrix is sparse.<br>Although the entire dataset contains 4,711 unique "
          "features, each accident description contains only 36.77 unique features on average.")
    st.divider()

    st.subheader("02. Feature Distribution")
    st.markdown("**Document Frequency (DF):** The number of documents containing a feature  \n"
                "**Mean TF-IDF:** The average TF-IDF weight of a feature across all documents, including zeros")
    dist = st.selectbox("Select Metric", ["Document Frequency", "Mean TF-IDF"], key="d2_dist")
    v = S["doc_freq"] if dist == "Document Frequency" else S["mean_tfidf"]
    l, r = st.columns(2)
    f = px.histogram(x=v.values, nbins=50, color_discrete_sequence=[GREEN])
    l.plotly_chart(plotly_base(f, 400, title=f"Distribution of {dist}", xaxis_title=dist, yaxis_title="Number of Features"), key="d2_h1")
    if dist == "Document Frequency":
        grp = pd.cut(v, [0, 1, 2, 5, 20, 100, np.inf], labels=["1", "2", "3-5", "6-20", "21-100", "101+"]).value_counts(sort=False)
        f = go.Figure(go.Bar(x=grp.index.astype(str), y=grp.values, text=grp.values, textposition="outside", marker_color=GREEN))
        plotly_base(f, 400, title="Detailed Distribution of DF", xaxis_title="Document Frequency Range", yaxis=dict(range=[0, 3000], title="Number of Features"))
    else:
        f = px.histogram(x=np.log10(v.values), nbins=50, color_discrete_sequence=[GREEN])
        plotly_base(f, 400, title="Detailed Distribution of Mean TF-IDF", xaxis_title="Log10(Mean TF-IDF)", yaxis_title="Number of Features")
    r.plotly_chart(f, key="d2_h2")
    q = v.quantile([0, .25, .5, .75, 1]).values
    c = st.columns([1, 2, 1])
    c[1].dataframe(pd.DataFrame({"Statistic": ["Min.", "1st Qu.", "Median", "Mean", "3rd Qu.", "Max."],
                                 "Value": [q[0], q[1], q[2], v.mean(), q[3], q[4]]}), hide_index=True, width="stretch")
    c = st.columns(2)
    with c[0]: big_card("Rare Features (DF = 1)", S["rare_count"], bg="white")
    with c[1]: big_card("Proportion of Rare Features", f"{S['rare_ratio']:.2f}%", bg="white")
    if dist == "Document Frequency":
        learn("1. The distribution is strongly right-skewed.<br>2. Approximately 76.7% of features appear in five or fewer documents.<br>"
              "3. The median DF is 2, while the mean is approximately 20.<br><br>A small number of highly frequent features pull the mean upward.")
    else:
        learn("1. The original distribution is strongly right-skewed.<br>2. The log-transformed distribution reveals variation among features "
              "with low weights.<br>3. The median is 0.000190, while the mean is 0.001056.<br><br>Most features have low average weights, "
              "while a few features have relatively high weights.")
    next_q("1. Which features have the highest and lowest values?<br>2. Should extremely high or low values be treated as outliers?")
    st.divider()

    st.subheader("03. Feature Exploration")
    st.write("Explore features with the highest and lowest values based on Document Frequency or Mean TF-IDF.")
    c = st.columns(3)
    met = c[0].selectbox("Metric", ["Document Frequency", "Mean TF-IDF"], key="d2_fm")
    rk = c[1].selectbox("Ranking", ["Top", "Bottom"], key="d2_fr")
    nn = c[2].slider("Number of Features", 1, 20, 10, key="d2_fn")
    v = S["doc_freq"] if met == "Document Frequency" else S["mean_tfidf"]
    sel = v.sort_values(ascending=(rk == "Bottom"), kind="stable").head(nn)
    lab = [f"{x} ({x / S['n'] * 100:.2f}%)" for x in sel.values] if met == "Document Frequency" else [f"{x:.6f}" for x in sel.values]
    xmax = max(10 if met == "Document Frequency" else 0.0002, sel.max()) * 1.3
    f = go.Figure(go.Bar(x=sel.values[::-1], y=sel.index[::-1], orientation="h", marker_color=GREEN, text=lab[::-1], textposition="outside"))
    st.plotly_chart(plotly_base(f, 450, title=f"{rk} {nn} Features", xaxis=dict(range=[0, xmax], title=met)), key="d2_rank")
    learn("1. High-ranking features include many date-related terms and grammatical elements.<br>2. Many features share the lowest document "
          "frequency (DF = 1).<br><br>Frequently occurring features do not necessarily provide meaningful information about accident characteristics."
          "<br><br><b>Preliminary Preprocessing Decision</b><br>Remove date-related terms and unnecessary grammatical elements that provide little information about accident.")
    next_q("1. Are all these rare features unnecessary?<br>2. Are these features rare because of tokenization errors or irrelevant terms, "
           "or because they describe specific accident characteristics?", "Next Question")
    st.divider()

    st.subheader("04. Relationship Exploration")
    st.markdown("#### Document Frequency and Mean TF-IDF")

    def scatter(y, ytitle, title, key, h=400):
        f = go.Figure(go.Scattergl(x=S["doc_freq"].values, y=y.values, mode="markers", text=S["f"],
                                   marker=dict(color="rgba(46,139,87,0.35)", size=6),
                                   hovertemplate="%{text}<br>DF %{x}, %{y:.5f}<extra></extra>"))
        st.plotly_chart(plotly_base(f, h, title=title, xaxis_title="Document Frequency", yaxis_title=ytitle), key=key)
    scatter(S["mean_tfidf"], "Mean TF-IDF", "DF vs Mean TF-IDF", "d2_s1")
    learn("Document frequency and Mean TF-IDF show a positive relationship.")
    next_q("1. Are more frequent features really more important?<br>2. Could this relationship be influenced by the fact that 49.10% of "
           "features appear in only one document?")
    st.markdown("#### Alternative Approach")
    st.write("Mean TF-IDF includes many zero values from documents that do not contain the feature. To reduce the effect of these zero "
             "values, we calculate Nonzero Mean TF-IDF.")
    c = st.columns(2)
    with c[0]: big_card("Mean TF-IDF", "", sub="<b>Sum of TF-IDF / Total Documents</b><br>Includes all documents.", bg="white")
    with c[1]: big_card("Nonzero Mean TF-IDF", "", sub="<b>Sum of TF-IDF / Document Frequency</b><br>Includes only documents containing the feature.", bg="white")
    st.caption("A rare feature may have a low Mean TF-IDF because most documents do not contain it, even if it has a high weight in the documents where it appears.")
    c = st.columns(2)
    with c[0]: scatter(S["mean_tfidf"], "Mean TF-IDF", "DF vs. Mean TF-IDF", "d2_s2")
    with c[1]: scatter(S["nz_mean"], "Nonzero Mean TF-IDF", "DF vs. Nonzero Mean TF-IDF", "d2_s3")
    st.caption("Each point represents one feature. Both plots use Document Frequency on the x-axis. The left plot uses Mean TF-IDF, while "
               "the right plot uses Nonzero Mean TF-IDF on the y-axis. Hover a point to see the feature.")
    learn("1. After excluding zero values, a negative relationship appears.<br>2. Some rare features have high TF-IDF weights in the "
          "documents where they appear.<br><br>Averaging across all documents may hide the importance of rare features within individual documents.")
    next_q("1. Which rare features have high Nonzero Mean TF-IDF values?<br>2. Do they provide meaningful information about accidents?")
    st.markdown("#### Exploring Rare Features")
    st.write("19 out of the top 20 features (95%) have a document frequency of 1.")
    l, r = st.columns(2)
    l.dataframe(S["nonzero_table"].style.format({"Nonzero_Mean_TFIDF": "{:.6f}"}), hide_index=True, height=350, width="stretch")
    with r.container(border=True):
        st.markdown("#### Explore a Feature")
        feats = S["nonzero_table"]["Feature"].tolist()
        rf = st.selectbox("Select Feature", feats, index=feats.index("청소차") if "청소차" in feats else 0, key="d2_rare")
        st.write(f"Document Frequency: {S['doc_freq'][rf]}  \nNonzero Mean TF-IDF: {S['nz_mean'][rf]:.6f}")
        st.markdown("**Original Accident Description**")
        idx = np.where(np.asarray(D["X"]["raw"][:, D["col"]["raw"][rf]].todense()).ravel() > 0)[0]
        st.write("\n\n".join(TEXT[idx]))
    learn("Some rare features provide specific information about accident characteristics.<br><br><b>Preprocessing Decision</b><br>"
          "Low document frequency does not necessarily mean low importance.<br>-> Do not automatically remove features with DF = 1.")
    st.divider()
    st.subheader("05. Final Preprocessing Strategy")
    c = st.columns(2)
    c[0].markdown("<h4 style='color:firebrick'>Remove</h4>\n\n- Date-related expressions\n- Unnecessary grammatical elements\n"
                  "- Common terms with little information about accident characteristics", unsafe_allow_html=True)
    c[1].markdown("<h4 style='color:seagreen'>Preserve</h4>\n\n- Rare features with meaningful information\n- Specialized industrial terms\n"
                  "- Features describing specific accident characteristics", unsafe_allow_html=True)
    st.caption("Preprocessing decisions are based on both statistical patterns and the meaning of features.")

# =====================================================================
elif sub == "Preprocessing":
    fr, fc, ff = (set(D["feats"][k]) for k in ("raw", "clean", "final"))
    st.subheader("01. First Preprocessing")
    st.write("Based on our exploration, we applied three preprocessing rules.")
    c = st.columns(3)
    with c[0]: big_card("Date Expressions", "", sub="Remove date expressions using regular expressions.<br><b>Example</b>: 2019년 1월경", bg="white")
    with c[1]: big_card("Grammatical Elements", "", sub="Remove particles and endings using Kiwi POS tag.<br><b>POS Tags</b>: J, E "
                        "(J: Particles(조사), E: Endings(어미))", bg="white")
    with c[2]: big_card("Stopwords", "", sub="Remove selected common and placeholder terms.<br><b>Removed Terms</b>: OO, 00, 재해, 자가, 사업장, 중", bg="white")
    st.markdown("#### Problem During Preprocessing")
    c = st.columns(3)
    with c[0]: big_card("Original Features", f"{len(fr):,}", bg="white")
    with c[1]: big_card("Removed Features", 72, bg="white")
    with c[2]: big_card("New Features", 17, color="firebrick", bg="white")
    learn("Although preprocessing was intended to remove unnecessary features, 17 new features appeared.", "Unexpected Finding")
    next_q("Why did new features appear after removing unnecessary terms?", "Next Question")
    st.markdown("#### Problem Identification & Solution")
    st.write("Removing date expressions before tokenization changed the tokenization results of some industrial terms.")
    c = st.columns(2)
    with c[0]: big_card("Initial Method", "", sub="Remove dates -> Tokenize -> TF-IDF<hr><b>Example</b><br><span style='color:firebrick;font-size:20px;"
                        "font-weight:bold'>전동호이스트 -> 전동 / 호 / 이스트</span><br>The original industrial term was incorrectly split.", bg="white")
    with c[1]: big_card("Improved Method", "", sub="Tokenize -> Remove selected tokens -> TF-IDF<hr><b>Example</b><br><span style='color:seagreen;"
                        "font-size:20px;font-weight:bold'>전동호이스트 -> 전동호이스트</span><br>Original token boundaries are preserved using token position information.", bg="white")
    st.markdown("#### Results of First Preprocessing")
    c = st.columns(4)
    with c[0]: big_card("Remaining Features", f"{len(fc):,}", bg="white")
    with c[1]: big_card("Removed Features", len(fr - fc), color="seagreen", bg="white")
    with c[2]: big_card("New Features", len(fc - fr), color="seagreen", bg="white")
    with c[3]: big_card("Rare Feature Retention", "99.52%", color="seagreen", bg="white", sub="2302 out of 2313 original rare features preserved.")
    learn("1. The improved method removes unnecessary features without introducing new features.<br>2. Most original rare features are preserved."
          "<br><br>The order of preprocessing steps can affect tokenization results. Tokenizing before removing unnecessary terms helps preserve original industrial terms.")
    st.divider()

    st.subheader("02. Second Preprocessing")
    st.write("Are unnecessary features still present after the first preprocessing?")
    c = st.columns(2)
    stage = c[0].radio("Selected Dataset", ["Original", "First Preprocessing", "Second Preprocessing"], horizontal=True, key="d2_stage")
    nn = c[1].slider("Number of Features", 1, 20, 20, key="d2_pn")
    mm = S["means"]; key = {"Original": "raw", "First Preprocessing": "clean", "Second Preprocessing": "final"}[stage]
    sel = mm[key].sort_values(ascending=False, kind="stable").head(nn)
    xmax = max(m.max() for m in mm.values()) * 1.2
    f = go.Figure(go.Bar(x=sel.values[::-1], y=sel.index[::-1], orientation="h", marker_color=GREEN,
                         text=[f"{x:.6f}" for x in sel.values[::-1]], textposition="outside"))
    st.plotly_chart(plotly_base(f, 450, title=f"Top {nn} Features", xaxis=dict(range=[0, xmax], title="Mean TF-IDF")), key="d2_prep")
    learn("1. Some unnecessary grammatical elements and punctuation marks remain after the first preprocessing.<br>2. In particular, 하 and 되 "
          "still have relatively high Mean TF-IDF values.<br><br>The initial preprocessing rules were not sufficient to remove all unnecessary features."
          "<br><br><b>Additional Stopword Removal</b><br>Remove six additional features: 하, 되, (, ), 내, ,(쉼표)")
    st.markdown("#### L2 Normalization")
    st.write("L2 normalization scales each document vector to unit length while preserving its direction.")
    st.latex(r"\hat{v}=\frac{v}{\|v\|_2}")
    st.markdown("Removing features changes the length of document vectors.  \n**Therefore, L2 normalization was applied again before calculating cosine similarity.**")
    c = st.columns(3)
    with c[0]: big_card("Before", f"{len(fc):,}", bg="white")
    with c[1]: big_card("Removed Features", len(fc) - len(ff), bg="white")
    with c[2]: big_card("After", f"{len(ff):,}", bg="white")
    st.divider()

    st.subheader("03. Cosine Similarity Comparison")
    st.write("How did preprocessing affect the similarity between accident descriptions?")
    with st.container(border=True):
        st.markdown("#### Cosine Similarity")
        st.latex(r"\cos(\theta)=\frac{A\cdot B}{\|A\|\|B\|}")
        st.caption("Measures the similarity between two document vectors. For nonnegative TF-IDF vectors, cosine similarity ranges from 0 to 1. "
                   "Values closer to 1 indicate more similar feature patterns.")
    c = st.columns(2)
    with c[0]: big_card("Documents", f"{S['n']:,}", bg="white")
    with c[1]: big_card("Document Pairs", f"{math.comb(S['n'], 2):,}", bg="white")
    l, r = st.columns([2, 1])
    l.image(str(DATA / "cosine_plot.png"), width="stretch")
    cs = pd.read_csv(DATA / "cosine_summary.csv")
    for k in ("Original", "First", "Second"):
        cs[k] = cs[k].map("{:.5f}".format)
    cs.loc[2, "Second"] = f"<span style='border:2px solid firebrick;padding:3px'>{cs.loc[2, 'Second']}</span>"
    with r.container(border=True):
        st.markdown("#### Summary Statistics")
        html_table(cs)
    st.caption("Red squares highlight the maximum similarities after preprocessing.")
    learn("1. Mean and median cosine similarity decreased after preprocessing.<br>2. However, the maximum similarity increased to 1.0.<br><br>"
          "Preprocessing does not affect all document pairs in the same way. While overall similarity decreased, some documents became more similar.")
    next_q("1. Which document pair reached a cosine similarity of 1.0?<br>2. Did preprocessing remove important accident information, "
           "resulting in identical vectors?<br>3. Why did some document pairs become less similar after preprocessing?")
    st.divider()

    st.subheader("04. Document Pair Comparison")
    st.markdown("Explore how preprocessing affected individual document pairs.  \n**Maximum Similarity:** A document pair that reached a "
                "similarity of 1.0 after preprocessing.  \n**Decreased Similarity:** The document pair with the largest similarity decrease after the first preprocessing.")
    pdx = pd.read_csv(DATA / "pair_data.csv")
    case = st.radio("Select Case", pdx["Case"].tolist(), horizontal=True, key="d2_case")
    p = pdx[pdx["Case"] == case].iloc[0]
    c = st.columns(3)
    for col, k, t in zip(c, ("Original", "First", "Second"), ("Original", "First Preprocessing", "Second Preprocessing")):
        with col: big_card(t, f"{p[k]:.5f}", bg="white")
    c = st.columns(2)
    for col, k in zip(c, ("Doc_A", "Doc_B")):
        with col.container(border=True):
            st.markdown(f"#### Document #{int(p[k])}")
            st.write(TEXT[int(p[k]) - 1])
    learn("The two documents describe nearly identical accident circumstances.<br>Removing dates and grammatical elements increased their "
          "similarity without apparent loss of key accident information." if case == "Maximum Similarity" else
          "The two documents share similar date expressions and common terms but describe different accidents.<br>Removing these "
          "expressions substantially reduced their similarity.")
    st.divider()

    st.subheader("05. Final Dataset")
    c = st.columns(3)
    with c[0]: big_card("Documents", f"{S['n']:,}", bg="white")
    with c[1]: big_card("Final Features", f"{len(ff):,}", bg="white")
    with c[2]: big_card("Removed Features", len(fr) - len(ff), bg="white")
    learn("All original documents were retained while unnecessary features were removed.<br>The final TF-IDF matrix will be used for further accident analysis.", "Final Result")
    with st.container(border=True):
        st.markdown("#### Limitations")
        st.markdown("""**1. Dataset Coverage**: The SIF Archive may not represent all industrial accidents.
**2. Remaining Noise**: Preserving rare features may also retain some irrelevant terms and tokenization errors.
**3. Limited Validation**: The selected document pairs illustrate preprocessing effects but cannot guarantee information preservation across all documents.
**4. Semantic Limitations**: TF-IDF does not fully capture word order or contextual meaning.
**5. Tokenization Limitations**: Morphological analysis may produce tokens that are difficult to interpret independently. For example, "끼어" may be represented as "끼". This limitation should be considered when interpreting keywords in the following analysis.""")

# =====================================================================
else:
    left, right, gap, mixes, ranks, kk, ex = heat_tables()
    # ---- Connecting Data 1 and Data 2 ----
    st.subheader("Connecting Data 1 and Data 2")
    st.write("Based on the workplace-size patterns observed in Data 1, we selected two industries that generally fit our hypothesis and two industries that show exceptions.")
    st.caption("Accident rates by workplace size, 2020–2024")
    rate = load_data1()["rate"]
    SL = ["<5", "5 to 9", "10 to 19", "20 to 29", "30 to 49", "50 to 99", "100 to 299", "300 to 499", "500 to 999", "1,000+"]
    cards = [("식료품제조업", "Food", True, "Generally decreasing trend"), ("선박건조및수리업", "Shipbuilding", True, "Extremely high rate in small workplaces"),
             ("금속제련업", "Metal smelting", False, "Generally increasing trend"), ("화학및고무제품제조업", "Chemical & rubber", False, "Sharp increase in the largest workplaces")]
    cols = st.columns(2) + st.columns(2)
    for col, (ind, title, fit, desc) in zip(cols, cards):
        rs = rate[(rate.industry == ind) & rate.year.between(2020, 2024) & (rate.workers > 0)].groupby("size_en")[["cases", "workers"]].sum().reindex(SL)
        y = rs.cases / rs.workers * 100
        with col.container(border=True):
            st.markdown(f"**{title}**")
            f = go.Figure(go.Scatter(x=SL, y=y, mode="lines+markers+text", text=[f"{v:.2f}" if pd.notna(v) else "" for v in y],
                                     textposition="top center", line=dict(color=GREEN), textfont=dict(size=10)))
            plotly_base(f, 230, margin=dict(l=5, r=5, t=10, b=5), yaxis=dict(range=[0, np.nanmax(y) * 1.25], title="Accident Rate (%)"),
                        xaxis=dict(tickangle=-45, tickfont=dict(size=10)))
            st.plotly_chart(f, key=f"d2_conn_{title}")
            st.markdown(f"<b style='color:{'seagreen' if fit else 'firebrick'}'>{'Hypothesis Fit' if fit else 'Hypothesis Exception'}</b><br>"
                        f"<span style='font-size:13px'>{desc}</span>", unsafe_allow_html=True)
    st.caption("Note: Each plot uses a different y-axis scale. Some rates may be unstable due to small worker populations.")
    next_q("Do these four industries show different accident characteristics in their accident descriptions?", "Next Question")
    st.divider()

    # ---- 01 heatmaps ----
    st.subheader("01. Accident Type Comparison")
    st.write("Which industry has the most of each accident type?")
    hypothesis_note()
    st.write("Black boxes = the main accident type we expected for each industry. **Pick a cell** below the maps to read the reports behind it.")
    n = META["업종4"].value_counts()
    xl = [f"{EN_I[g]}<br>(n={n[g]})" for g in G4]

    @st.fragment
    def heat_section():
        if "d2_cell_ind" not in st.session_state:
            st.session_state.d2_cell_ind, st.session_state.d2_cell_type = "금속제련", "끼임"
        sel = (st.session_state.d2_cell_ind, st.session_state.d2_cell_type)

        def heat(h, title, diff=False, token=False):
            Z = h.pivot(index="유형", columns="업종", values="값").reindex(index=HT[::-1], columns=G4)
            yl = [f"{EN_T[t]}<br>'{C.ACC_TYPES[t]['tok']}'" if token else EN_T[t] for t in HT[::-1]]
            if diff:
                lim = np.abs(Z.values).max()
                txt = np.vectorize(lambda v: "0" if round(v) == 0 else f"{round(v):+d}")(Z.values)
                cs, zmin, zmax = [[0, "#3b6fb6"], [0.5, "white"], [1, "#c0392b"]], -lim, lim
            else:
                txt = np.vectorize(lambda v: f"{v:.0f}%")(Z.values)
                cs, zmin, zmax = [[0, "white"], [1, "seagreen"]], 0, 70
            f = go.Figure(go.Heatmap(z=Z.values, x=xl, y=yl, text=txt, texttemplate="%{text}", colorscale=cs, zmin=zmin, zmax=zmax,
                                     showscale=False, xgap=2, ygap=2, textfont=dict(size=14), hoverinfo="skip"))
            for g, t in C.HYPOTHESIS.items():
                xi, yi = G4.index(g), HT[::-1].index(t)
                f.add_shape(type="rect", x0=xi - .5, x1=xi + .5, y0=yi - .5, y1=yi + .5, line=dict(color="black", width=3))
            xi, yi = G4.index(sel[0]), HT[::-1].index(sel[1])
            f.add_shape(type="rect", x0=xi - .45, x1=xi + .45, y0=yi - .45, y1=yi + .45, line=dict(color="#222", width=2, dash="dash"))
            return plotly_base(f, 600, title=dict(text=f"<b>{title}</b>"), xaxis=dict(side="bottom", tickfont=dict(size=11)))
        c = st.columns(3)
        c[0].plotly_chart(heat(left, "Keyword score (TF-IDF)", token=True), key="d2_hl")
        c[1].plotly_chart(heat(right, "% of reports"), key="d2_hr")
        c[2].plotly_chart(heat(gap, "Difference (%p)", diff=True), key="d2_hd")
        chart_note("Left: keyword score, using one keyword per accident type (shown under each row name). Middle: % of reports that mention "
                   "the accident in any wording (reports that mention it / all reports in the industry). Each row is split across the 4 industries "
                   "(row = 100%), so the same cell can be compared directly. Right = middle − left. Red = the keyword score is too low, blue = too high.")
        learn("1. Food and Shipbuilding boxes are the highest in their rows on both maps.<br>2. Two boxes change substantially: Metal smelting "
              "caught-in (+15) and Chemical & rubber explosion (+10).<br>3. The biggest gaps are in the Metal smelting column: caught-in +15, "
              "struck against +14, fall +13. Metal smelting reports often use words the keyword misses ('끼어', '충돌', '추락'). Struck against "
              "is also rare (1 to 14 reports per industry), so a single report moves that row a lot.")
        next_q("1. Why do the two metrics differ for caught-in accidents in Metal smelting?<br>2. Why do the two metrics differ for explosions in Chemical & rubber?")
        st.divider()
        a, b = st.columns(2)
        a.selectbox("Industry", G4, format_func=EN_I.get, key="d2_cell_ind")
        b.selectbox("Accident type", HT, format_func=EN_T.get, key="d2_cell_type")
        ind, typ = st.session_state.d2_cell_ind, st.session_state.d2_cell_type
        acc = C.ACC_TYPES[typ]
        idx = np.where((META["업종4"] == ind).values & META["재해개요"].astype(str).str.contains(acc["re"]).values)[0]
        tk = D["col"]["final"].get(acc["tok"])
        caught = int((np.asarray(D["X"]["final"][idx][:, [tk]].todense()).ravel() > 0).sum()) if (len(idx) and tk is not None) else 0
        st.markdown(f"##### Reports: {EN_I[ind]} × {EN_T[typ]}")
        st.write(f"{len(idx)} reports mention this accident. The keyword '{acc['tok']}' counts {caught} of them.")
        if len(idx):
            reports(idx, acc["re"], acc["tok"])
        else:
            st.info("No reports for this cell.")
    heat_section()
    st.divider()

    # ---- 02 ----
    st.subheader("02. Exploring Metric Differences")
    st.markdown("#### 2-1. Do the methods agree?")
    st.write("For each industry we take the accident type we expected (black boxes in section 01) and check its rank among the 4 industries under 3 ways of counting.")
    r = ranks.copy()
    moved = r.groupby("업종")["순위"].nunique() > 1
    c = st.columns(4)
    for col, g in zip(c, G4):
        e = r[r["업종"] == g]
        colr = "firebrick" if moved[g] else "grey"
        f = go.Figure(go.Scatter(x=e["방법"], y=e["순위"], mode="lines+markers+text", text=e["순위"], textposition="top center",
                                 line=dict(color=colr, width=3), marker=dict(size=11)))
        f.add_hrect(y0=0.6, y1=1.4, fillcolor="#efefef", line_width=0, layer="below")
        plotly_base(f, 300, title=dict(text=f"<b>{EN_I[g]}</b><br><sup>= {EN_T[C.HYPOTHESIS[g]].lower()}</sup>"),
                    yaxis=dict(range=[4.4, 0.6], tickvals=[1, 2, 3, 4], title="Rank"), xaxis=dict(tickfont=dict(size=10)))
        col.plotly_chart(f, key=f"d2_rank_{g}")
    chart_note("Rank 1 = the highest of the 4 industries. Grey = same rank every time, red = the rank changes.")
    learn("2 of the 4 industries change rank: Chemical & rubber and Metal smelting. We look at these two below.")

    st.markdown("#### 2-2. Metal smelting: the same accident, written differently")
    k = kk.copy()
    f = go.Figure()
    for part, colr in (("Counted", "#b3b3b3"), ("Missed", "firebrick")):
        e = k[k["구분"] == part].set_index("업종").reindex(G4[::-1])
        f.add_trace(go.Bar(y=[EN_I[g] for g in e.index], x=e["비율"], orientation="h", name=part, marker_color=colr,
                           text=[f"{v:.1f}%" if v >= 3 else "" for v in e["비율"]], textposition="inside", insidetextanchor="middle",
                           textfont=dict(color="white")))
    tot = k.groupby("업종")["비율"].sum().reindex(G4[::-1])
    f.add_trace(go.Scatter(y=[EN_I[g] for g in tot.index], x=tot.values, mode="text", text=[f"{v:.1f}%" for v in tot.values],
                           textposition="middle right", showlegend=False))
    st.plotly_chart(plotly_base(f, 300, barmode="stack", legend=dict(orientation="h", y=1.15), xaxis=dict(ticksuffix="%", range=[0, tot.max() * 1.15])), key="d2_kkim")
    chart_note("% of reports about caught-in accidents. Red = missed by the keyword score.")
    sm = (META["업종4"] == "금속제련").values
    caught_k = C.col(D, "끼이") > 0
    s = META["재해개요"].astype(str)
    i1 = np.where(sm & s.str.contains("끼여").values & caught_k)[0][:1]
    i2 = np.where(sm & s.str.contains("끼어").values & ~caught_k)[0][:1]
    ex_rows = C.report_rows(D, list(i1) + list(i2), "끼여|끼어")
    html_table(pd.DataFrame({"Example": [r[0] for r in ex_rows], "Keyword score": ["Counted", "<b style='color:firebrick'>Missed</b>"][:len(ex_rows)]}))
    learn("Metal smelting often writes '끼어', which the keyword score misses. The same happens with falls: Metal smelting writes '추락' instead "
          "of '떨어지' in 11.5% of reports (about 3% in the other industries).")

    st.markdown("#### 2-3. Chemical & rubber: why it was 2nd on the keyword score")
    st.write("On explosion, Metal smelting had a higher keyword score than Chemical & rubber, but explosion appeared in fewer of its reports. So we compare the two industries.")
    e = ex.set_index("업종").loc[["화학·고무", "금속제련"]]
    c = st.columns(2)
    for col, (fld, title, fmt) in zip(c, (("비율", "How often (% of reports)", "{:.1f}%"), ("가중치", "How strongly (TF-IDF)", "{:.3f}"))):
        v = e[fld]
        f = go.Figure(go.Bar(x=[EN_I[g] for g in e.index], y=v.values, text=[fmt.format(x) for x in v.values], textposition="inside",
                             textfont=dict(color="white", size=16), marker_color=["firebrick" if x == v.max() else "#b3b3b3" for x in v.values], width=0.55))
        f.add_annotation(x=EN_I["금속제련"], y=v["금속제련"], text=f"<b>only {e.loc['금속제련', '문서수']} reports</b>", showarrow=False,
                         yshift=14, font=dict(color="firebrick"))
        col.plotly_chart(plotly_base(f, 360, title=dict(text=f"<b>{title}</b>"), yaxis=dict(visible=False, range=[0, v.max() * 1.18])), key=f"d2_ex_{fld}")
    chart_note("Left = share of reports that mention explosion (Chemical & rubber 41 of 245, Metal smelting 3 of 26). Right = mean TF-IDF of '폭발' "
               "in those reports only, i.e. how much weight the word carries inside them. Keyword score = left × right: Chemical & rubber "
               "0.167 × 0.182 ≈ 0.030, Metal smelting 0.115 × 0.303 ≈ 0.035.")
    learn("Chemical & rubber mentions explosion in more reports (16.7% vs 11.5%). Metal smelting still ranks higher on the keyword score because "
          "the word carries more weight in its 3 reports. So the score mixes how often and how strongly, and the gap is small, so one report "
          "could flip the rank. To compare how common an accident is, the share of reports is safer. So in section 03 we use the share of "
          "reports as the main measure, and keep the keyword score only as a check.")
    st.divider()

    # ---- 03 ----
    st.subheader("03. Hypothesis Fit vs. Exception")
    hypothesis_note()
    st.markdown("#### 3-1. What does each industry's accident mix look like?")

    @st.fragment
    def mix_section():
        meas = st.radio("Measure", ["re", "tok"], horizontal=True, key="d2_meas", label_visibility="collapsed",
                        format_func={"re": "% of reports", "tok": "Keyword score (TF-IDF)"}.get)
        h = mixes[meas]
        Z = h.pivot(index="유형", columns="업종", values="값").reindex(index=HT[::-1], columns=G4)
        f = go.Figure(go.Heatmap(z=Z.values, x=[EN_I[g] for g in G4], y=[EN_T[t] for t in HT[::-1]],
                                 text=np.vectorize(lambda v: f"{v:.0f}%")(Z.values), texttemplate="%{text}", textfont=dict(size=14),
                                 colorscale=[[0, "white"], [1, "seagreen"]], zmin=0, zmax=45, showscale=False, xgap=2, ygap=2, hoverinfo="skip"))
        f.add_hline(y=4.5, line_dash="dash", line_color="#444")
        f.add_vline(x=1.5, line_color="#444", line_width=2)
        f.add_annotation(x=0.5, y=1.04, yref="paper", text="<b>Fit (Data 1)</b>", showarrow=False)
        f.add_annotation(x=2.5, y=1.04, yref="paper", text="<b>No fit (Data 1)</b>", showarrow=False)
        st.plotly_chart(plotly_base(f, 520, margin=dict(l=10, r=10, t=50, b=10)), key="d2_mix")
        chart_note("Each column = 100%: how one industry's accidents are split across 8 types. % of reports = reports that mention the type / "
                   "all reports in the industry. A report can mention more than one type, so each column is re-scaled to 100% and the values "
                   "are shares of mentions. That is why they differ from section 02 (e.g. Chemical & rubber explosion: 16.7% of reports, 14% of "
                   "mentions). Rows below the dashed line are heat & chemical accidents.")
        st.markdown("#### 3-2. Heat & chemical accidents (burn + explosion + fire)")
        hg = h[h["유형"].isin(["화상", "폭발", "화재"])].groupby(["업종", "그룹"], as_index=False)["값"].sum().set_index("업종").reindex(G4[::-1])
        f = go.Figure()
        for gname, colr, lab in (("fit", "#B8B3D9", "Fit (Data 1)"), ("nofit", "#5E4FA2", "No fit (Data 1)")):
            e = hg[hg["그룹"] == gname]
            f.add_trace(go.Bar(y=[EN_I[g] for g in e.index], x=e["값"], orientation="h", name=lab, marker_color=colr,
                               text=[f"{v:.0f}%" for v in e["값"]], textposition="outside"))
        plotly_base(f, 300, legend=dict(orientation="h", y=1.15), xaxis=dict(range=[0, 75], ticksuffix="%",
                    title="% of accident-type mentions" if meas == "re" else "% of keyword score"))
        st.plotly_chart(f, key="d2_heatbar")
        chart_note("Burn + explosion + fire rows from the chart above, added up for each industry.")
        v = hg["값"]
        fit = np.round([v[C.DATA1_FIT].min(), v[C.DATA1_FIT].max()]).astype(int)
        nof = np.round([v[["화학·고무", "금속제련"]].min(), v[["화학·고무", "금속제련"]].max()]).astype(int)
        rng = lambda r: f"about {r[0]}%" if r[0] == r[1] else f"{r[0]}–{r[1]}%"
        learn(f"Heat & chemical accidents are {rng(fit)} in the fit industries but {rng(nof)} in the no-fit industries. Switch the measure "
              "above: the gap stays. So the two groups differ in what kind of accidents happen, not only in how many. This does not yet "
              "show that this mix explains the Data 1 exceptions, because the reports have no workplace size.")
    mix_section()

    st.markdown("#### 3-3. Read the reports")

    @st.fragment
    def read_section():
        keys = {"Explosion (폭발)": "폭발", "Burn (화상)": "화상", "Fire (화재)": "화재", "Inspection (점검)": "점검"}
        a, b = st.columns([1, 2])
        key = keys[a.selectbox("Keyword", list(keys), key="d2_key")]
        ind = b.radio("Industry", G4, format_func=EN_I.get, horizontal=True, index=3, key="d2_rind")
        idx = np.where((META["업종4"] == ind).values & META["재해개요"].astype(str).str.contains(key, regex=False).values)[0]
        st.write(f"{len(idx)} of {(META['업종4'] == ind).sum()} {EN_I[ind]} reports mention '{key}'.")
        if len(idx):
            reports(idx, key)
        else:
            st.info("No reports.")
    read_section()

    st.markdown("#### Summary")
    st.markdown("""- **Fit industries** (Food, Shipbuilding): mostly caught-in and fall accidents.
- **No-fit industries** (Chemical & rubber, Metal smelting): many more burn, explosion and fire accidents.
- **Different sources of heat:** Metal smelting reports describe molten metal, furnaces and slag (e.g. '용탕', '전기로', '슬래그'). Chemical & rubber reports describe flammable vapor and chemicals (e.g. '유증기', '인화성 증기', '황산').
- **Inspection:** '점검' appears in 23% of Metal smelting reports, and 4 of those 6 reports are caught-in accidents with moving equipment.""")
    st.markdown("#### Limitations")
    st.markdown("""- Metal smelting has only 26 reports, so one report is about 4 percentage points.
- The reports have no workplace size, so we cannot link these accident types to the size effect in Data 1 directly.
- The reports are a high-risk archive (mostly fatal cases), not all accidents.
- We chose the accident wordings ourselves, so some may be missed or wrongly matched.""")
    st.markdown("#### Next steps")
    st.markdown("""- Look at more industries and more reports.
- Add workplace size to test whether heat & chemical accidents explain the Data 1 exceptions.
- Build the accident-type wordings more systematically from all reports.""")
