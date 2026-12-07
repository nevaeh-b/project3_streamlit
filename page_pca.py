"""PCA tab: "Design your shoe" (port of PCA/pca_tab.R)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from common import MAIN, box, load_pca, plotly_base, shoe_img, signed_img

P = load_pca()
ROT, CENTER, SDEV, XS = P["rotation"], P["center"], P["sdev"], P["x"]
META, RES = P["meta"], P["results"]
N, K_MAX = XS.shape
REC_K = RES["rec_K"]
K_GRID = np.array(RES["K_grid"], dtype=int)
EXPLAINED = SDEV ** 2 / np.sum(SDEV ** 2)
CUMVAR = np.cumsum(EXPLAINED)
CAT_COLORS = {"Boots": "#D55E00", "Sandals": "#E69F00", "Shoes": "#0072B2", "Slippers": "#CC79A7"}
PC_NAMES = ["tall and light  <->  low and dark", "low and flat  <->  tall with a dark top",
            "dark ankle shoe  <->  light sneaker"]
TRANSFORMS = {"flip": "Flip left-right", "shift": "Shift 5 px right", "dark": "Make darker"}
CATS = META["category"].values
CAT_MEANS = {c: XS[CATS == c].mean(axis=0) for c in CAT_COLORS}


# ---------------- PCA maths (same 4 steps as the R app) ----------------
def get_score(pixels, k):                      # score_j = (x - mean) . v_j
    return (np.asarray(pixels) - CENTER) @ ROT[:, :k]


def rebuild(scores):                           # mean + sum(score_j * v_j)
    k = len(scores)
    return CENTER + ROT[:, :k] @ scores


def all_distances(scores, exclude=None):       # sqrt(sum (a_j - b_j)^2)
    k = len(scores)
    d = np.sqrt(((XS[:, :k] - scores) ** 2).sum(axis=1))
    if exclude is not None:
        d[exclude] = np.inf
    return d


def top_shoes(d, n=5):
    top = np.argsort(d, kind="stable")[:n]
    return pd.DataFrame({"id": top, "category": CATS[top], "distance": d[top]})


def pc_shoe(j, c):                             # mean + c * SD * eigenshoe
    return CENTER + c * SDEV[j] * ROT[:, j]


def catalogue(i):
    return P["images"][i] / 255.0


def match_rate_at(k):
    return float(np.interp(k, K_GRID, RES["match_rate"]))


def rate_text(k):
    return ("" if k in K_GRID else "~") + f"{round(match_rate_at(k) * 100)}%"


def transform(pixels, kind):
    m = np.asarray(pixels).reshape(64, 64, order="F")
    if kind == "flip":
        m = m[:, ::-1]
    elif kind == "shift":
        m = np.hstack([np.ones((64, 5)), m[:, :59]])
    else:
        m = m * 0.8
    return m.reshape(-1, order="F")


def photo_to_pixels(file):
    """Uploaded photo -> 64x64 grey like the catalogue (transparent = white, pad to square, sample 64 rows/cols)."""
    img = Image.open(file)
    a = np.asarray(img.convert("RGBA"), dtype=float) / 255.0
    rgb, alpha = a[:, :, :3], a[:, :, 3]
    rgb[alpha == 0] = 1.0
    g = rgb.mean(axis=2)
    h, w = g.shape
    s = max(h, w)
    sq = np.ones((s, s))
    r0, c0 = (s - h) // 2, (s - w) // 2
    sq[r0:r0 + h, c0:c0 + w] = g
    pick = np.round(np.linspace(0, s - 1, 64)).astype(int)
    return sq[np.ix_(pick, pick)].reshape(-1, order="F")


# ---------------- state ----------------
def make_start(key, label, scores, id=None, pixels=None, actual=None):
    return dict(key=key, label=label, scores=np.asarray(scores, dtype=float), id=id, pixels=pixels, actual=actual)


def slider_pos(scores):
    return [float(np.round(np.clip(scores[j] / SDEV[j], -3, 3), 1)) for j in range(3)]


def set_start(s):
    st.session_state.pca_start = s
    for j, v in enumerate(slider_pos(s["scores"])):
        st.session_state[f"pca_s_{j}"] = v


def start_catalogue(i):
    i = int(i)
    set_start(make_start(f"c{i}", f"Catalogue shoe #{i + 1} ({CATS[i]})", XS[i], id=i,
                         pixels=catalogue(i), actual=CATS[i]))


def cb_random():
    i = int(np.random.randint(N))
    st.session_state.pca_id = i + 1
    start_catalogue(i)


def cb_upload():
    f = st.session_state.get("pca_upload")
    if f is not None:
        px = photo_to_pixels(f)
        set_start(make_start("u" + f.name, f"My photo ({f.name})", get_score(px, K_MAX), pixels=px))


def cb_k_slider():
    st.session_state.pca_k_num = st.session_state.pca_k


def cb_k_num():
    st.session_state.pca_k = int(st.session_state.pca_k_num)


# Streamlit forgets a widget's value when you open another tab, so we keep a copy ("pca_keep")
# and put the values back when the PCA tab is opened again.
ss = st.session_state
if "pca_start" not in ss:
    ss.pca_start = make_start("avg", "Average shoe", np.zeros(K_MAX))
    ss.pca_clicked = None
    ss.pca_clicked_k = 0
keep = ss.get("pca_keep", {})
defaults = {"pca_k": REC_K, "pca_k_num": REC_K, "pca_id": 1}
defaults.update({f"pca_s_{j}": v for j, v in enumerate(slider_pos(ss.pca_start["scores"]))})
for k, v in defaults.items():
    if k not in ss:
        ss[k] = keep.get(k, v)
ss.pca_keep = {k: ss[k] for k in defaults}

start = ss.pca_start
K = int(st.session_state.pca_k)

# ---------------- header ----------------
st.markdown(
    "<div style='background:#F6F3FC;border:1px solid #E4DAF4;border-radius:14px;padding:18px 22px;margin-bottom:16px'>"
    "<h2 style='margin:0 0 4px;font-weight:800'>Design your shoe</h2>"
    "<p style='margin:0;color:#333'>Not sure which shoe you want? Start from something close, move the sliders until it "
    "looks right, and we find the most similar of 2,000 real shoes. PCA turns every shoe into a few scores, so a design "
    "is just a set of scores.</p></div>", unsafe_allow_html=True)

with st.container(border=True):
    left, right = st.columns([4, 6], gap="large")

    # ---------- left: controls ----------
    with left:
        st.markdown("**1. Start from**")
        b = st.columns(2)
        b[0].button("Average shoe", width="stretch",
                    on_click=lambda: set_start(make_start("avg", "Average shoe", np.zeros(K_MAX))))
        for i, ct in enumerate(CAT_COLORS):
            b[(i + 1) % 2].button(f"Average {ct.lower()}", width="stretch",
                                  on_click=lambda ct=ct: set_start(make_start("cat" + ct, f"Average {ct.lower()}", CAT_MEANS[ct])))
        b[1].button("🔀 Random shoe", width="stretch", on_click=cb_random)
        c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
        c1.number_input("Catalogue #", 1, N, key="pca_id", step=1)
        c2.button("Use #", width="stretch", on_click=lambda: start_catalogue(st.session_state.pca_id - 1))
        st.file_uploader("My photo", type=["png", "jpg", "jpeg"], key="pca_upload", on_change=cb_upload)
        st.markdown(f"<div style='margin:8px 0;padding:6px 10px;background:#F4F0FB;border-radius:8px;font-weight:700;"
                    f"font-size:13.5px;color:#3A2470'>Start: {start['label']}</div>", unsafe_allow_html=True)

        st.markdown("**2. Adjust**")
        for j in range(3):
            st.markdown(f"<div style='font-weight:700;font-size:13px;margin-top:6px'>PC{j + 1} "
                        f"({EXPLAINED[j] * 100:.1f}%) <span style='font-weight:400;color:#666'>{PC_NAMES[j]}</span></div>",
                        unsafe_allow_html=True)
            a, s, z = st.columns([1, 6, 1], vertical_alignment="center")
            a.image(shoe_img(pc_shoe(j, -2), scale=1), width="stretch")
            s.slider(f"PC{j + 1}", -3.0, 3.0, step=0.1, key=f"pca_s_{j}", label_visibility="collapsed")
            z.image(shoe_img(pc_shoe(j, 2), scale=1), width="stretch")
        st.button("Undo my changes", on_click=lambda: set_start(st.session_state.pca_start))

        st.markdown("**3. Detail (K)**")
        k1, k2 = st.columns([4, 1.3], vertical_alignment="center")
        k1.slider("K", 1, K_MAX, key="pca_k", on_change=cb_k_slider, label_visibility="collapsed")
        k2.number_input("K", 1, K_MAX, key="pca_k_num", on_change=cb_k_num, label_visibility="collapsed")
        st.caption(f"Scores used to compare shoes. K = {REC_K} is the smallest K that matches about as well as any K (panel C).")

    # ---------- design -> distances -> top 5 ----------
    slider_sd = np.array([st.session_state[f"pca_s_{j}"] for j in range(3)])
    start_sl = np.array(slider_pos(start["scores"]))
    design_full = start["scores"].copy()
    design_full[:3] += np.round(slider_sd - start_sl, 1) * SDEV[:3]   # 0.1 SD steps (no float noise)
    design_K = design_full[:K]
    design_px = rebuild(design_K)
    start_rebuilt = rebuild(start["scores"][:K])
    dist = all_distances(design_K, start["id"])
    matches = top_shoes(dist)

    # ---------- right: results ----------
    with right:
        cols = st.columns(3)
        cols[0].image(shoe_img(start["pixels"] if start["pixels"] is not None else start_rebuilt), caption="Start", width="stretch")
        cols[1].image(shoe_img(design_px, highlight=True), caption="Your design", width="stretch")
        cols[2].image(signed_img(design_px - start_rebuilt), caption="What changed", width="stretch")

        changed = np.round(slider_sd - start_sl, 1)
        moves = [j for j in range(3) if abs(changed[j]) >= 0.1]
        badge = "padding:4px 12px;border-radius:999px;font-weight:700;font-size:14px;background:#F4F0FB;color:#3A2470;margin-right:6px"
        txt = (f"<span style='{badge}'>Looks like: {matches.category[0]}</span>"
               + (f"<span style='{badge}'>Start shoe is: {start['actual']}</span>" if start["actual"] else "")
               + "<span style='color:#555;font-size:14px'>"
               + ("No changes yet: move a slider to change the design." if not moves else
                  "Changed: " + ", ".join(f"PC{j + 1} {'+' if changed[j] > 0 else ''}{changed[j]} SD" for j in moves))
               + "</span>")
        st.markdown(txt, unsafe_allow_html=True)

        if start["pixels"] is not None and start["id"] is None:   # uploaded photo: is it hard for PCA?
            my_err = np.sum((start["pixels"] - rebuild(start["scores"][:K])) ** 2)
            cat_err = P["total_sq"] - (XS[:, :K] ** 2).sum(axis=1)
            pct = round(np.mean(cat_err < my_err) * 100)
            if pct >= 95:
                box(f"This photo is harder for PCA than {pct}% of catalogue shoes. Try a white background, a side view "
                    "and the toe pointing left (panel D).", "warn")

        st.markdown("**Most similar real shoes**")
        t = st.columns(5)
        for i in range(5):
            r = matches.iloc[i]
            t[i].image(shoe_img(catalogue(r.id), highlight=(i == 0)),
                       caption=f"#{r.id + 1} {r.category} · d = {r.distance:.2f}", width="stretch")


def symbol(col, s):
    col.markdown(f"<div style='font-size:28px;color:#555;text-align:center;padding-top:30px'>{s}</div>",
                 unsafe_allow_html=True)


def step_header(title, tex, note):
    st.markdown(f"**{title}**")
    st.latex(tex)
    st.caption(note)


# ================= Panel A: How it works =================
with st.expander("A. How it works", expanded=True):
    st.caption("Every shoe is a point, placed by its scores. Your design is the yellow diamond: the PC1 slider moves it "
               "left and right, the PC2 slider up and down. The lines go to the 5 closest real shoes. "
               "Click any dot to start from that shoe.")
    fig = go.Figure()
    for c, colr in CAT_COLORS.items():
        ix = np.where(CATS == c)[0]
        fig.add_trace(go.Scattergl(x=XS[ix, 0], y=XS[ix, 1], mode="markers", name=c, customdata=ix,
                                   marker=dict(color=colr, size=5, opacity=0.45),
                                   hovertemplate="#%{customdata}<extra>" + c + "</extra>"))
    me = design_full[:2]
    for i in matches.id:
        fig.add_shape(type="line", x0=me[0], y0=me[1], x1=XS[i, 0], y1=XS[i, 1], line=dict(color=MAIN, width=2))
    fig.add_trace(go.Scatter(x=XS[matches.id, 0], y=XS[matches.id, 1], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(color=MAIN, size=11, line=dict(color="white", width=1.5))))
    if np.any(np.abs(slider_sd[:2] - start_sl[:2]) >= 0.1):
        s0 = start["scores"][:2]
        fig.add_annotation(x=me[0], y=me[1], ax=s0[0], ay=s0[1], xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=2, arrowcolor="#444", arrowwidth=1.5)
        fig.add_trace(go.Scatter(x=[s0[0]], y=[s0[1]], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(color="white", size=12, line=dict(color="black", width=1.5))))
    fig.add_trace(go.Scatter(x=[me[0]], y=[me[1]], mode="markers", name="Your design", hoverinfo="skip",
                             marker=dict(symbol="diamond", color="#FFD43B", size=18, line=dict(color="black", width=1.5))))
    plotly_base(fig, 440, legend=dict(orientation="h", y=1.08),
                xaxis_title=f"PC1 score ({PC_NAMES[0]})", yaxis_title=f"PC2 score ({PC_NAMES[1]})")
    ev = st.plotly_chart(fig, on_select="rerun", selection_mode="points", key="pca_map")
    pts = ev.selection.points if ev and ev.selection else []
    pts = [p for p in pts if p.get("customdata") is not None]
    if pts:
        st.session_state.pca_clicked = int(pts[0]["customdata"])
    cid = st.session_state.pca_clicked
    if cid is not None:
        a, b = st.columns([1, 8], vertical_alignment="center")
        a.image(shoe_img(catalogue(cid), scale=1), width="stretch")
        b.markdown(f"**#{cid + 1} {CATS[cid]}, d = {dist[cid]:.2f}**")
        b.button("Start from this shoe", on_click=lambda: (st.session_state.update(pca_id=cid + 1), start_catalogue(cid)))
    m0 = matches.iloc[0]
    box(f"Closest shoe: #{m0.id + 1} ({m0.category}), d = {m0.distance:.2f}. The map shows only PC1 and PC2, but d uses "
        f"all K = {K} scores, so the closest-looking dot is not always the best match.")

    st.divider()
    # step 1: eigenshoes
    l, r = st.columns([1, 2.6], vertical_alignment="center")
    with l:
        step_header("1. Eigenshoes", r"S\,\mathbf{v}_j = \lambda_j \mathbf{v}_j",
                    "Take every shoe minus the average, find the directions where the 2,000 shoes spread out most.")
    with r:
        ex = [int(np.where(CATS == c)[0][0]) for c in ("Boots", "Sandals", "Shoes")]
        cc = st.columns([1, 1, 1, 0.4, 1, 1, 1])
        for k, i in enumerate(ex):
            cc[k].image(signed_img(catalogue(i) - CENTER), caption=f"#{i + 1} - avg", width="stretch")
        symbol(cc[3], "→")
        for j in range(3):
            cc[4 + j].image(signed_img(ROT[:, j]), caption=f"v{j + 1} ({EXPLAINED[j] * 100:.1f}%)", width="stretch")

    # step 2: scores
    l, r = st.columns([1, 2.6], vertical_alignment="center")
    with l:
        step_header("2. Scores", r"\text{score}_j = (\mathbf{x} - \bar{\mathbf{x}}) \cdot \mathbf{v}_j",
                    "Multiply pixel by pixel and add up. The sum is where your design sits on the PC1 axis of the map.")
    with r:
        diff = design_px - CENTER
        prod = diff * ROT[:, 0]
        cc = st.columns([1, 0.3, 1, 0.3, 1])
        cc[0].image(signed_img(diff), caption="your design - avg", width="stretch"); symbol(cc[1], "×")
        cc[2].image(signed_img(ROT[:, 0]), caption="v1", width="stretch"); symbol(cc[3], "=")
        cc[4].image(signed_img(prod), caption=f"add up: {prod.sum():.1f} (PC1 slider {prod.sum() / SDEV[0]:.1f} SD)", width="stretch")

    # step 3: rebuild
    l, r = st.columns([1, 2.6], vertical_alignment="center")
    with l:
        step_header("3. Rebuild", r"\hat{\mathbf{x}} = \bar{\mathbf{x}} + \sum_j \text{score}_j \mathbf{v}_j",
                    "The sliders set the scores. Average + score x eigenshoe, added up = your design.")
    with r:
        cc = st.columns([1, 0.3, 1, 0.3, 1, 0.3, 1, 0.45, 1])
        cc[0].image(shoe_img(CENTER), caption="avg", width="stretch"); symbol(cc[1], "+")
        for j in range(3):
            cc[2 + 2 * j].image(signed_img(design_K[j] * ROT[:, j]), caption=f"{design_K[j]:.1f} × v{j + 1}", width="stretch")
            symbol(cc[3 + 2 * j], "+" if j < 2 else "+…=")
        cc[8].image(shoe_img(design_px, True), caption="design", width="stretch")

    # step 4: distance
    l, r = st.columns([1, 2.6], vertical_alignment="center")
    with l:
        step_header("4. Distance", r"d = \sqrt{\sum_{j=1}^{K} (a_j - b_j)^2}",
                    "a = your design, b = a real shoe (scores). Difference on each PC, squared, added up, square root. "
                    "The smallest d is the best match.")
    with r:
        best = int(matches.id[0])
        bsc = XS[best, :K]
        dsq = (design_K - bsc) ** 2
        cc = st.columns([1, 0.35, 1, 0.3, 2.4, 1.2])
        cc[0].image(shoe_img(design_px, True), caption=f"your design (K = {K})", width="stretch"); symbol(cc[1], "vs")
        cc[2].image(shoe_img(rebuild(bsc)), caption=f"best match #{best + 1}", width="stretch"); symbol(cc[3], "→")
        bf = go.Figure(go.Bar(x=np.arange(1, K + 1), y=dsq, marker_color=MAIN))
        cc[4].plotly_chart(plotly_base(bf, 170, title=dict(text="(difference)² on each PC", font=dict(size=13)),
                                       margin=dict(l=5, r=5, t=30, b=5)), key="pca_dsq")
        cc[5].markdown(f"<div style='padding-top:40px;text-align:center'>add up = {dsq.sum():.1f}<br>"
                       f"<span style='color:{MAIN};font-weight:800;font-size:1.25rem'>d = √{dsq.sum():.1f} = {np.sqrt(dsq.sum()):.2f}</span></div>",
                       unsafe_allow_html=True)

# ================= Panel B: What each PC means =================
with st.expander("B. What each PC means"):
    j = st.segmented_control("PC", [0, 1, 2], format_func=lambda j: f"PC{j + 1} ({EXPLAINED[j] * 100:.1f}%)",
                             default=0, key="pca_pc", label_visibility="collapsed")
    j = 0 if j is None else j
    l, r = st.columns(2)
    with l:
        cc = st.columns(5)
        for k, c in enumerate(range(-2, 3)):
            cc[k].image(shoe_img(pc_shoe(j, c)), caption="Average" if c == 0 else f"{c:+d} SD", width="stretch")
    with r:
        bx = go.Figure()
        for c, colr in CAT_COLORS.items():
            bx.add_trace(go.Box(x=XS[CATS == c, j], name=c, marker_color=colr, orientation="h", boxpoints="outliers",
                                marker_size=3))
        r.plotly_chart(plotly_base(bx, 230, showlegend=False, xaxis=dict(range=[-15, 15], title=f"PC{j + 1} score")),
                       key="pca_box")
    med = pd.Series(XS[:, j]).groupby(CATS).median()
    box(f"PC{j + 1} ({EXPLAINED[j] * 100:.1f}%): {PC_NAMES[j]}. {med.idxmin()} score lowest, {med.idxmax()} highest. "
        f"Your design: {design_full[j]:.1f}. Boots stand apart on PC1-PC2; the other three overlap.")

# ================= Panel C: Choosing K =================
with st.expander("C. Choosing K"):
    m = st.columns(3)
    m[0].metric(f"Variance kept (K = {K})", f"{CUMVAR[K - 1] * 100:.1f}%")
    m[1].metric("Best match same category", rate_text(K))
    m[2].metric("Numbers per shoe", f"{K} vs 4,096")

    ck = st.session_state.pca_clicked_k

    def k_chart(x, y, title, key, sub=None, extra=None, grid=False):
        f = go.Figure()
        if extra:
            extra(f)
        f.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", line=dict(color=MAIN, width=2),
                               marker=dict(size=7 if grid else 3, color=MAIN), name="", showlegend=False,
                               hovertemplate="K = %{x}: %{y:.1f}%<extra></extra>"))
        f.add_vline(x=K, line_dash="dash")
        yk = float(np.interp(K, x, y))
        f.add_annotation(x=K, y=yk, text=f"<b>{yk:.1f}%</b>", font=dict(color=MAIN), bgcolor="white", showarrow=False,
                         xanchor="right" if K > 200 else "left", xshift=-6 if K > 200 else 6)
        if ck > 0:
            yc = float(np.interp(ck, x, y))
            f.add_trace(go.Scatter(x=[ck], y=[yc], mode="markers", showlegend=False, hoverinfo="skip",
                                   marker=dict(size=12, color="white", line=dict(color="black", width=2))))
            f.add_annotation(x=ck, y=yc, text=f"<b>K = {ck}: {yc:.1f}%</b>", bgcolor="#222", font=dict(color="white"),
                             showarrow=False, yshift=18)
        t = f"<b>{title}</b>" + (f"<br><sup>{sub}</sup>" if sub else "")
        plotly_base(f, 260, title=dict(text=t, font=dict(size=14)), xaxis_title="K", yaxis_title="%")
        ev = st.plotly_chart(f, on_select="rerun", selection_mode="points", key=key)
        if ev and ev.selection and ev.selection.points:
            xk = int(round(ev.selection.points[-1]["x"]))
            if grid:
                xk = int(K_GRID[np.argmin(np.abs(K_GRID - xk))])
            if xk != st.session_state.pca_clicked_k:
                st.session_state.pca_clicked_k = xk
                st.rerun()

    ks = np.arange(1, K_MAX + 1)
    g = st.columns(3)
    with g[0]:
        k_chart(ks, CUMVAR[:K_MAX] * 100, "Variance kept", "pca_kc1",
                extra=lambda f: [f.add_hline(y=v, line_dash="dot", line_color="grey") for v in (80, 90)])
    with g[1]:
        def meas(f):
            f.add_trace(go.Scatter(x=K_GRID, y=np.array(RES["rebuild_err"]) * 100, mode="markers", showlegend=False,
                                   marker=dict(color="grey", size=8), hoverinfo="skip"))
        k_chart(ks, (1 - CUMVAR[:K_MAX]) * 100, "Rebuild error", "pca_kc2", "grey dots: measured, line: 100% - variance kept", meas)
    with g[2]:
        def pix(f):
            f.add_hline(y=RES["pixel_rate"] * 100, line_dash="dot", annotation_text="all pixels",
                        annotation_position="bottom right")
        k_chart(K_GRID, np.array(RES["match_rate"]) * 100, "Best match same category", "pca_kc3", extra=pix, grid=True)
    st.caption("Click any point on a line to see its value on all three charts.")
    box(f"Rebuild error = variance left out, so the dots sit on the line. The match rate stops rising at about K = {REC_K} "
        f"({round(match_rate_at(REC_K) * 100)}%), close to using all 4,096 pixels ({round(RES['pixel_rate'] * 100)}%). "
        "Adding more PCs does not improve the match rate much.")
    st.caption("Note: the eigenshoes were found from the same 2,000 shoes we search, so the match rate is slightly optimistic.")

    l, r = st.columns(2)
    with l:
        st.markdown("**Why PC1 comes first**")
        rng = np.random.default_rng(1)
        sf = go.Figure()
        for k, lab in enumerate(["PC3", "PC2", "PC1"]):
            v = XS[:, 2 - k]
            sf.add_trace(go.Scattergl(x=v, y=k + rng.uniform(-0.22, 0.22, N), mode="markers", showlegend=False,
                                      marker=dict(color=MAIN, opacity=0.2, size=4), hoverinfo="skip"))
            sf.add_annotation(x=XS[:, :3].max(), y=k + 0.35, text=f"var {np.var(v, ddof=1):.1f}", showarrow=False, xanchor="right")
        plotly_base(sf, 240, xaxis_title="Score", yaxis=dict(tickvals=[0, 1, 2], ticktext=["PC3", "PC2", "PC1"]))
        st.plotly_chart(sf, key="pca_strip")
        st.caption("Shoes spread out most on PC1, then PC2, then PC3. The spread (variance) is each eigenvalue, so PCA sorts PCs by it.")
    with r:
        st.markdown("**Your design, searched with different K**")
        Ks = sorted({3, 10, REC_K, K_MAX})
        top = st.columns(len(Ks)); bot = st.columns(len(Ks))
        for c, k in enumerate(Ks):
            top[c].image(shoe_img(rebuild(design_full[:k])), caption=f"K = {k}", width="stretch")
            mm = top_shoes(all_distances(design_full[:k], start["id"]), 1).iloc[0]
            bot[c].image(shoe_img(catalogue(mm.id), True), caption=f"#{mm.id + 1} {mm.category}", width="stretch")
        st.caption("Top: your design rebuilt with K PCs. Bottom: best match for that K. With few PCs, only the rough shape is compared.")

# ================= Panel D: Where PCA struggles =================
with st.expander("D. Where PCA struggles"):
    kind = st.segmented_control("Change", list(TRANSFORMS), format_func=TRANSFORMS.get, default="flip",
                                key="pca_tf", label_visibility="collapsed") or "flip"
    photo = start["pixels"] if start["pixels"] is not None else design_px
    changed_px = transform(photo, kind)
    before = top_shoes(all_distances(get_score(photo, K), start["id"]), 1).iloc[0]
    after = top_shoes(all_distances(get_score(changed_px, K), start["id"]), 1).iloc[0]
    cc = st.columns(4)
    cc[0].image(shoe_img(photo), caption="Photo", width="stretch")
    cc[1].image(shoe_img(catalogue(before.id)), caption=f"Best match #{before.id + 1} {before.category}", width="stretch")
    cc[2].image(shoe_img(changed_px), caption=TRANSFORMS[kind], width="stretch")
    cc[3].image(shoe_img(catalogue(after.id)), caption=f"Best match now #{after.id + 1} {after.category}", width="stretch")
    m = st.columns(2)
    m[0].metric("All 2,000 shoes, original", f"{round(RES['robust']['original'] * 100)}% same category")
    m[1].metric(f"All 2,000 shoes, {TRANSFORMS[kind].lower()}", f"{round(RES['robust'][kind] * 100)}% same category")
    box("Our pixel-based PCA is sensitive to changes in the direction or position of the shoe in the image, so a small "
        "change can change the best match. Photos work best when taken like the catalogue: white background, side view, "
        "toe pointing left.")
