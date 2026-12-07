"""Data 2 calculations (same steps as Data2/R/*.R)."""
import re
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pathlib import Path

DATA = Path(__file__).parent / "data"

G4 = ["식료품", "선박", "화학·고무", "금속제련"]
HYPOTHESIS = {"식료품": "끼임", "선박": "떨어짐", "화학·고무": "폭발", "금속제련": "끼임"}
HEAT_TYPES = ["끼임", "떨어짐", "깔림", "부딪힘", "넘어짐", "화상", "폭발", "화재"]
EN_INDUSTRY = {"식료품": "Food", "선박": "Shipbuilding", "화학·고무": "Chemical & rubber", "금속제련": "Metal smelting"}
EN_TYPE = {"끼임": "Caught-in", "떨어짐": "Fall", "깔림": "Crushed under", "부딪힘": "Struck against",
           "넘어짐": "Slip/trip", "화상": "Burn", "폭발": "Explosion", "화재": "Fire"}
DATA1_FIT = ["식료품", "선박"]
ACC_TYPES = {
    "끼임": dict(tok="끼이", tok_fix=["끼이", "끼", "말리", "협착"], re="끼[이어여였임]|말려|말리|협착"),
    "떨어짐": dict(tok="떨어지", tok_fix=["떨어지", "추락"], re="떨어[지져졌짐]|추락"),
    "깔림": dict(tok="깔리", tok_fix=["깔리"], re="깔[려리림렸]"),
    "부딪힘": dict(tok="부딪히", tok_fix=["부딪히", "부딪치", "충돌"], re="부딪[히혀쳐치힘]|충돌"),
    "넘어짐": dict(tok="넘어지", tok_fix=["넘어지"], re="넘어[지져졌짐]"),
    "화상": dict(tok="화상", tok_fix=["화상"], re="화상"),
    "폭발": dict(tok="폭발", tok_fix=["폭발", "폭압"], re="폭발"),
    "화재": dict(tok="화재", tok_fix=["화재"], re="화재"),
    "질식·중독": dict(tok="질식", tok_fix=["질식", "중독"], re="질식|중독"),
    "감전": dict(tok="감전", tok_fix=["감전"], re="감전"),
}
METHODS = {"tok": "TF-IDF", "tok_fix": "TF-IDF (merged)", "re": "Count"}


def load_all():
    meta = pd.read_csv(DATA / "metadata_raw.csv", encoding="utf-8-sig")
    X = {k: sp.load_npz(DATA / f"tfidf_{k}.npz").tocsc() for k in ("raw", "clean", "final")}
    feats = {k: pd.read_csv(DATA / f"features_{k}.csv")["feature"].astype(str).tolist() for k in ("raw", "clean", "final")}
    mid, sub = meta["산재업종(중분류)"], meta["산재업종(소분류)"].astype(str)
    g = mid.map({"식료품제조업": "식료품", "선박건조및수리업": "선박", "화학및고무제품제조업": "화학·고무"})
    g[sub.str.contains("제련")] = "금속제련"
    meta["업종4"] = g
    return dict(meta=meta, X=X, feats=feats, col={k: {f: i for i, f in enumerate(v)} for k, v in feats.items()})


def col(d, name, stage="final"):
    """one column of the TF-IDF matrix as a dense vector"""
    return np.asarray(d["X"][stage][:, d["col"][stage][name]].todense()).ravel()


def type_scores(d, method):
    text = d["meta"]["재해개요"].astype(str)
    out = {}
    for t, a in ACC_TYPES.items():
        if method == "re":
            out[t] = text.str.contains(a["re"], regex=True).astype(float).values
        else:
            toks = a["tok"] if method == "tok" else a["tok_fix"]
            toks = [toks] if isinstance(toks, str) else toks
            tk = [x for x in toks if x in d["col"]["final"]]
            out[t] = (np.asarray(d["X"]["final"][:, [d["col"]["final"][x] for x in tk]].sum(axis=1)).ravel()
                      if tk else np.zeros(len(text)))
    return pd.DataFrame(out)


def group_means(S, d):
    g = d["meta"]["업종4"]
    return S[g.notna()].groupby(g[g.notna()]).mean().loc[G4]


def heat_table(d, method):
    M = group_means(type_scores(d, method)[HEAT_TYPES], d)
    if method == "re":
        M = M * 100
    h = M.reset_index().melt(id_vars="업종4", var_name="유형", value_name="값").rename(columns={"업종4": "업종"})
    h["가설"] = [HYPOTHESIS[i] == t for i, t in zip(h["업종"], h["유형"])]
    return h


def row_share(h):
    h = h.copy()
    s = h.groupby("유형")["값"].transform("sum")
    h["값"] = np.where(s > 0, 100 * h["값"] / s, h["값"])
    return h


def rank_table(d):
    rows = []
    for m, lab in METHODS.items():
        M = group_means(type_scores(d, m), d)
        for g in G4:
            rows.append(dict(업종=g, 방법=lab, 순위=int(M[HYPOTHESIS[g]].rank(ascending=False, method="min")[g])))
    return pd.DataFrame(rows)


def kkim_split(d):
    grp = d["meta"]["업종4"]
    is_k = d["meta"]["재해개요"].astype(str).str.contains(ACC_TYPES["끼임"]["re"]).values
    caught = col(d, "끼이") > 0
    rows = []
    for g in G4:
        i = (grp == g).values
        rows += [dict(업종=g, 구분="Counted", 비율=100 * np.mean(is_k[i] & caught[i])),
                 dict(업종=g, 구분="Missed", 비율=100 * np.mean(is_k[i] & ~caught[i]))]
    return pd.DataFrame(rows)


def explosion_split(d):
    grp = d["meta"]["업종4"]; x = col(d, "폭발")
    rows = []
    for g in G4:
        i = (grp == g).values; on = i & (x > 0)
        rows.append(dict(업종=g, 비율=100 * np.mean(x[i] > 0), 가중치=x[on].mean() if on.any() else np.nan,
                         문서수=int(on.sum()), 평균=x[i].mean()))
    return pd.DataFrame(rows)


def mix_table(d, method):
    h = heat_table(d, method)
    h["값"] = 100 * h["값"] / h.groupby("업종")["값"].transform("sum")
    h["그룹"] = np.where(h["업종"].isin(DATA1_FIT), "fit", "nofit")
    return h


def report_rows(d, idx, pattern, tok=None):
    """HTML rows: report text with the matched wording highlighted (+ whether the keyword counted it)."""
    import html
    text = d["meta"]["재해개요"].astype(str).values
    caught = None
    if tok is not None:
        toks = [tok] if isinstance(tok, str) else tok
        tk = [d["col"]["final"][x] for x in toks if x in d["col"]["final"]]
        caught = (np.asarray(d["X"]["final"][idx][:, tk].sum(axis=1)).ravel() > 0) if tk else np.zeros(len(idx), bool)
    rx = re.compile(f"({pattern})")
    rows = []
    for k, i in enumerate(idx):
        t = rx.sub(r"<mark>\1</mark>", html.escape(text[i]))
        rows.append((t, None if caught is None else bool(caught[k])))
    return rows


if __name__ == "__main__":
    d = load_all()
    print(d["meta"]["업종4"].value_counts())
    print(row_share(heat_table(d, "tok")).round(1).pivot(index="유형", columns="업종", values="값"))
    print(row_share(heat_table(d, "re")).round(1).pivot(index="유형", columns="업종", values="값"))
    print(rank_table(d).pivot(index="업종", columns="방법", values="순위"))
    print(kkim_split(d).round(1)); print(explosion_split(d).round(3))
    print(mix_table(d, "re").round(0).pivot(index="유형", columns="업종", values="값"))
