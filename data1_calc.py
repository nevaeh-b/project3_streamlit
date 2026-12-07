"""Data 1 calculations (same steps as Data1/app_data1.R). Run once per app start (cached)."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

SIZE_LEVELS = ["<5", "5 to 9", "10 to 19", "20 to 29", "30 to 49",
               "50 to 99", "100 to 299", "300 to 499", "500 to 999", "1,000+"]
SUSPECT = {("Metal smelting", "1,000+"), ("Other various businesses", "1,000+")}
ORPHAN_MS = 324
DEFAULT_MIN_CASES, DEFAULT_MIN_WORKERS = 10, 1000


def load_rate(path):
    rate = pd.read_csv(path, encoding="utf-8-sig")
    rate["size_available"] = rate["size_available"].astype(str).isin(["True", "TRUE"])
    return rate


def status_of(cell, min_cases, min_workers):
    s = np.where(cell["rate"].isna(), "no data",
        np.where(cell["is_suspect"], "suspect",
        np.where(cell["warn"].fillna(False).astype(bool), "warning",
        np.where((cell["cases"] < min_cases) | (cell["workers"] < min_workers), "unstable", "ok"))))
    return s


def _qp_fit(y, X, offset):
    """quasi-Poisson GLM = Poisson GLM with Pearson dispersion (R: family = quasipoisson)."""
    return sm.GLM(y, X, family=sm.families.Poisson(), offset=offset).fit(scale="X2")


def _design(df, size=None, industry=True, slope=None, common_slope=False):
    cols, names = [np.ones(len(df))], ["(Intercept)"]
    if size is not None:  # size_f dummies, reference = 1,000+
        for lv in SIZE_LEVELS:
            if lv == "1,000+":
                continue
            cols.append((df["size_en"] == lv).astype(float).values); names.append("size_f" + lv)
    inds = sorted(df["industry_en"].unique())
    if industry:
        for ind in inds[1:]:
            cols.append((df["industry_en"] == ind).astype(float).values); names.append("industry_en" + ind)
    if common_slope:
        cols.append(df["size_rank"].astype(float).values); names.append("size_rank")
    if slope:  # industry-specific slopes; R drops (NA) slopes of industries with only one size rank
        for ind in inds:
            sub = df["industry_en"] == ind
            if df.loc[sub, "size_rank"].nunique() < 2:
                continue
            cols.append((sub * df["size_rank"]).astype(float).values); names.append(f"industry_en{ind}:size_rank")
    X = np.column_stack(cols)
    # drop size dummies with no rows (would be aliased in R)
    keep = X.any(axis=0)
    return X[:, keep], [n for n, k in zip(names, keep) if k]


def _irr(df):
    X, names = _design(df, size=True, industry=True)
    fit = _qp_fit(df["cases"].values, X, np.log(df["workers"].values))
    return fit, names


def _irr_table(fit, names):
    b, se = fit.params, fit.bse
    rows = [i for i, n in enumerate(names) if n.startswith("size_f")]
    return pd.DataFrame({"IRR": np.exp(b[rows]), "lo": np.exp(b[rows] - 1.959964 * se[rows]),
                         "hi": np.exp(b[rows] + 1.959964 * se[rows])},
                        index=[names[i] for i in rows])


def judge(lo, hi):
    return np.where(hi < 1, "감소", np.where(lo > 1, "증가", "불분명"))


def compute_d1(rate):
    ra = rate.copy()
    base = ra[ra["size_available"] & (ra["workers"] > 0)].copy()
    base["warn_row"] = base["warning_level_en"] != "No warning"
    cell = (base.groupby(["industry_en", "size_en"], as_index=False)
            .agg(cases=("cases", "sum"), workers=("workers", "sum"), warn=("warn_row", "any")))
    # complete(industry_en, size_en)
    grid = pd.MultiIndex.from_product([sorted(cell["industry_en"].unique()), SIZE_LEVELS],
                                      names=["industry_en", "size_en"]).to_frame(index=False)
    cell = grid.merge(cell, how="left", on=["industry_en", "size_en"])
    cell["rate"] = cell["cases"] / cell["workers"] * 100
    cell["is_suspect"] = [(a, b) in SUSPECT for a, b in zip(cell["industry_en"], cell["size_en"])]
    cell["status"] = status_of(cell, DEFAULT_MIN_CASES, DEFAULT_MIN_WORKERS)
    cell["size_rank"] = cell["size_en"].map({s: i + 1 for i, s in enumerate(SIZE_LEVELS)})

    ms = cell[(cell["industry_en"] == "Metal smelting") & cell["rate"].notna()].copy()
    ms["rate_fix"] = np.where(ms["size_en"] == "1,000+", (ms["cases"] - ORPHAN_MS) / ms["workers"] * 100, ms["rate"])

    pool = cell[cell["status"] == "ok"].copy().reset_index(drop=True)
    off = np.log(pool["workers"].values)
    y = pool["cases"].values

    m1, n1 = _irr(pool)
    irr = _irr_table(m1, n1)
    X0, n0 = _design(pool, size=True, industry=False)
    m0 = _qp_fit(y, X0, off)
    irr0 = _irr_table(m0, n0)

    Xs, ns_ = _design(pool, industry=True, slope=True)
    m_slope = _qp_fit(y, Xs, off)
    Xc, _ = _design(pool, industry=True, common_slope=True)
    m_common = _qp_fit(y, Xc, off)
    df_diff = m_common.df_resid - m_slope.df_resid
    F = ((m_common.deviance - m_slope.deviance) / df_diff) / m_slope.scale
    p = stats.f.sf(F, df_diff, m_slope.df_resid)

    rows = [i for i, n in enumerate(ns_) if n.endswith(":size_rank")]
    b, se = m_slope.params[rows], m_slope.bse[rows]
    slope_df = pd.DataFrame({"industry": [ns_[i][len("industry_en"):-len(":size_rank")] for i in rows],
                             "slope": np.exp(b), "lo": np.exp(b - 1.96 * se), "hi": np.exp(b + 1.96 * se)})
    slope_df["j1"] = judge(slope_df["lo"].values, slope_df["hi"].values)

    sp = []
    for ind, g in pool.groupby("industry_en"):
        if len(g) >= 5:
            r, pv = stats.spearmanr(g["size_rank"], g["rate"])
            sp.append((ind, r, pv))
    sp = pd.DataFrame(sp, columns=["industry", "rho", "p"])
    res = slope_df.merge(sp, how="left", on="industry")
    res["js"] = np.select([res["rho"].isna(), (res["p"] < 0.05) & (res["rho"] < 0), (res["p"] < 0.05) & (res["rho"] > 0)],
                          ["불분명", "감소", "증가"], "불분명")
    res["group"] = np.select([(res["j1"] == "감소") & (res["js"] == "감소"), (res["j1"] == "불분명") & (res["js"] == "불분명")],
                             ["① 둘 다 감소 (확실)", "③ 둘 다 불분명"], "② 방법에 따라 다름")

    loo = []
    for ind in pool["industry_en"].unique():
        sub = pool[pool["industry_en"] != ind].reset_index(drop=True)
        f, nm = _irr(sub)
        loo.append((ind, float(np.exp(f.params[nm.index("size_f<5")]))))
    loo = pd.DataFrame(loo, columns=["industry", "ratio"])

    groups = res["group"].value_counts().reindex(["① 둘 다 감소 (확실)", "② 방법에 따라 다름", "③ 둘 다 불분명"]).fillna(0).astype(int)
    return dict(cell=cell, irr=irr, irr0=irr0, n_ind=pool["industry_en"].nunique(), F=F, p=p,
                res=res, groups=groups, loo=loo, base=float(irr.loc["size_f<5", "IRR"]), ms=ms)


def compute_std(rate, cells_path):
    rc = rate[rate["size_available"] & (rate["warning_level_en"] == "No warning") & (rate["workers"] > 0)]
    n_sizes = rc.groupby("industry")["size"].nunique()
    valid = n_sizes[n_sizes == 10].index
    rate_std = rc[rc["industry"].isin(valid)]
    std_cells = rate_std.groupby(["size_en", "industry_en"], as_index=False).agg(cases=("cases", "sum"), workers=("workers", "sum"))
    std_cells["rate"] = std_cells["cases"] / std_cells["workers"] * 100
    mix = std_cells.copy()
    mix["share"] = mix["workers"] / mix.groupby("size_en")["workers"].transform("sum")
    tot = std_cells.groupby("industry_en")["workers"].sum()
    top5 = tot.sort_values(ascending=False).head(5).index.tolist()
    mix_plot = mix.assign(industry_plot=np.where(mix["industry_en"].isin(top5), mix["industry_en"], "Others"))
    mix_plot = mix_plot.groupby(["size_en", "industry_plot"], as_index=False)["share"].sum()
    weights = (tot / tot.sum()).rename("weight").reset_index()
    j = std_cells.merge(weights, on="industry_en")
    j["rw"] = j["rate"] * j["weight"]
    result = j.groupby("size_en").agg(cases=("cases", "sum"), workers=("workers", "sum"), standardized=("rw", "sum")).reset_index()
    result["crude"] = result["cases"] / result["workers"] * 100
    result = _order(result)
    contribution = mix.merge(weights, on="industry_en")
    contribution["contribution"] = (contribution["weight"] - contribution["share"]) * contribution["rate"]

    cells = pd.read_csv(cells_path, encoding="utf-8-sig")
    cells["zc"] = np.where(cells["workers"] == 0, cells["cases"], 0)
    cc = cells.groupby(["year", "industry", "size"], as_index=False).agg(cell_cases=("cases", "sum"), cell_workers=("workers", "sum"), zero_worker_cases=("zc", "sum"))
    check = rate_std.merge(cc, how="left", on=["year", "industry", "size"])
    assert not check["cell_cases"].isna().any() and (check["cases"] == check["cell_cases"]).all() and (check["workers"] == check["cell_workers"]).all()
    check["adjusted_cases"] = check["cases"] - check["zero_worker_cases"]
    s = check.groupby(["size_en", "industry_en"], as_index=False).agg(cases=("cases", "sum"), adjusted_cases=("adjusted_cases", "sum"), workers=("workers", "sum"))
    s["rate"] = s["cases"] / s["workers"] * 100
    s["adjusted_rate"] = s["adjusted_cases"] / s["workers"] * 100
    s = s.merge(weights, on="industry_en")
    s["o"], s["a"] = s["rate"] * s["weight"], s["adjusted_rate"] * s["weight"]
    sens = s.groupby("size_en").agg(original_std=("o", "sum"), adjusted_std=("a", "sum")).reset_index()
    sens["difference"] = sens["original_std"] - sens["adjusted_std"]
    sens = _order(sens)
    rho = [stats.spearmanr(np.arange(len(v)), v)[0] for v in (result["crude"], result["standardized"], sens["adjusted_std"])]
    return dict(mix=mix_plot, top5=top5, result=result, contribution=contribution, sensitivity=sens, n=len(valid), rho=rho)


def _order(df):
    df = df.copy()
    df["size_en"] = pd.Categorical(df["size_en"], SIZE_LEVELS, ordered=True)
    return df.sort_values("size_en").reset_index(drop=True)


if __name__ == "__main__":
    r = load_rate("data/rate_final.csv")
    d = compute_d1(r)
    print(d["irr0"].round(2)); print(d["irr"].round(2)); print("F", d["F"], "p", d["p"], "n_ind", d["n_ind"])
    print(d["res"].round(3).to_string()); print(d["groups"]); print(d["loo"].round(2).to_string()); print(d["ms"])
    s = compute_std(r, "data/rate_cells.csv")
    print(s["result"].round(3)); print(s["sensitivity"].round(3)); print(s["rho"], s["n"], s["top5"])
