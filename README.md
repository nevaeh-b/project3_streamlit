# TAFS — Project 3 (Python Streamlit)

Same tabs and analyses as the R Shiny app: PCA, Data 1, Data 2, AI.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `app.py` — entry point (top navigation; only the open tab runs)
- `page_pca.py`, `page_data1.py`, `page_data2.py`, `page_ai.py` — one file per tab
- `data1_calc.py`, `data2_calc.py` — calculations (same steps as the R code; numbers checked against R)
- `common.py` — cached data loading and shared UI helpers
- `data/` — data converted from the Shiny app's files
  - `shoe_pca.npz` = `shoe_pca_model.rds` + `shoe_images.rds` (course-only shoe photos: keep the repository private)
  - `pca_results.json` = `pca_results.rds`
  - `tfidf_*.npz` = `tfidf_*.mtx`; `cosine_summary.csv`, `pair_data.csv` = the `.rds` files

## Deploy (Streamlit Community Cloud)
1. Push this folder to a **private** GitHub repository (the shoe photos are for this course only).
2. share.streamlit.io → Create app → pick the repository, branch, and `app.py` as the main file.
3. The first start takes about a minute (installing packages).

## Submission
The assignment asks for code only in the zip: leave out `data/`.
