# Revora — Pricing Intelligence & Profitability Analytics
Independent portfolio project by Garema Dogra. Fictional industrial robotics company; all commercial records are synthetic, not ABB data.

## Deploy online (no Mac installation)
1. Extract this ZIP. Create a new public GitHub repository named `Revora`.
2. Upload `app.py`, `analytics.py`, `requirements.txt`, `README.md` and the entire `data` folder. The optional `.streamlit/config.toml` sets the theme. Preserve the data directory structure.
3. Commit the files, then go to https://share.streamlit.io/ and create an app from the GitHub repository. Use `main` (or your actual branch) and `app.py` as entrypoint.

## Methods
DuckDB joins the quote, product and customer tables. Python and statsmodels estimate demand elasticity with Poisson regression, validate chronologically, and simulate constrained price changes. Plotly visualizes pricing, customer profitability and experiments. Experiment inference uses customer-clustered standard errors. Sample ratio mismatch is explicitly flagged. No Snowflake or Power BI integration is claimed.

## Reproducibility
Data are in `data/`. `data/generate_data.py` regenerates the synthetic files. All dashboard results are computed from these CSVs rather than hard-coded. Simulation assumes constant costs and elasticity, fixed quote volume and no competitive response. Price recommendations are limited to the tested range and are not actual realized profits.
