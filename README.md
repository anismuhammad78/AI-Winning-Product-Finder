# AI Winning Product Finder — Pakistan

**Machine Learning semester project · BSCS (7th semester) · UET Mardan**

A category-based forecasting application that ranks the ten products with the highest predicted Pakistani search interest over the next four complete weeks (28 days). It monitors 69 predefined product keywords across five categories. It does not predict sales quantities, profit, or automatically discover every newly launched product.

## Architecture

```mermaid
flowchart LR
 A[Google Trends via SerpApi] --> B[16 weekly time-series batches]
 B --> C[Validate and align scales]
 C --> D[13 ML features]
 D --> E[Train or reuse category model]
 E --> F[69 predictions / 50 top-ten results]
 F --> G[Gradio dashboard]
 H[GitHub Actions] --> B
```

| Category | Products |
|---|---:|
| Electronics | 17 |
| Fashion | 13 |
| Beauty & Personal Care | 13 |
| Home & Kitchen | 13 |
| Sports & Fitness | 13 |

**Model design:** Linear Regression, Random Forest and XGBoost are compared using chronological validation MAE. A four-week historical average is reported as a baseline, not silently replaced by a claim of ML superiority. A held-out test split reports MAE, RMSE, R² and Top-10 set overlap. Target windows crossing split boundaries are excluded. The selected ML algorithm is refit on labeled data for deployment. Features use only the observed week and earlier weeks; targets average the following four weeks. Retrospective Google Trends sampling and scale alignment limit independent real-time evaluation.

## Quick start — existing Colab project

Open `notebooks/AI_Winning_Product_Finder_Professional.ipynb` in Colab. Run setup, source and restore cells in order (or Run all with optional flags left False). Mount the Google Drive account containing `MyDrive/AI_Winning_Product_Finder`. Enter a new website password when prompted; username `admin`. No API calls, dataset re-upload or model training is necessary to display existing saved forecasts. The Gradio link is temporary. To refresh, set `RUN_REFRESH=True` in the optional refresh cell and use a Colab secret called `SERPAPI_KEY`. To export saved state for GitHub, use the optional export cell. If saved predictions are absent, initialize from API or restore from a complete cache.

## GitHub setup (Windows / VS Code)

1. Extract the ZIP and open the **AI-Winning-Product-Finder** directory in VS Code.
2. Create an empty **private** repository named `AI-Winning-Product-Finder` at https://github.com/new. Do not initialize it with a README or license; this folder already has a README. Keep it private because scheduled updates store model artifacts and normalized market-derived data. If you want a public portfolio, publish a separate code-only copy and review data-provider terms before sharing data.
3. Optional: migrate the real models and forecasts you already generated. In the professional notebook, run its export cell, download `WPF_Private_State.zip`, and extract its contents into the repository's `state/` directory. Ensure `state/reports/active_refresh.json` exists. Do **not** upload your original Drive wholesale. If skipped, the first successful API refresh trains fresh category models from the latest data. The supplied ZIP contains code only, not your original Drive files or fake market data.
4. Open the VS Code terminal in the project directory. Run (replace `YOUR_USERNAME`):

```bash
git init
git add .
git commit -m "Initial AI Winning Product Finder project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/AI-Winning-Product-Finder.git
git push -u origin main
```

Git may ask you to sign in or configure `user.name` / `user.email`. If your remote is not empty, clone it first and copy the project files into it rather than force-pushing. Check that `.github/workflows/daily_update.yml` is visible in the repo. Do not upload the ZIP itself instead of the extracted files.

5. In GitHub open **Settings → Secrets and variables → Actions → New repository secret**. Name: `SERPAPI_KEY`. Value: your current private SerpApi key. Never add the actual key to code, README, notebook outputs or `.env.example`. Rotate any key previously shown publicly.
6. Open **Actions → Pakistan market refresh → Run workflow**, select the default branch `main` and run. If needed enable Actions in repo Settings → Actions → General. The workflow asks for `contents: write` so the bot can commit results. Repository/organization settings and branch protection must permit this. The first run may train all five models. If it succeeds, check the updated `state/reports/live_master_product_predictions.csv` (69 rows), `live_all_categories_top10.csv` (50 rows) and `active_refresh.json`. If it fails, inspect the job log; a failed run does not push replacement state.

### Automatic schedule and budget

- Daily trigger: 06:17 Pakistan time (01:17 UTC). GitHub can delay scheduled jobs; this is not a guaranteed exact execution time.
- Full API refresh: every third calendar day (10–11 per month). 16 requests normally, up to 18 when Electronics needs a direct Smart Watch bridge. That is 160–198 scheduled requests/month, excluding manual runs, failures/retries and other account usage. Check your actual quota. SerpApi free plan currently offers 250 searches/month; review plan conditions, particularly before commercial use.
- Scheduled jobs on other days only check the saved forecast. The weekly model excludes incomplete weeks, so a daily check does not imply a new data point or new forecast horizon every day.
- Retraining: every 30 days or when reuse/scale alignment fails; if an existing reference cannot align reliably, the system rebuilds from current API batches, retrains and evaluates. If the bridge itself is unreliable the run fails instead of publishing questionable values. This is scheduled retraining, **not** a production drift detector or a guarantee that each replacement model beats its predecessor. Evaluation compares the chosen ML method with the historical-average baseline.
- State: a compact snapshot of trusted model artifacts, training-scale data, cleaned series, evaluation reports when available and latest predictions is committed to the private repo. Raw API caches are ignored by Git. The initial state folder is empty. Git retains history; periodically monitor storage. Never load untrusted `.pkl` files or switch the data-containing repository to public.
- Scheduled workflow must exist on default branch. GitHub public repositories may disable inactive schedules; this refresh job intentionally skips public repos.

## Run locally

Use Python 3.12. In PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

If no valid state exists, supply `SERPAPI_KEY` as an environment variable through a secure prompt, or use the private GitHub workflow. PowerShell example (input is masked):

```powershell
$secret = Read-Host 'SerpApi key' -AsSecureString
$env:SERPAPI_KEY = [System.Net.NetworkCredential]::new('', $secret).Password
python auto_update.py --mode api
Remove-Item Env:SERPAPI_KEY
```

To launch the saved forecast dashboard (no API calls):

```powershell
python app.py
```

Open http://127.0.0.1:7860. For a trusted existing folder, set `WPF_STATE_DIR` or run `python auto_update.py --state-dir PATH`. For cached data run `python auto_update.py --mode cached` (requires full dated API batch cache); `--retrain` explicitly forces training. `--compact` is intended for disposable GitHub/local state, **never** the original Drive folder; it removes raw caches and old snapshots from that copy.

## Website hosting

GitHub stores this Python project and runs scheduled jobs. GitHub Pages cannot execute the Gradio Python backend. `app.py` is ready for a Python-capable host, but a permanent public website is not deployed by this package. A host must have access to the latest private state (e.g. authenticated deployment after each successful refresh or a protected persistent storage service), and must set `WPF_HOST=0.0.0.0`, a port and an appropriate password/access policy. Do not embed a GitHub token or API key in browser code. You can use the temporary Colab link or local app now. Permanent deployment and the automatic state sync to a host are separate steps.

## Repository contents

- `notebooks/` — professional standalone Colab notebook with source, restore and export.
- `src/pipeline.py` — catalog, API fetching, validation, scale alignment, feature engineering, training, model restore and prediction.
- `src/analysis.py` — reusable EDA summary.
- `app.py` — Gradio website.
- `auto_update.py` — scheduler entry point and retraining policy.
- `export_state.py` — portable private state migration and compact publishing.
- `.github/workflows/` — daily scheduled refresh and offline tests.
- `tests/` — synthetic offline tests; no fake data shipped as real market data.
- `requirements*.txt` — tested dependency versions; `.gitignore` — secret and raw cache exclusions.

## Limitations and references

Search interest is a relative proxy, not sales. Different comparison batches use approximate alignment; rescaled values can exceed 100 and are comparable only within a category. Low-volume or unstable keywords can fail validation. No Daraz, advertising or profit data is integrated. This is an educational project, not a guarantee of commercial results. Original live data and models are not included in the source package. Offline tests do not validate access to your API, Drive, GitHub account or future hosting.

- Google Trends API: https://developers.google.com/search/apis/trends
- SerpApi Google Trends: https://serpapi.com/google-trends-api
- SerpApi pricing: https://serpapi.com/pricing
- GitHub scheduled workflows: https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule
- GitHub Actions secrets: https://docs.github.com/en/actions/security-for-github-actions/security-guides/using-secrets-in-github-actions
- Gradio: https://www.gradio.app/guides/sharing-your-app
