# Start here — upload to GitHub

1. Extract this ZIP. Open the extracted `AI-Winning-Product-Finder` folder in VS Code.
2. Create a **private**, empty repo on GitHub named `AI-Winning-Product-Finder`.
3. To keep your real existing models and forecasts, open the professional notebook in Colab and run the export section. Unzip `WPF_Private_State.zip` **inside** `state/`. Optional: you can skip this and let the first API run train new models.
4. Run the Git commands in README (replace YOUR_USERNAME).
5. Add `SERPAPI_KEY` to repo Settings → Secrets and variables → Actions.
6. Actions → Pakistan market refresh → Run workflow. Check the logs and `state/reports`.
7. Your private repo now has scheduled updates. To view the website locally, install `requirements.txt` and run `python app.py`. For Colab, use the notebook's restore section.

No API key or actual private dataset is included. Keep the project-state repo private. Permanent website hosting is not part of GitHub Actions and still needs configuration. Read README for limits, schedule and troubleshooting.
