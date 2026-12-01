# User Guide — NewsBot Intelligence System 2.0

Welcome to **NewsBot 2.0**, an AI news analysis and conversational intelligence desk designed for editors, media analysts, and research teams.

## Quick Start for Non-Technical Users

1. **Open the Web Dashboard** (once launched locally via `python app.py` at `http://127.0.0.1:5000`, or via Streamlit `streamlit run streamlit_app.py`).
2. **Analyze a Single Article (`/article`):**
   - Paste any English, Spanish, French, or German news article into the text box.
   - Click **Run Full Analysis**.
   - Inspect the predicted **Category & Subcategory**, **Confidence & Review Flag**, **Sentiment & Emotion Profile**, **Key Entities**, **Topic Tags**, **Concise Summary**, and **Bias / Fact-Check Audit**.
   - If `review_required` is `true`, route the article to a human editor before publishing.
3. **Process Multiple Articles (`/batch`):**
   - Paste multiple articles separated by `---` or blank lines.
   - Click **Process Batch** to view automated macro insights and per-article summaries.
4. **Ask Natural Language Questions (`/chat`):**
   - Type queries such as:
     - `"Show me positive tech news from this week"`
     - `"Summarize those stories"`
     - `"What are the main discovered topics?"`
     - `"Show sentiment trends for politics"`
   - Optionally enter comma-separated interests (e.g., `tech, ai, business`) to prioritize matching articles.
5. **Explore Interactive Charts (`/visualizations`):**
   - View discovered topic prevalence and sentiment distributions across categories.

## Learning Through the Tutorial Notebooks (`notebooks/`)

Run the notebooks sequentially (`01` → `07`) in JupyterLab or Google Colab:
- `01_Data_Exploration.ipynb` — Upload `BBC News Train.csv`, inspect data quality checks, and explore top TF-IDF terms.
- `02_Advanced_Classification.ipynb` — Compare four classifiers with CV and explore BERT/few-shot extensions.
- `03_Topic_Modeling.ipynb` — Discover latent themes with LDA & NMF and forecast emerging keywords.
- `04_Language_Models.ipynb` — Generate summaries and search semantically similar stories.
- `05_Multilingual_Analysis.ipynb` — Detect languages, translate articles, and compare regional framing.
- `06_Conversational_Interface.ipynb` — Test intent detection and multi-turn conversational memory.
- `07_System_Integration.ipynb` — Execute the unified `NewsBotPlatform` end-to-end and export briefings.

## Frequently Asked Questions (FAQ)

**Q: Why does an article get flagged with `review_required: true`?**
A: When the margin between the top two predicted categories falls below the validation-calibrated threshold, NewsBot flags the article for human review rather than guessing silently.

**Q: Can NewsBot handle languages other than English?**
A: Yes. Non-English input is automatically detected, translated to English via `NewsTranslator` (either live API when enabled or domain glossary fallback), and scored for regional framing.

**Q: Are bias and fact-check scores definitive truth verdicts?**
A: No. Bias indicators measure loaded/hedging lexical cues, and fact-checking measures textual corroboration against the registered reference corpus. Always verify claims against primary journalism sources.

**Q: What if `BBC News Train.csv` is not present locally?**
A: The web app boots with a sample bootstrap corpus so all UI endpoints work immediately. Download `BBC News Train.csv` from Kaggle and place it in `data/raw/` (or upload in Colab) to train on the full 1,438-article benchmark.
