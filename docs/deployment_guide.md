# Deployment Guide — NewsBot Intelligence System 2.0

## 1. Local Installation (Windows / macOS / Linux)

Requires Python 3.11 or 3.12.

```powershell
git clone https://github.com/MarineMaaan/ITAI2373-NewsBot-Final.git
cd ITAI2373-NewsBot-Final
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m spacy download en_core_web_sm
.\.venv\Scripts\python.exe -c "import nltk; nltk.download('vader_lexicon')"
```

## 2. Configuration & Secrets

1. Copy `config/api_keys_template.txt` to `config/api_keys.txt`.
2. Fill in only the keys you intend to use (leave others untouched; `config/api_keys.txt` is gitignored).
3. Set `FLASK_SECRET_KEY` via environment variable before deploying publicly.

## 3. Running Locally

- **Flask Web App:** `python app.py` (serves at `http://127.0.0.1:5000`)
- **Production WSGI (Linux/Docker):** `gunicorn app:app --bind 0.0.0.0:5000 --workers 2 --timeout 120`
- **Streamlit App:** `streamlit run streamlit_app.py` (serves at `http://localhost:8501`)
- **Automated Verification:** `pytest -v`

## 4. Docker Deployment

```bash
docker build -t newsbot-2:latest .
docker run -d -p 5000:5000 -e FLASK_SECRET_KEY="replace-with-strong-secret" newsbot-2:latest
```

## 5. Heroku / Render / PaaS Deployment

`Procfile` is included at the repository root:
```text
web: gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --timeout 120
```

```bash
heroku create newsbot-intelligence-2
heroku config:set FLASK_SECRET_KEY="replace-with-strong-secret"
git push heroku main
```

## 6. Google Colab Notebook Execution

Open any notebook under `notebooks/` in Google Colab, run the first cell to clone the repository and add `src/` to `sys.path`, and upload `BBC News Train.csv` when prompted by `01_Data_Exploration.ipynb` or `07_System_Integration.ipynb`.
