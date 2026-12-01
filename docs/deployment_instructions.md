# Deployment Instructions — Quick Reference

For complete local, Docker, Heroku, Streamlit, and Google Colab deployment steps, see [deployment_guide.md](deployment_guide.md).

## Minimal Checklist

1. Install Python 3.11+ dependencies: `pip install -r requirements.txt`
2. Download NLP assets: `python -m spacy download en_core_web_sm` and NLTK `vader_lexicon`
3. Copy `config/api_keys_template.txt` → `config/api_keys.txt` (never commit real keys)
4. Verify tests: `pytest -v`
5. Launch web server:
   - Flask: `python app.py` (or `gunicorn app:app --bind 0.0.0.0:5000`)
   - Streamlit: `streamlit run streamlit_app.py`
   - Docker: `docker build -t newsbot-2 . && docker run -p 5000:5000 newsbot-2`
