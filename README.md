# NewsBot Intelligence System 2.0

**Benjamin LaCount II · ITAI 2373 Final Capstone · Solo Project · MarineMaaan · December 1, 2026**

NewsBot Intelligence System 2.0 expands the [midterm NewsBot foundation](https://github.com/MarineMaaan/ITAI2373-NewsBot-Midterm) into a modular, production-structured NLP analysis platform combining multi-level news classification, LDA/NMF topic discovery, language-model summarization and semantic search, multilingual translation and cultural framing, a stateful conversational query interface, a full-stack Flask/Streamlit web application, and eight advanced research extensions.

## Architecture Overview

| Module | Package / Entry Point | Core Capabilities |
|---|---|---|
| **Data Processing** | `src/data_processing/` | Markup/URL/Unicode cleaning, spaCy linguistic extraction, SHA-256 & canonical duplicate validation, leak-safe TF-IDF & syntax features |
| **Module A: Content Analysis** | `src/analysis/` | Multi-level classification with CV selection & margin review flags, VADER/emotion tone & evolution, standard/custom NER + dependency relations, LDA/NMF topic modeling & clustering |
| **Module B: Language Models** | `src/language_models/` | Extractive TF-IDF TextRank & BART/T5 abstractive summarization, contextual insight generation, SentenceTransformer / SVD semantic search & query expansion |
| **Module C: Multilingual** | `src/multilingual/` | Automatic language detection (`langdetect` + script/stopword fallback), translation (`deep-translator` + domain glossary fallback), cross-lingual & cultural framing comparison |
| **Module D: Conversational AI** | `src/conversation/` | Intent classification & slot extraction, multi-turn context carryover, personalized ranking, structured natural language responses |
| **Bonus: Web Frontend (30 pts)** | `app.py`, `streamlit_app.py`, `templates/` | Complete Flask application (`/`, `/analyze`, `/query`, `/batch`, `/visualizations`, `/api/batch`, `/api/translate`) + Streamlit UI + Docker/Heroku deployment |
| **Bonus: Research Extensions (20 pts)** | `src/research/` | BERT/RoBERTa fine-tuning, prototype few-shot classification, multimodal text+image/video fusion, live RSS stream processing, trend forecasting, bias detection, claim cross-referencing, user personalization |

## Midterm Baseline Continuity

NewsBot 2.0 builds directly on the validated [NewsBot Midterm](https://github.com/MarineMaaan/ITAI2373-NewsBot-Midterm) pipeline evaluated on the Kaggle BBC News Classification dataset (`1,490` uploaded rows → `1,438` retained unique substantial articles across `1,006` train / `216` validation / `216` test):

- **Selected Midterm Classifier:** Linear SVM (**98.15% accuracy**, **0.9808 macro-F1**), outperforming Logistic Regression (97.69%) and Multinomial Naive Bayes (97.22%).
- **Leakage Controls Preserved:** Canonical exact deduplication runs before stratified splitting; TF-IDF vocabulary, chi-squared selection, and scalers fit exclusively inside training folds; validation margins calibrate the human-review threshold.
- **Studio Domain Motivation:** Extends Benjamin's editorial routing workflow toward future adaptation for game-studio player review monitoring (bugs, performance, gameplay, value).

## Repository Layout

```text
ITAI2373-NewsBot-Final/
├── README.md
├── requirements.txt
├── app.py                     # Flask web application (Bonus)
├── streamlit_app.py           # Streamlit UI alternative (Bonus)
├── Dockerfile & Procfile      # Container & Heroku deployment (Bonus)
├── config/
│   ├── settings.py
│   └── api_keys_template.txt
├── src/
│   ├── pipeline.py            # Unified NewsBotPlatform orchestrator
│   ├── data_processing/       # text_preprocessor.py, feature_extractor.py, data_validator.py
│   ├── analysis/              # classifier.py, sentiment_analyzer.py, ner_extractor.py, topic_modeler.py
│   ├── language_models/       # summarizer.py, generator.py, embeddings.py
│   ├── multilingual/          # language_detector.py, translator.py, cross_lingual_analyzer.py
│   ├── conversation/          # intent_classifier.py, query_processor.py, response_generator.py
│   ├── research/              # transformer_classifier.py, multimodal_analyzer.py, stream_processor.py, bias_fact_checker.py
│   └── utils/                 # visualization.py, evaluation.py, export.py
├── templates/ & static/       # HTML/CSS/JS templates for Dashboard, Article, Batch, Query, Visualizations
├── notebooks/                 # 01_Data_Exploration.ipynb ... 07_System_Integration.ipynb
├── tests/                     # test_preprocessing.py, test_classification.py, test_topic_modeling.py, test_integration.py
├── data/                      # raw/, processed/, models/, results/
├── docs/                      # technical_documentation.md, user_guide.md, api_reference.md, deployment_guide.md, individual_contributions.md
└── reports/                   # PDF reports and PowerPoint presentation
```

## Setup & Installation

### 1. Local Python Environment (Python 3.11+)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m spacy download en_core_web_sm
.\.venv\Scripts\python.exe -c "import nltk; nltk.download('vader_lexicon')"
```

### 2. Optional Environment Variables & API Keys

Copy `config/api_keys_template.txt` to `config/api_keys.txt` (gitignored) or set environment variables:
- `NEWSBOT_ENABLE_TRANSFORMERS=true` to enable HuggingFace BART/DistilBERT/SentenceTransformer inference (defaults to fast CPU/offline deterministic modes when unset).
- `NEWSBOT_ENABLE_TRANSLATION_API=true` to enable live `deep-translator` calls (defaults to deterministic domain glossary fallback).
- `FLASK_SECRET_KEY=...` for production web sessions.

### 3. Dataset Acquisition

Download `BBC News Train.csv` from the [Kaggle BBC News Classification competition](https://www.kaggle.com/competitions/learn-ai-bbc/data) and place it in `data/raw/BBC News Train.csv` (or upload via the Google Colab prompt in `notebooks/01_Data_Exploration.ipynb`).

### 4. Running Interfaces & Tests

```powershell
# Run automated unit and integration tests
pytest -v

# Launch Flask web application (http://127.0.0.1:5000)
python app.py

# Or launch Streamlit alternative
streamlit run streamlit_app.py
```

## Individual Contribution Summary & AI Disclosure

- **Sole Student Contributor:** **Benjamin LaCount II** (`MarineMaaan`) completed all planning, architectural design, midterm-to-2.0 integration, testing design, documentation review, and final submission quality assurance as a solo capstone project (no group placeholders or fabricated teammates).
- **AI Assistance Disclosure:** AI coding and drafting assistance was utilized for boilerplate acceleration, refactoring modular Python packages, web template scaffolding, and documentation formatting; all design requirements, domain framing, verification, and editorial decisions remain the student's responsibility. See [docs/individual_contributions.md](docs/individual_contributions.md).

## References

- Kaggle BBC News Classification Competition: https://www.kaggle.com/competitions/learn-ai-bbc/data
- scikit-learn Common Pitfalls & Leakage Prevention: https://scikit-learn.org/stable/common_pitfalls.html
- spaCy Linguistic Features & Training: https://spacy.io/usage/linguistic-features
- Hutto, C. J., & Gilbert, E. (2014). *VADER: A Parsimonious Rule-Based Model for Sentiment Analysis of Social Media Text*. ICWSM.
- HuggingFace Transformers & Sentence-Transformers Documentation: https://huggingface.co/docs/transformers
