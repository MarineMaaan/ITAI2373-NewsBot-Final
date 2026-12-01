# Technical Documentation — NewsBot Intelligence System 2.0

**Author:** Benjamin LaCount II (Solo Project) · **Course:** ITAI 2373 · **Version:** 2.0.0

## 1. System Architecture Overview

NewsBot 2.0 transitions the monolithic midterm notebook into a layered Python package (`src/`) orchestrated by `NewsBotPlatform` (`src/pipeline.py`) and backed by centralized typed configuration (`config/settings.py`).

```text
Raw CSV / Live Stream / User Query
        │
        ▼
[DataValidator & TextPreprocessor] ──► Canonical Dedup + Preserved Text + Lemmas + POS/Syntax
        │
        ├──► Module A (src/analysis): Classifier + Sentiment + NER + TopicModeler (LDA/NMF)
        ├──► Module B (src/language_models): Summarizer + ContentGenerator + SemanticEmbedder
        ├──► Module C (src/multilingual): LanguageDetector + NewsTranslator + CrossLingualAnalyzer
        ├──► Module D (src/conversation): IntentClassifier + QueryProcessor + ResponseGenerator
        └──► Research (src/research): Transformers + FewShot + Multimodal + Stream + Bias/Fact + Personalizer
        │
        ▼
Flask Web App (app.py) │ Streamlit UI (streamlit_app.py) │ Notebooks (01-07) │ ReportExporter
```

## 2. Core Design Principles & Data Leakage Prevention

1. **Dual-Representation Preprocessing:** `TextPreprocessor` preserves normalized mixed-case article text (`clean_text`) for VADER sentiment, spaCy NER, dependency parsing, and summarization while generating stopword-filtered lemmas (`processed`) for TF-IDF classification and topic discovery.
2. **Pre-Split Canonical Deduplication:** `DataValidator.validate_csv` computes casefolded alphanumeric canonical keys and drops exact duplicates *before* stratified `70 / 15 / 15` train/validation/test partitioning, raising an explicit error on conflicting labels.
3. **Fold-Safe Feature Learning:** `text_pipeline` and `hybrid_pipeline` encapsulate `TfidfVectorizer`, `SelectPercentile(chi2)`, and `StandardScaler(with_mean=False)` inside `sklearn.pipeline.Pipeline`, preventing vocabulary or scaler leakage across CV folds or into held-out test splits.
4. **Validation-Calibrated Human Review:** Margin thresholds (`top1_score - top2_score`) are computed exclusively on the validation split (`review_coverage_quantile=0.20`), flagging low-margin articles without exposing test labels during calibration.
5. **Graceful Execution Modes:** Every heavy external dependency (HuggingFace Transformers, SentenceTransformers, `deep-translator`, `langdetect`, spaCy `en_core_web_sm`) has an explicit configuration switch in `Settings` and a deterministic CPU fallback so unit tests, offline environments, and starter web sessions execute reliably.

## 3. Module Specifications

### 3.1 Module A — Advanced Content Analysis (`src/analysis/`)
- **`NewsClassifier` (`classifier.py`):** Evaluates Multinomial Naive Bayes, Logistic Regression, Linear SVM, and Random Forest via 3-fold stratified `GridSearchCV` (`scoring='f1_macro'`). Adds multi-level subcategory inference via domain keyword profiles and exposes `.predict()`, `.get_sentiment()`, `.extract_entities()`, and `.summarize()`.
- **`SentimentAnalyzer` (`sentiment_analyzer.py`):** Combines VADER polarity (`compound`, `pos`, `neu`, `neg`), four transparent emotion cue lexicons (`joy`, `fear`, `anger`, `sadness`), sentence-level sentiment arcs, and rolling temporal evolution tracking (`track_evolution`).
- **`NERExtractor` (`ner_extractor.py`):** Extracts `PERSON`, `ORG`, `GPE`, `DATE`, `MONEY`, optional custom spaCy domain entities (`NEWS_OUTLET`, `TECH_PRODUCT`), dependency-parsed agent-action-patient triples (including passive voice and negation), and sentence-level entity co-occurrence networks.
- **`TopicModeler` (`topic_modeler.py`):** Implements both `LatentDirichletAllocation` (CountVectorizer) and `NMF` (TF-IDF with `nndsvda` initialization), supporting `fit_transform`, `transform`, `get_topic_words`, `get_article_topics`, `track_topic_evolution`, `cluster_articles` (KMeans), and `visualize_topics` (Plotly + structured weights).

### 3.2 Module B — Language Understanding & Generation (`src/language_models/`)
- **`NewsSummarizer` (`summarizer.py`):** Supports abstractive `facebook/bart-large-cnn` summarization when `NEWSBOT_ENABLE_TRANSFORMERS=true`, and an extractive TF-IDF centroid + lead-position bias ranker for fast CPU operation.
- **`ContentGenerator` (`generator.py`):** Produces executive article highlights, recommended tags, and corpus-level insight bullets (`generate_corpus_insights`).
- **`SemanticEmbedder` (`embeddings.py`):** Encodes articles using SentenceTransformers (`all-MiniLM-L6-v2`) or TF-IDF + `TruncatedSVD` L2-normalized embeddings, providing cosine semantic search (`search_similar`) and pseudo-relevance feedback query expansion (`expand_query`).

### 3.3 Module C — Multilingual Intelligence (`src/multilingual/`)
- **`LanguageDetector` (`language_detector.py`):** Uses `langdetect` probabilities with a Unicode script (CJK/Arabic/Cyrillic) and Latin function-word fallback.
- **`NewsTranslator` (`translator.py`):** Integrates `deep-translator` with translation caching and an expanded Spanish/French/German-to-English domain glossary fallback.
- **`CrossLingualAnalyzer` (`cross_lingual_analyzer.py`):** Automates detect → translate → classify → sentiment → cultural framing (`policy_regulatory`, `market_commercial`, `civic_social`) comparison across multi-language news desks.

### 3.4 Module D — Conversational Interface (`src/conversation/`)
- **`IntentClassifier` (`intent_classifier.py`):** Detects nine operational intents (`filter_articles`, `summarize`, `topic_explore`, `sentiment_trend`, `entity_lookup`, `compare_languages`, `fact_bias_check`, `export_report`, `general_help`) and extracts category, sentiment, timeframe, entity, and limit slots.
- **`QueryProcessor` (`query_processor.py`):** Maintains multi-turn conversation state (`history`, `context`) for anaphoric follow-ups (e.g., `"Summarize those"`), supports semantic reranking and personalized user interests.
- **`ResponseGenerator` (`response_generator.py`):** Formats human-readable briefings alongside structured JSON payloads and follow-up prompt suggestions.

### 3.5 Advanced Research Extensions (`src/research/`)
- **`TransformerNewsClassifier` & `FewShotClassifier`:** PyTorch/HuggingFace sequence fine-tuning (`distilbert-base-uncased`) and 1–5 shot prototype cosine classification for emerging categories.
- **`MultimodalNewsAnalyzer`:** Fuses body text, image captions/dimensions, and video transcripts, measuring cross-modal TF-IDF/semantic alignment.
- **`LiveStreamProcessor` & `TrendPredictor`:** Deduplicating sliding-window RSS/JSON ingestion and linear-slope/burst-ratio keyword trend forecasting.
- **`BiasDetector`, `FactChecker`, & `UserPersonalizer`:** Sensationalism/hedging/framing bias metrics, numeric/attributed claim extraction with reference-corpus corroboration, and interaction-weighted article reranking.

## 4. Configuration Manual

All parameters are centralized in `config/settings.py` (`Settings` dataclass) and overridable via environment variables:
- `NEWSBOT_SPACY_MODEL` (default `en_core_web_sm`)
- `NEWSBOT_SUMMARY_MODEL` (default `facebook/bart-large-cnn`)
- `NEWSBOT_EMBEDDING_MODEL` (default `sentence-transformers/all-MiniLM-L6-v2`)
- `NEWSBOT_TRANSFORMER_MODEL` (default `distilbert-base-uncased`)
- `NEWSBOT_N_TOPICS` (default `10`), `NEWSBOT_TOPIC_METHOD` (`lda` or `nmf`)
- `NEWSBOT_ENABLE_TRANSFORMERS` (`true`/`false`), `NEWSBOT_ENABLE_TRANSLATION_API` (`true`/`false`)
- `NEWSBOT_HOST`, `NEWSBOT_PORT`, `NEWSBOT_DEBUG`, `FLASK_SECRET_KEY`
