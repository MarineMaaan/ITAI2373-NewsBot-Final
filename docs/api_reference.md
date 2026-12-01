# API Reference — NewsBot Intelligence System 2.0

## 1. Python Package API

### `src.pipeline.NewsBotPlatform`
- `NewsBotPlatform(settings: Optional[Settings] = None, load_nlp: bool = True)`
- `fit_corpus(csv_source: Union[bytes, str, Path]) -> Dict[str, Any]` — Validates CSV, enriches linguistic features, fits CV classifier, fits `TopicModeler`, builds `SemanticEmbedder` index, and attaches corpus to `QueryProcessor`.
- `analyze_article(text: str, include_research: bool = True) -> Dict[str, Any]` — End-to-end language detection, translation, classification, sentiment, NER, topics, summary, enhancement, bias, and fact-check.
- `analyze_batch(texts: Sequence[str]) -> List[Dict[str, Any]]`
- `query(user_query: str, return_structured: bool = False) -> Any`

### `src.data_processing`
- `clean_text(value: Any) -> str`
- `read_bbc_csv(source, categories=..., min_words=40, min_rows=500, max_rows=2000, seed=42) -> Tuple[DataFrame, Dict]`
- `make_splits(df, seed=42, test_and_val_fraction=0.30) -> Tuple[ndarray, ndarray, ndarray]`
- `DataValidator.validate_csv(source)` / `DataValidator.validate_single_article(text)` / `DataValidator.quality_report(df)`
- `TextPreprocessor.extract_features(text)` / `TextPreprocessor.preprocess_corpus(texts)`
- `FeatureExtractor.fit_tfidf(docs)` / `FeatureExtractor.top_tfidf_terms(docs, top_k=15)` / `FeatureExtractor.extract_custom_features(records)`

### `src.analysis`
- `NewsClassifier`: `.fit(df, splits, n_splits=3)`, `.predict(article_text)`, `.get_sentiment(article_text)`, `.extract_entities(article_text)`, `.summarize(article_text, num_sentences=3)`, `.save(path)`, `.load(path)`
- `SentimentAnalyzer`: `.analyze(text)`, `.track_evolution(records, timestamps=None, window=5)`, `.summarize_by_category(df)`
- `NERExtractor`: `.extract(text)`, `.build_entity_network(records, top_n=30)`
- `TopicModeler(n_topics=10, method='lda', seed=42)`: `.fit_transform(documents)`, `.transform(documents)`, `.get_topic_words(topic_id, n_words=10)`, `.get_article_topics(article_text, top_k=3)`, `.track_topic_evolution(...)`, `.cluster_articles(n_clusters=5)`, `.visualize_topics()`

### `src.language_models`
- `NewsSummarizer`: `.summarize(text, num_sentences=3, max_length=130, min_length=35)`, `.extractive_summarize(text, num_sentences=3)`
- `ContentGenerator`: `.enhance_article(analysis)`, `.generate_corpus_insights(analyzed_records)`
- `SemanticEmbedder`: `.fit_index(documents, metadata=None)`, `.encode(texts)`, `.expand_query(query, top_k_terms=5)`, `.search_similar(query, top_k=5, expand=True)`

### `src.multilingual`
- `LanguageDetector.detect(text) -> Dict`
- `NewsTranslator.translate(text, target_lang='en', source_lang=None) -> Dict`
- `CrossLingualAnalyzer`: `.process_article(text, classifier=None)`, `.compare_sources(articles, classifier=None)`, `.summarize_regional_coverage(df)`

### `src.conversation`
- `IntentClassifier.classify(query) -> Dict`
- `QueryProcessor`: `.set_corpus(records)`, `.set_user_interests(interests)`, `.reset_context()`, `.process(user_query, return_structured=False)`
- `ResponseGenerator.generate(intent, slots, matches, extra=None, user_interests=None) -> Dict`

### `src.research`
- `TransformerNewsClassifier`: `.fit(texts, labels, epochs=2)`, `.predict(texts)`
- `FewShotClassifier`: `.fit_support_set(support_examples)`, `.predict(texts)`
- `MultimodalNewsAnalyzer.analyze(article_text, image_captions=(), video_transcript='', video_metadata=None, image_paths=())`
- `LiveStreamProcessor`: `.ingest_rss(feed_url, max_items=25)`, `.process_stream(items)`, `.stream_summary()`
- `TrendPredictor.forecast_keywords(windowed_texts, top_k=10)`
- `BiasDetector.analyze_bias(text)`
- `FactChecker.verify_article(text)`
- `UserPersonalizer`: `.record_interaction(category, keywords=(), weight=1.0)`, `.rank_articles(articles)`

---

## 2. Flask REST API (`app.py`)

| Method & Route | Payload / Response | Description |
|---|---|---|
| `GET /` | HTML | System overview dashboard |
| `GET /article` | HTML | Single-article analyzer UI |
| `GET /batch` | HTML | Multi-article batch processor UI |
| `GET /chat` | HTML | Conversational query UI |
| `GET /visualizations` | HTML | Interactive Plotly topic & sentiment charts |
| `POST /analyze` | `{"text": "..."}` → JSON | Full classification, sentiment, NER, topics, summary, bias, fact-check |
| `POST /api/batch` | `{"articles": [...]}` → JSON | Batch classification + generated corpus insights |
| `POST /query` | `{"query": "...", "interests": [...]}` → JSON | Natural language query response & structured matches |
| `POST /api/translate` | `{"text": "..."}` → JSON | Language detection, translation, and framing analysis |
| `POST /api/research/few-shot` | `{"support": {...}, "queries": [...]}` → JSON | Few-shot classification for custom categories |
| `GET /health` | JSON | Service readiness probe |
