"""Complete Flask web application for NewsBot Intelligence System 2.0.

Implements the core Flask endpoints (/ , /analyze, /query) specified in the
project blueprint alongside full interactive views for batch processing,
multilingual translation, conversational exploration, visualizations, and
advanced research extensions (bias detection, fact checking, few-shot, trends).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

from flask import Flask, jsonify, render_template, request, session

from config.settings import get_settings, load_api_keys
from src.analysis.classifier import NewsClassifier
from src.analysis.topic_modeler import TopicModeler
from src.conversation.query_processor import QueryProcessor, SAMPLE_BOOTSTRAP_CORPUS
from src.language_models.generator import ContentGenerator
from src.multilingual.cross_lingual_analyzer import CrossLingualAnalyzer
from src.research.bias_fact_checker import BiasDetector, FactChecker, UserPersonalizer
from src.research.stream_processor import TrendPredictor
from src.research.transformer_classifier import FewShotClassifier

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

settings = get_settings()
api_keys = load_api_keys()

app = Flask(__name__)
app.secret_key = api_keys.get("FLASK_SECRET_KEY", settings.flask_secret_key)

# Initialize NLP components (lazy/safe bootstrap out of the box)
model_file = settings.models_dir / "newsbot_classifier.joblib"
classifier = NewsClassifier(
    seed=settings.seed,
    model_path=model_file if model_file.exists() else None,
    spacy_model=settings.spacy_model,
    load_nlp=True,
)
topic_modeler = TopicModeler(
    n_topics=min(5, settings.default_n_topics),
    method=settings.default_topic_method,
    seed=settings.seed,
)
topic_modeler.fit_transform([item["text"] for item in SAMPLE_BOOTSTRAP_CORPUS])

query_processor = QueryProcessor(topic_modeler=topic_modeler)
cross_lingual = CrossLingualAnalyzer()
content_generator = ContentGenerator(summarizer=classifier.summarizer)
bias_detector = BiasDetector()
fact_checker = FactChecker(
    reference_corpus=[
        {"source": item["article_id"], "text": item["text"]} for item in SAMPLE_BOOTSTRAP_CORPUS
    ]
)
trend_predictor = TrendPredictor()
few_shot_classifier = FewShotClassifier()
personalizer = UserPersonalizer()


@app.route("/")
def dashboard() -> str:
    """Render system overview dashboard."""
    topics = topic_modeler.visualize_topics().get("topics", [])
    return render_template(
        "dashboard.html",
        categories=settings.categories,
        topics=topics,
        sample_count=len(query_processor.corpus),
        recent_history=session.get("recent_analyses", [])[-5:],
    )


@app.route("/article")
def article_page() -> str:
    """Render single article analysis page."""
    return render_template("analyze.html")


@app.route("/batch")
def batch_page() -> str:
    """Render batch article processing interface."""
    return render_template("batch.html")


@app.route("/chat")
def query_page() -> str:
    """Render conversational query interface."""
    return render_template("query.html", suggestions=query_processor.response_generator._suggestions())


@app.route("/visualizations")
def visualizations_page() -> str:
    """Render interactive charts and topic/sentiment visualization dashboard."""
    topics = topic_modeler.visualize_topics().get("topics", [])
    corpus = query_processor.corpus
    return render_template(
        "visualizations.html",
        topics_json=json.dumps(topics),
        corpus_json=json.dumps(
            [
                {
                    "category": r.get("category", "unknown"),
                    "sentiment": float(r.get("sentiment", 0.0)),
                    "label": r.get("sentiment_label", "neutral"),
                }
                for r in corpus
            ]
        ),
    )


@app.route("/analyze", methods=["POST"])
def analyze_article():
    """Perform comprehensive NLP analysis on a single submitted article."""
    data = request.get_json(silent=True) or {}
    article_text = str(data.get("text", "")).strip()
    if not article_text:
        return jsonify({"error": "Missing 'text' field in JSON payload."}), 400

    try:
        lang_info = cross_lingual.detector.detect(article_text)
        working_text = article_text
        translation_info = None
        if lang_info["language"] != "en":
            translation_info = cross_lingual.translator.translate(
                article_text, target_lang="en", source_lang=str(lang_info["language"])
            )
            working_text = translation_info["translated_text"]

        classification = classifier.predict(working_text)
        sentiment = classifier.get_sentiment(working_text)
        entities = classifier.extract_entities(working_text)
        topics = topic_modeler.get_article_topics(working_text)
        summary = classifier.summarize(working_text)
        bias = bias_detector.analyze_bias(working_text)
        facts = fact_checker.verify_article(working_text)

        results: Dict[str, Any] = {
            "language": lang_info,
            "translation": translation_info,
            "classification": classification,
            "sentiment": sentiment,
            "entities": entities,
            "topics": topics,
            "summary": summary,
            "bias_analysis": bias,
            "fact_check": facts,
        }
        results["enhancement"] = content_generator.enhance_article(
            {**results, "text": working_text}
        )

        recent = session.get("recent_analyses", [])
        recent.append(
            {
                "category": classification["category"],
                "sentiment": sentiment["label"],
                "snippet": working_text[:100],
            }
        )
        session["recent_analyses"] = recent[-10:]
        return jsonify(results)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/batch", methods=["POST"])
def analyze_batch():
    """Analyze a JSON list of article texts and aggregate insights."""
    data = request.get_json(silent=True) or {}
    articles: List[str] = data.get("articles", [])
    if not isinstance(articles, list) or not articles:
        return jsonify({"error": "Provide a non-empty 'articles' list."}), 400
    if len(articles) > settings.max_batch_articles:
        return jsonify({"error": f"Batch exceeds limit of {settings.max_batch_articles} articles."}), 400

    analyzed: List[Dict[str, Any]] = []
    for idx, text in enumerate(articles):
        try:
            clf = classifier.predict(text)
            sent = classifier.get_sentiment(text)
            summ = classifier.summarize(text, num_sentences=2)
            analyzed.append(
                {
                    "index": idx,
                    "classification": clf,
                    "sentiment": sent,
                    "summary": summ,
                    "text": text[:160],
                }
            )
        except ValueError as exc:
            analyzed.append({"index": idx, "error": str(exc)})

    valid = [r for r in analyzed if "error" not in r]
    insights = content_generator.generate_corpus_insights(valid)
    return jsonify({"results": analyzed, "insights": insights, "processed_count": len(valid)})


@app.route("/query", methods=["POST"])
def process_query():
    """Process a conversational natural language query."""
    data = request.get_json(silent=True) or {}
    user_query = str(data.get("query", "")).strip()
    interests = data.get("interests")
    if isinstance(interests, list):
        query_processor.set_user_interests(interests)
    if not user_query:
        return jsonify({"error": "Missing 'query' field in JSON payload."}), 400

    try:
        structured = query_processor.process(user_query, return_structured=True)
        return jsonify({"response": structured["answer"], "structured": structured})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/translate", methods=["POST"])
def translate_and_analyze():
    """Detect language, translate to English, and compare framing."""
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()
    if not text:
        return jsonify({"error": "Missing 'text' field."}), 400
    result = cross_lingual.process_article(text, classifier=classifier)
    return jsonify(result)


@app.route("/api/research/few-shot", methods=["POST"])
def few_shot_classify():
    """Run few-shot classification from user-supplied support examples."""
    data = request.get_json(silent=True) or {}
    support = data.get("support", {})
    queries = data.get("queries", [])
    if not support or not queries:
        return jsonify({"error": "Provide 'support' examples dict and 'queries' list."}), 400
    counts = few_shot_classifier.fit_support_set(support)
    preds = few_shot_classifier.predict(queries)
    return jsonify({"support_counts": counts, "predictions": preds})


@app.route("/health")
def health() -> Any:
    """Readiness probe endpoint."""
    return jsonify({"status": "ok", "version": "2.0.0", "topics": topic_modeler.n_topics})


if __name__ == "__main__":
    app.run(host=settings.flask_host, port=settings.flask_port, debug=settings.flask_debug)
