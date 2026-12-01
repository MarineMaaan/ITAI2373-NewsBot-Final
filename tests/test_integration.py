"""End-to-end integration tests for NewsBotPlatform, conversational AI, multilingual, research, and Flask UI."""

from src.language_models.embeddings import SemanticEmbedder
from src.language_models.summarizer import NewsSummarizer
from src.multilingual.cross_lingual_analyzer import CrossLingualAnalyzer
from src.pipeline import NewsBotPlatform
from src.research.bias_fact_checker import BiasDetector, FactChecker, UserPersonalizer
from src.research.multimodal_analyzer import MultimodalNewsAnalyzer
from src.research.stream_processor import LiveStreamProcessor, TrendPredictor


def test_end_to_end_platform_and_conversational_query():
    platform = NewsBotPlatform(load_nlp=False)
    article = (
        "A semiconductor company unveiled an energy-efficient AI processor today. "
        "Analysts praised the 30 percent gain in cloud computing efficiency, while engineers "
        "noted strong adoption across enterprise software platforms."
    )
    analysis = platform.analyze_article(article)
    assert analysis["classification"]["category"] in {"tech", "business"}
    assert "summary" in analysis["summary"]
    assert "bias_analysis" in analysis
    assert "fact_check" in analysis

    reply = platform.query("Show me positive tech news from this week", return_structured=True)
    assert reply["intent"] == "filter_articles"
    assert len(reply["matches"]) >= 1

    follow_up = platform.query("Summarize those", return_structured=True)
    assert follow_up["slots"].get("category") == "tech"


def test_summarizer_embeddings_and_multilingual():
    docs = [
        "AI processors speed up cloud computing workloads and cut server energy consumption.",
        "Football strikers scored twice to secure the national league cup victory.",
        "Central banks kept interest rates unchanged after inflation eased.",
    ]
    embedder = SemanticEmbedder(use_sentence_transformers=False)
    embedder.fit_index(docs)
    hits = embedder.search_similar("cloud AI chip energy", top_k=2)
    assert hits[0]["doc_index"] == 0

    summarizer = NewsSummarizer(use_transformer=False)
    summ = summarizer.summarize(" ".join(docs), num_sentences=2)
    assert summ["sentence_count"] <= 2

    ml = CrossLingualAnalyzer()
    es_out = ml.process_article("El informe analiza empresa acciones mercado beneficios en el sector.")
    assert es_out["detection"]["language"] == "es"
    assert "company" in es_out["translation"]["translated_text"]


def test_research_extensions_multimodal_stream_trend_bias_fact_personalize():
    mm = MultimodalNewsAnalyzer()
    mm_res = mm.analyze(
        "The software company released a flagship mobile processor.",
        image_captions=["Photo of the new mobile processor on a test bench."],
        video_transcript="Engineers demonstrated the processor efficiency.",
    )
    assert mm_res["modalities_present"]["images"] is True
    assert mm_res["mean_cross_modal_alignment"] is not None

    stream = LiveStreamProcessor()
    events = stream.process_stream([{"text": "Markets climbed 2 percent after strong tech earnings."}])
    assert len(events) == 1

    tp = TrendPredictor()
    forecasts = tp.forecast_keywords(
        [
            ["football match stadium goal"],
            ["quantum processor chip research"],
            ["quantum processor breakthrough quantum chip"],
        ],
        top_k=5,
    )
    assert any(f["term"] == "quantum" for f in forecasts)

    bd = BiasDetector()
    bias = bd.analyze_bias("Analysts reportedly noted a 10% gain in quarterly revenue.")
    assert "objectivity_score" in bias

    fc = FactChecker([{"source": "reuters", "text": "Cloud revenue rose 25 percent in Q3."}])
    fc_res = fc.verify_article("Company officials reported that cloud revenue rose 25 percent in Q3.")
    assert fc_res["claims"][0]["status"] in {"corroborated", "partially_related"}

    pers = UserPersonalizer({"tech": 2.0})
    ranked = pers.rank_articles([{"category": "sport", "text": "goal"}, {"category": "tech", "text": "chip"}])
    assert ranked[0]["category"] == "tech"


def test_flask_app_endpoints():
    from app import app

    client = app.test_client()
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200
    resp = client.post(
        "/analyze",
        json={"text": "A software company unveiled a new AI chip for cloud servers and enterprise security."},
    )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert "classification" in payload and "topics" in payload and "summary" in payload

    q_resp = client.post("/query", json={"query": "Show me positive tech news from this week"})
    assert q_resp.status_code == 200
    assert "response" in q_resp.get_json()
