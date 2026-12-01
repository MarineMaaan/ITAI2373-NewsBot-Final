"""Streamlit rapid-prototyping web interface for NewsBot Intelligence System 2.0."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.analysis.classifier import NewsClassifier
from src.analysis.topic_modeler import TopicModeler
from src.conversation.query_processor import QueryProcessor, SAMPLE_BOOTSTRAP_CORPUS
from src.multilingual.cross_lingual_analyzer import CrossLingualAnalyzer
from src.research.bias_fact_checker import BiasDetector, FactChecker

st.set_page_config(page_title="NewsBot 2.0 Intelligence Desk", layout="wide")


@st.cache_resource
def load_components():
    clf = NewsClassifier(load_nlp=True)
    tm = TopicModeler(n_topics=5, method="lda")
    tm.fit_transform([x["text"] for x in SAMPLE_BOOTSTRAP_CORPUS])
    qp = QueryProcessor(topic_modeler=tm)
    ml = CrossLingualAnalyzer()
    bd = BiasDetector()
    fc = FactChecker(
        reference_corpus=[{"source": x["article_id"], "text": x["text"]} for x in SAMPLE_BOOTSTRAP_CORPUS]
    )
    return clf, tm, qp, ml, bd, fc


classifier, topic_modeler, query_processor, multilingual, bias_detector, fact_checker = load_components()

st.title("NewsBot Intelligence System 2.0")
st.caption("Advanced NLP Analysis, Topic Discovery, Multilingual Intelligence & Conversational AI")

tabs = st.tabs([
    "Article Analyzer",
    "Batch & Topics",
    "Multilingual Lens",
    "Conversational Bot",
    "Research Extensions",
])

with tabs[0]:
    article = st.text_area(
        "Paste a news article (any supported language):",
        height=180,
        value="A technology company unveiled a new AI processor that reduces data center energy use by 30 percent. Industry analysts welcomed the strong performance gains.",
    )
    if st.button("Analyze Article", type="primary"):
        lang = multilingual.detector.detect(article)
        working = (
            multilingual.translator.translate(article, "en", str(lang["language"]))["translated_text"]
            if lang["language"] != "en"
            else article
        )
        col1, col2, col3 = st.columns(3)
        clf_res = classifier.predict(working)
        sent_res = classifier.get_sentiment(working)
        summ_res = classifier.summarize(working)
        col1.metric("Category", clf_res["category"].title(), clf_res["subcategory"])
        col2.metric("Confidence", f"{clf_res['confidence']:.1%}", f"Review: {clf_res['review_required']}")
        col3.metric("Sentiment", sent_res["label"].title(), f"{sent_res['compound']:+.3f}")
        st.subheader("Summary")
        st.write(summ_res["summary"])
        st.subheader("Entities & Topics")
        st.json({"entities": classifier.extract_entities(working), "topics": topic_modeler.get_article_topics(working)})

with tabs[1]:
    st.subheader("Topic Discovery (LDA / NMF)")
    vis = topic_modeler.visualize_topics()
    st.dataframe(pd.DataFrame(vis["topics"])[["topic_id", "label", "prevalence"]], use_container_width=True)

with tabs[2]:
    st.subheader("Cross-Language Detection & Cultural Framing")
    ml_text = st.text_area(
        "Enter non-English or English news excerpt:",
        value="El informe analiza empresa acciones mercado beneficios en el sector.",
    )
    if st.button("Translate & Analyze"):
        st.json(multilingual.process_article(ml_text, classifier=classifier))

with tabs[3]:
    st.subheader("Natural Language Query Interface")
    user_q = st.text_input("Ask NewsBot 2.0:", value="Show me positive tech news from this week")
    if st.button("Send Query"):
        st.write(query_processor.process(user_q))

with tabs[4]:
    st.subheader("Bias Detection & Claim Cross-Referencing")
    res_text = st.text_area(
        "Article to audit for framing bias and claims:",
        value="Analysts reported that AI chip revenues rose 25% in Q3, though critics warned of market concentration.",
    )
    if st.button("Run Research Audit"):
        st.json({"bias": bias_detector.analyze_bias(res_text), "fact_check": fact_checker.verify_article(res_text)})
