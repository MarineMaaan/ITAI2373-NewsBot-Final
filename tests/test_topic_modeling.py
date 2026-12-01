"""Unit tests for LDA/NMF TopicModeler, topic evolution, clustering, and diversity."""

import pytest

from src.analysis.topic_modeler import TopicModeler
from src.utils.evaluation import evaluate_topic_diversity


SAMPLE_DOCS = [
    "bank market shares economy profit investor quarterly growth",
    "company revenue merger corporate stock market banking sector",
    "football goal stadium match league coach player victory",
    "tournament champion olympic athlete medal match football team",
    "software processor computer internet security network cloud data",
    "cybersecurity encryption chip mobile device hardware software engineering",
    "parliament government election minister law policy voters debate",
    "prime minister parliament legislation tax policy election campaign",
]


@pytest.mark.parametrize("method", ["lda", "nmf"])
def test_topic_modeler_fit_words_and_cluster(method):
    tm = TopicModeler(n_topics=4, method=method, seed=42)
    doc_topics = tm.fit_transform(SAMPLE_DOCS)
    assert doc_topics.shape == (len(SAMPLE_DOCS), 4)

    words = tm.get_topic_words(0, n_words=5)
    assert len(words) == 5

    article_topics = tm.get_article_topics("software cloud processor data security", top_k=2)
    assert len(article_topics) == 2

    clusters = tm.cluster_articles(n_clusters=3)
    assert len(clusters) == len(SAMPLE_DOCS)

    evo = tm.track_topic_evolution(n_bins=2)
    assert len(evo) == 2

    vis = tm.visualize_topics()
    assert len(vis["topics"]) == 4

    div = evaluate_topic_diversity(tm.get_all_topics(n_words=5), top_n=5)
    assert 0.0 < div <= 1.0


def test_topic_modeler_rejects_invalid_method():
    with pytest.raises(ValueError, match="Unsupported"):
        TopicModeler(method="invalid_algo")
