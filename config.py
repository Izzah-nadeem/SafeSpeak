APP_TITLE = "SafeSpeak"
HF_REPO_ID = "izxvah/SafeSpeak"

DATASETS = {
    "HateXplain": {
        "folder": "hatexplain",
        "tfidf_model": "tfidf_classifier.pkl",
        "tfidf_vectorizer": "tfidf_vectorizer.pkl",
        "w2v_model": "word2vec.model",
        "w2v_classifier": "word2vec_classifier.pkl",
        "bert_folder": "distilbert",
        "labels": {0: "Hatespeech", 1: "Normal", 2: "Offensive"},
    },
    "CAD": {
        "folder": "cad",
        "tfidf_model": "cad_tfidf_classifier.joblib",
        "tfidf_vectorizer": "cad_tfidf_vectorizer.joblib",
        "w2v_model": "cad_word2vec.model",
        "w2v_classifier": "cad_word2vec_classifier.joblib",
        "bert_folder": "distilbert",
        "label_encoder": "cad_label_encoder.joblib",
        "labels": {
            0: "AffiliationDirectedAbuse",
            1: "CounterSpeech",
            2: "IdentityDirectedAbuse",
            3: "Neutral",
            4: "PersonDirectedAbuse",
            5: "Slur",
        },
    },
}
