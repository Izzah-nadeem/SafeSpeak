from pathlib import Path
import streamlit as st
import joblib
from gensim.models import Word2Vec
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from huggingface_hub import snapshot_download
from config import HF_REPO_ID, DATASETS

@st.cache_resource(show_spinner=False)
def get_repo_snapshot():
    # Public repositories need no token. For a private repo, add
    # HF_TOKEN to Streamlit secrets and pass token=st.secrets["HF_TOKEN"].
    token = None
    try:
        token = st.secrets.get("HF_TOKEN", None)
    except Exception:
        pass
    return Path(snapshot_download(repo_id=HF_REPO_ID, repo_type="model", token=token))

@st.cache_resource(show_spinner="Loading trained models…")
def load_bundle(dataset_name):
    spec = DATASETS[dataset_name]
    root = get_repo_snapshot() / spec["folder"]

    tfidf_vectorizer = joblib.load(root / spec["tfidf_vectorizer"])
    tfidf_classifier = joblib.load(root / spec["tfidf_model"])
    w2v = Word2Vec.load(str(root / spec["w2v_model"]))
    w2v_classifier = joblib.load(root / spec["w2v_classifier"])

    bert_path = root / spec["bert_folder"]
    tokenizer = AutoTokenizer.from_pretrained(str(bert_path))
    bert_model = AutoModelForSequenceClassification.from_pretrained(str(bert_path))

    encoder = None
    if dataset_name == "CAD":
        encoder = joblib.load(root / spec["label_encoder"])

    return {
        "tfidf_vectorizer": tfidf_vectorizer,
        "tfidf_classifier": tfidf_classifier,
        "w2v": w2v,
        "w2v_classifier": w2v_classifier,
        "tokenizer": tokenizer,
        "bert_model": bert_model,
        "label_encoder": encoder,
    }
