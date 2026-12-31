import streamlit as st
import pandas as pd
from config import APP_TITLE, HF_REPO_ID, DATASETS
from loaders import load_bundle
from predictor import predict_all
from metrics_ui import render_prediction_table, render_confidence_chart

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="S",
    layout="wide",
    initial_sidebar_state="expanded",
)

def inject_css():
    css = (Path(__file__).parent / "assets" / "style.css").read_text()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

from pathlib import Path
inject_css()

st.markdown(
    '<div class="topline"><span>SAFESPEAK / NLP RESEARCH SYSTEM</span>'
    '<span>MODEL STUDY · 2026</span></div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown('<div class="side-mark">S<span>/</span></div>', unsafe_allow_html=True)
    st.markdown("### SAFESPEAK")
    st.caption("A comparative language analysis tool")
    st.markdown("---")
    dataset_name = st.selectbox("DATASET", list(DATASETS.keys()))
    page = st.radio("WORKSPACE", ["Live analysis", "Model notes"], label_visibility="visible")
    st.markdown("---")
    st.markdown(
        '<div class="sidebar-note"><span class="eyebrow">REPOSITORY</span>'
        f'<p>{HF_REPO_ID}</p><span class="eyebrow">MODEL SET</span>'
        '<p>TF–IDF · Word2Vec · DistilBERT</p></div>',
        unsafe_allow_html=True,
    )
    st.caption("Research prototype. Outputs are model predictions, not definitive judgments.")

if page == "Live analysis":
    st.markdown('<div class="eyebrow">01 / LIVE ANALYSIS</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="hero-title">Read between<br/>the <em>words.</em></h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="dek">Compare three machine-learning approaches on the same text. '
        'Switch datasets to examine how each model interprets language.</p>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.45, 0.75], gap="large")
    with left:
        st.markdown('<div class="section-label">INPUT TEXT <span>01</span></div>', unsafe_allow_html=True)
        text = st.text_area(
            "Text to analyse",
            height=190,
            placeholder="Paste a comment or short piece of text here…",
            label_visibility="collapsed",
        )
        run = st.button("RUN COMPARISON  ↗", type="primary", use_container_width=True)
        st.caption("The same input is passed to TF–IDF, Word2Vec and DistilBERT.")
    with right:
        st.markdown('<div class="section-label">ACTIVE DATASET <span>02</span></div>', unsafe_allow_html=True)
        if dataset_name == "HateXplain":
            st.markdown(
                '<div class="dataset-panel"><div class="dataset-index">HX / 03</div>'
                '<h3>HateXplain</h3><p>Three-way classification of hateful, offensive and normal language.</p>'
                '<div class="class-list"><span>HATESPEECH</span><span>OFFENSIVE</span><span>NORMAL</span></div></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="dataset-panel"><div class="dataset-index">CAD / 06</div>'
                '<h3>Contextual Abuse Dataset</h3><p>Six-category classification of abuse-related language and context.</p>'
                '<div class="class-list"><span>NEUTRAL</span><span>IDENTITY</span><span>AFFILIATION</span><span>PERSON</span><span>COUNTER</span><span>SLUR</span></div></div>',
                unsafe_allow_html=True,
            )

    if run:
        if not text.strip():
            st.warning("Enter some text before running the comparison.")
        else:
            with st.spinner("Loading model set and analysing text…"):
                try:
                    bundle = load_bundle(dataset_name)
                    results = predict_all(text, dataset_name, bundle)
                except Exception as exc:
                    st.error(f"Could not run the models: {exc}")
                    st.info("Check that the Hugging Face repository contains the expected model folders and that the app dependencies are installed.")
                    st.stop()

            st.markdown("---")
            st.markdown('<div class="eyebrow">02 / RESULTS</div>', unsafe_allow_html=True)
            st.markdown('<h2 class="result-heading">Three models.<br/><em>One input.</em></h2>', unsafe_allow_html=True)

            predicted = [r["label"] for r in results.values()]
            agreement = len(set(predicted)) == 1
            a, b = st.columns([1, 1])
            with a:
                st.markdown(
                    f'<div class="result-banner"><span class="eyebrow">MODEL AGREEMENT</span>'
                    f'<strong>{"UNANIMOUS" if agreement else "DIVERGENT"}</strong>'
                    f'<p>{"All three models returned the same class." if agreement else "The models interpret this input differently. Review each prediction below."}</p></div>',
                    unsafe_allow_html=True,
                )
            with b:
                st.markdown(
                    f'<div class="result-banner result-banner-light"><span class="eyebrow">DATASET</span>'
                    f'<strong>{dataset_name.upper()}</strong><p>Three independently trained classifiers were evaluated.</p></div>',
                    unsafe_allow_html=True,
                )

            render_prediction_table(results)
            render_confidence_chart(results)

            with st.expander("View submitted text"):
                st.write(text)

elif page == "Model notes":
    st.markdown('<div class="eyebrow">03 / MODEL NOTES</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="hero-title">The methods<br/>behind the <em>labels.</em></h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="dek">SafeSpeak compares feature-based and transformer-based approaches '
        'across two datasets with different classification schemes.</p>',
        unsafe_allow_html=True,
    )
    cards = [
        ("01", "TF–IDF + Logistic Regression", "Represents text using weighted word and phrase frequencies. A linear classifier uses these features to predict a class."),
        ("02", "Word2Vec + Logistic Regression", "Maps words into dense vector representations. A document vector is formed from the available word embeddings and passed to a classifier."),
        ("03", "DistilBERT", "A transformer model fine-tuned for sequence classification. It uses contextual representations to make its prediction."),
    ]
    for n, title, body in cards:
        st.markdown(
            f'<div class="method-row"><span class="method-no">{n}</span>'
            f'<div><h3>{title}</h3><p>{body}</p></div></div>',
            unsafe_allow_html=True,
        )
    st.markdown("### Dataset label spaces")
    st.markdown("**HateXplain**")
    st.write("Hatespeech · Normal · Offensive")
    st.markdown("**CAD**")
    st.write("AffiliationDirectedAbuse · CounterSpeech · IdentityDirectedAbuse · Neutral · PersonDirectedAbuse · Slur")
    st.warning("SafeSpeak is an academic research prototype. Predictions can be wrong, especially for context-dependent language, sarcasm, reclaimed terms, and underrepresented classes.")
