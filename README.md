# SafeSpeak

A Streamlit research prototype comparing TF–IDF, Word2Vec and DistilBERT models on HateXplain and CAD.

## Model repository
The trained inference artifacts are downloaded at runtime from `izxvah/SafeSpeak` on Hugging Face. Do not add model weights, datasets, tokens, or private credentials to this GitHub repository.

## Run locally
Use Python 3.11.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

For a private Hugging Face model repository, create `.streamlit/secrets.toml`:

```toml
HF_TOKEN = "your_read_token"
```

Never commit this file. If the Hugging Face repository is public, no token is required.

## Deploy
1. Push this repository to GitHub.
2. In Streamlit Community Cloud, create an app from this repository.
3. Set the main file to `app.py`.
4. If the model repository is private, add `HF_TOKEN` under App settings → Secrets.

## Important
Predictions are research outputs, not definitive judgments about a person or text. Models may make mistakes, particularly with context-dependent language, sarcasm, reclaimed terms, and underrepresented classes.
