import re

URL_RE = re.compile(r"https?://\S+|www\.\S+")
WS_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"\b\w+\b")

def clean_hatexplain(text):
    text = URL_RE.sub(" <URL> ", str(text))
    return WS_RE.sub(" ", text).strip()

def clean_cad(text):
    return WS_RE.sub(" ", str(text)).strip()

def word_tokens(text, dataset_name):
    if dataset_name == "CAD":
        return WORD_RE.findall(str(text).lower())
    return str(text).split()

def clean_for_distilbert(text, dataset_name):
    if dataset_name == "HateXplain":
        return clean_hatexplain(text)
    return clean_cad(text)
