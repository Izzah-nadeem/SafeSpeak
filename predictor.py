import numpy as np
import torch

from preprocess import (
    clean_hatexplain,
    clean_cad,
    word_tokens,
    clean_for_distilbert
)
from config import DATASETS


def _label(value, dataset_name, bundle):

    if dataset_name == "CAD":
        encoder = bundle["label_encoder"]

        if isinstance(value, (int, np.integer)):
            try:
                return str(
                    encoder.inverse_transform([int(value)])[0]
                )
            except (ValueError, TypeError, IndexError):
                return str(value)

        return str(value)

    labels = DATASETS[dataset_name]["labels"]

    try:
        return labels.get(int(value), str(value))
    except (ValueError, TypeError):
        return str(value)


def _mean_vector(text, w2v, dataset_name):

    tokens = word_tokens(text, dataset_name)

    vectors = [
        w2v.wv[token]
        for token in tokens
        if token in w2v.wv
    ]

    if not vectors:
        return np.zeros(
            (1, w2v.vector_size),
            dtype=np.float32
        )

    return np.mean(
        vectors,
        axis=0
    ).reshape(1, -1).astype(np.float32)


def _probabilities(classifier, vector, dataset_name, bundle):

    if hasattr(classifier, "predict_proba"):

        raw = classifier.predict_proba(vector)[0]
        classes = classifier.classes_

        output = {}

        for cls, prob in zip(classes, raw):
            label = _label(cls, dataset_name, bundle)
            output[label] = float(prob)

        return output

    prediction = classifier.predict(vector)[0]

    label = _label(
        prediction,
        dataset_name,
        bundle
    )

    return {label: 1.0}


def predict_all(text, dataset_name, bundle):

    # 1. Clean text for TF-IDF
    if dataset_name == "HateXplain":
        tfidf_text = clean_hatexplain(text)
    else:
        tfidf_text = clean_cad(text)

    # 2. TF-IDF prediction input
    tfidf_vector = bundle["tfidf_vectorizer"].transform(
        [tfidf_text]
    )

    # 3. Word2Vec prediction input
    w2v_vector = _mean_vector(
        text,
        bundle["w2v"],
        dataset_name
    )

    # 4. Prepare DistilBERT text
    bert_text = clean_for_distilbert(
        text,
        dataset_name
    )

    # 5. Tokenize text
    encoded = bundle["tokenizer"](
        bert_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    # 6. DistilBERT prediction
    model = bundle["bert_model"]
    model.eval()

    # Remove unsupported tokenizer input
    encoded.pop("token_type_ids", None)

    with torch.no_grad():
        outputs = model(**encoded)
        logits = outputs.logits

        probs = torch.softmax(
            logits,
            dim=-1
        )[0].cpu().numpy()

    labels = DATASETS[dataset_name]["labels"]

    bert_probs = {
        labels[i]: float(prob)
        for i, prob in enumerate(probs)
    }

    # 7. Get predictions from all three models
    results = {
        "TF–IDF": _probabilities(
            bundle["tfidf_classifier"],
            tfidf_vector,
            dataset_name,
            bundle
        ),

        "Word2Vec": _probabilities(
            bundle["w2v_classifier"],
            w2v_vector,
            dataset_name,
            bundle
        ),

        "DistilBERT": bert_probs
    }

    # 8. Select highest probability for each model
    final = {}

    for model_name, probability_map in results.items():

        predicted_label = max(
            probability_map,
            key=probability_map.get
        )

        final[model_name] = {
            "label": predicted_label,
            "confidence": probability_map[predicted_label],
            "probabilities": probability_map
        }

    return final
