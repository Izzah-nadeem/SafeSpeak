```python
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

        if isinstance(value, str) and not value.isdigit():
            return value

        try:
            return str(encoder.inverse_transform([int(value)])[0])
        except Exception:
            return str(value)

    if isinstance(value, str) and not value.isdigit():
        return value

    return DATASETS[dataset_name]["labels"].get(
        int(value), str(value)
    )


def _mean_vector(text, w2v, dataset_name):
    tokens = word_tokens(text, dataset_name)

    vectors = [
        w2v.wv[t]
        for t in tokens
        if t in w2v.wv
    ]

    if not vectors:
        return np.zeros(
            (1, w2v.vector_size),
            dtype=np.float32
        )

    return np.mean(vectors, axis=0).reshape(
        1, -1
    ).astype(np.float32)


def _probabilities(classifier, vector, dataset_name, bundle):
    if hasattr(classifier, "predict_proba"):
        raw = classifier.predict_proba(vector)[0]
        classes = classifier.classes_

        output = {}

        for cls, prob in zip(classes, raw):
            output[_label(cls, dataset_name, bundle)] = float(prob)

        return output

    pred = classifier.predict(vector)[0]

    return {
        _label(pred, dataset_name, bundle): 1.0
    }


def predict_all(text, dataset_name, bundle):

    # Step 1: Clean text
    if dataset_name == "HateXplain":
        tfidf_text = clean_hatexplain(text)
    else:
        tfidf_text = clean_cad(text)

    # Step 2: TF-IDF
    tfidf_vector = bundle["tfidf_vectorizer"].transform(
        [tfidf_text]
    )

    # Step 3: Word2Vec
    w2v_vector = _mean_vector(
        text,
        bundle["w2v"],
        dataset_name
    )

    # Step 4: DistilBERT preprocessing
    bert_text = clean_for_distilbert(
        text,
        dataset_name
    )

    # Step 5: Tokenization
    encoded = bundle["tokenizer"](
        bert_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    )

    # Step 6: DistilBERT prediction
    model = bundle["bert_model"]
    model.eval()

    encoded.pop("token_type_ids", None)

    with torch.no_grad():
        logits = model(**encoded).logits

        probs = torch.softmax(
            logits,
            dim=-1
        )[0].cpu().numpy()

    labels = DATASETS[dataset_name]["labels"]

    bert_probs = {
        labels[i]: float(p)
        for i, p in enumerate(probs)
    }

    # Step 7: Predictions from all three models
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

        "DistilBERT": bert_probs,
    }

    # Step 8: Final predictions
    final = {}

    for model_name, probability_map in results.items():

        label = max(
            probability_map,
            key=probability_map.get
        )

        final[model_name] = {
            "label": label,
            "confidence": probability_map[label],
            "probabilities": probability_map,
        }

    return final
```
