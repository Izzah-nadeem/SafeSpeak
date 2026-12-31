import pandas as pd
import streamlit as st

def render_prediction_table(results):
    rows = []
    for model, result in results.items():
        rows.append({
            "MODEL": model,
            "PREDICTED CLASS": result["label"],
            "CONFIDENCE": f'{result["confidence"]:.1%}',
        })
    st.markdown('<div class="section-label">PREDICTION SUMMARY <span>03</span></div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

def render_confidence_chart(results):
    st.markdown('<div class="section-label">CLASS PROBABILITIES <span>04</span></div>', unsafe_allow_html=True)
    rows = []
    for model, result in results.items():
        for label, probability in result["probabilities"].items():
            rows.append({"Model": model, "Class": label, "Probability": probability})
    df = pd.DataFrame(rows)
    if not df.empty:
        pivot = df.pivot(index="Class", columns="Model", values="Probability").fillna(0)
        st.bar_chart(pivot, use_container_width=True)
        st.caption("Probabilities are model outputs; they are not necessarily calibrated or directly comparable across architectures.")
