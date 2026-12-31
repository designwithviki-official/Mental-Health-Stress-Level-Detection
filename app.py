import re
import numpy as np
import pandas as pd
import streamlit as st
from imblearn.over_sampling import SMOTE
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

# Page Setup
st.set_page_config(
    page_title="MindCheck — Stress Level Detector",
    page_icon="🧠",
    layout="wide",
)

EXCEL_FILE = "Stress_Dataset_20000_Imbalanced_2.xlsx"
SHEET_NAME = "Dataset"


@st.cache_resource(show_spinner="Training ML model from Excel dataset... (only runs once)")
def train_model_from_excel():
    # 1. Load Excel file
    df = pd.read_excel(EXCEL_FILE, sheet_name=SHEET_NAME)
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)

    # 2. 80/20 Stratified Split
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.20, stratify=df["label"], random_state=42
    )

    # 3. TF-IDF Vectorization
    vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_test_tfidf = vectorizer.transform(X_test_text)

    # 4. SMOTE Balancing (Train set only)
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_tfidf, y_train)

    # 5. Logistic Regression Training
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_bal, y_train_bal)

    # 6. Evaluation Metrics
    y_pred = model.predict(X_test_tfidf)
    metrics = {
        "total_clean": len(df),
        "test_samples": len(y_test),
        "accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
        "f1_normal": round(f1_score(y_test, y_pred, pos_label=0), 2),
        "f1_stress": round(f1_score(y_test, y_pred, pos_label=1), 2),
        "cm": confusion_matrix(y_test, y_pred),
        "train_before_0": int((y_train == 0).sum()),
        "train_before_1": int((y_train == 1).sum()),
        "train_after_0": int((y_train_bal == 0).sum()),
        "train_after_1": int((y_train_bal == 1).sum()),
    }
    return model, vectorizer, metrics


# Train & Cache Model
model, vectorizer, metrics = train_model_from_excel()

# Custom UI Styling
st.markdown(
    """
    <style>
        .badge-stress {
            display: inline-block;
            background: #ffedd5;
            color: #9a3412;
            border: 1px solid #fdba74;
            padding: 8px 14px;
            border-radius: 8px;
            font-weight: 600;
            margin-bottom: 10px;
        }
        .badge-normal {
            display: inline-block;
            background: #dcfce7;
            color: #166534;
            border: 1px solid #86efac;
            padding: 8px 14px;
            border-radius: 8px;
            font-weight: 600;
            margin-bottom: 10px;
        }
        .chip {
            display: inline-block;
            background: #f1f5f9;
            color: #334155;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.85rem;
            margin: 2px 4px 2px 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header
h_left, h_right = st.columns([2, 3])
with h_left:
    st.markdown("### 🧠 MindCheck")
    st.caption("Mental Health & Stress Level Detector")
with h_right:
    st.markdown(
        "<div style='text-align:right; color:#475569; font-size:0.9rem; padding-top:10px;'>"
        "SMIU — Data Structure Theory | <b>Muhammad Yousuf (BSE-25F-046)</b> | BSSE-3A (Morning)"
        "</div>",
        unsafe_allow_html=True,
    )

st.divider()

if "input_text" not in st.session_state:
    st.session_state.input_text = (
        "I cannot sleep properly, exams are coming next week and I feel "
        "completely overwhelmed and anxious."
    )

# Tabs
tab_analyzer, tab_metrics, tab_overview = st.tabs(
    ["Real-Time Analyzer", "Model Metrics", "Project Overview"]
)

with tab_analyzer:
    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        st.markdown("#### Stress Level Analysis (TF-IDF + SMOTE + Logistic Regression)")
        st.caption("Enter your thoughts, daily feelings, or journal entries in English below.")

        txt = st.text_area(
            "Input Text",
            height=170,
            key="input_text",
            label_visibility="collapsed",
        )

        words = re.findall(r"[A-Za-z']+", txt)
        st.caption(f"Word Count: {len(words)} words | Note: Best accuracy on English text.")

        b1, b2 = st.columns([2, 1])
        with b1:
            st.button("🔍 Analyze Stress Level", type="primary", use_container_width=True)
        with b2:
            if st.button("Clear", use_container_width=True):
                st.session_state.input_text = ""
                st.rerun()

        st.markdown("**Quick Test Examples**")
        e1, e2, e3 = st.columns(3)
        with e1:
            if st.button("Ex 1: Exam Stress", use_container_width=True):
                st.session_state.input_text = (
                    "I cannot sleep properly, exams are coming next week and I feel "
                    "completely overwhelmed and anxious."
                )
                st.rerun()
        with e2:
            if st.button("Ex 2: Relaxed Day", use_container_width=True):
                st.session_state.input_text = (
                    "Today was a peaceful, relaxed day. I finished my tasks early "
                    "and spent good time with friends."
                )
                st.rerun()
        with e3:
            if st.button("Ex 3: Exhausted", use_container_width=True):
                st.session_state.input_text = (
                    "Too many deadlines and long hours, I feel completely exhausted "
                    "and mentally drained."
                )
                st.rerun()

    with col_right:
        st.markdown("#### Real-Time Prediction Output")

        if not txt.strip():
            st.info("Please enter some English text on the left to see the stress analysis.")
        else:
            X_vec = vectorizer.transform([txt])
            probs = model.predict_proba(X_vec)[0]
            normal_pct = float(probs[0] * 100)
            stress_pct = float(probs[1] * 100)
            is_stress = probs[1] >= 0.5

            if is_stress:
                st.markdown(
                    '<div class="badge-stress">⚠️ Stress / Distress Detected (Class 1)</div>',
                    unsafe_allow_html=True,
                )
                st.write("The model detected prominent stress and anxiety indicators in the text.")
            else:
                st.markdown(
                    '<div class="badge-normal">✅ Normal Emotional State (Class 0)</div>',
                    unsafe_allow_html=True,
                )
                st.write("The text primarily reflects a normal / healthy emotional state.")

            st.markdown("**Confidence Meter**")
            s_level = "High" if stress_pct >= 75 else ("Moderate" if stress_pct >= 50 else "Low")
            n_level = "High" if normal_pct >= 75 else ("Moderate" if normal_pct >= 50 else "Low")

            st.write(f"Stress Indicators (Class 1): **{stress_pct:.2f}%** — *{s_level}*")
            st.progress(min(max(float(probs[1]), 0.0), 1.0))

            st.write(f"Normal State (Class 0): **{normal_pct:.2f}%** — *{n_level}*")
            st.progress(min(max(float(probs[0]), 0.0), 1.0))

            # Matched TF-IDF Vocabulary Chips
            feature_names = np.array(vectorizer.get_feature_names_out())
            row = X_vec.toarray()[0]
            nonzero_idx = np.where(row > 0)[0]
            top_idx = nonzero_idx[np.argsort(row[nonzero_idx])[::-1][:8]]
            matched_tokens = feature_names[top_idx].tolist()

            st.markdown("**Vocabulary & Key Indicators**")
            if matched_tokens:
                chips_html = "".join(f'<span class="chip">{tok}</span>' for tok in matched_tokens)
                st.markdown(chips_html, unsafe_allow_html=True)
            else:
                st.caption("No known English training tokens matched this input.")

            st.markdown("---")
            m1, m2, m3 = st.columns(3)
            m1.metric("Model Accuracy", f"{metrics['accuracy']}%")
            m2.metric("Clean Records", f"{metrics['total_clean']:,}")
            m3.metric("Technique", "SMOTE + LR")

with tab_metrics:
    st.markdown(f"#### Test Set Evaluation ({metrics['test_samples']:,} Samples)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{metrics['accuracy']}%")
    c2.metric("Normal (Class 0) F1", f"{metrics['f1_normal']}")
    c3.metric("Stress (Class 1) F1", f"{metrics['f1_stress']}")

    cm = metrics["cm"]
    st.markdown("**Confusion Matrix**")
    st.table(
        {
            "Actual \\ Predicted": ["Normal (Class 0)", "Stress (Class 1)"],
            "Predicted Normal (0)": [int(cm[0][0]), int(cm[1][0])],
            "Predicted Stress (1)": [int(cm[0][1]), int(cm[1][1])],
        }
    )

    st.markdown("**SMOTE Class Balancing (Training Set)**")
    st.table(
        {
            "Class": ["Normal (0)", "Stress (1)"],
            "Before SMOTE": [metrics["train_before_0"], metrics["train_before_1"]],
            "After SMOTE": [metrics["train_after_0"], metrics["train_after_1"]],
        }
    )

with tab_overview:
    st.markdown("#### Data Structure & ML Pipeline")
    st.write(
        "- **Hash Table / Dictionary (`vocabulary_`):** Maps top 5,000 unique words to indices for O(1) lookup.\n"
        "- **CSR Sparse Matrix:** Stores TF-IDF vectors compactly by keeping only non-zero values.\n"
        "- **SMOTE Balancing:** Balances the training set without losing majority class records.\n"
        "- **Logistic Regression:** Uses `predict_proba()` to generate real-time confidence percentages."
    )
