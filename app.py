import streamlit as st
import pandas as pd
from transformers import pipeline
from textblob import TextBlob
import plotly.express as px
from collections import Counter

# -----------------------------
# Page Config
# -----------------------------

st.set_page_config(
    page_title="NewsLens NLP Analyzer",
    layout="wide"
)

st.title("📰 NewsLens - News Analysis using NLP")
st.write("Analyze news articles using Hugging Face Transformers.")

# -----------------------------
# Load NER Model
# -----------------------------

@st.cache_resource
def load_model():
    return pipeline(
        "ner",
        model="dslim/bert-base-NER",
        aggregation_strategy="simple"
    )

ner = load_model()

# -----------------------------
# User Input
# -----------------------------

news_text = st.text_area(
    "Paste News Article",
    height=300
)

# -----------------------------
# Analysis
# -----------------------------

if st.button("Analyze News"):

    if news_text.strip() == "":
        st.warning("Please enter a news article.")
        st.stop()

    # -----------------------------
    # Named Entity Recognition
    # -----------------------------

    entities = ner(news_text)

    if len(entities) > 0:

        entity_df = pd.DataFrame({
            "Entity": [e["word"] for e in entities],
            "Label": [e["entity_group"] for e in entities],
            "Confidence": [round(e["score"], 3) for e in entities]
        })

        st.subheader("Named Entities")
        st.dataframe(entity_df, use_container_width=True)

        # Entity Distribution

        counts = Counter(entity_df["Label"])

        chart_df = pd.DataFrame({
            "Entity Type": list(counts.keys()),
            "Count": list(counts.values())
        })

        fig = px.bar(
            chart_df,
            x="Entity Type",
            y="Count",
            title="Entity Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

        # Top Entities

        top = entity_df["Entity"].value_counts().head(10)

        top_df = pd.DataFrame({
            "Entity": top.index,
            "Count": top.values
        })

        pie = px.pie(
            top_df,
            values="Count",
            names="Entity",
            title="Top Mentioned Entities"
        )

        st.plotly_chart(pie, use_container_width=True)

        csv = entity_df.to_csv(index=False)

        st.download_button(
            "Download Results",
            csv,
            "news_entities.csv",
            "text/csv"
        )

    else:
        st.info("No entities detected.")

    # -----------------------------
    # Sentiment
    # -----------------------------

    polarity = TextBlob(news_text).sentiment.polarity

    st.subheader("Sentiment")

    if polarity > 0:
        st.success(f"Positive ({polarity:.2f})")

    elif polarity < 0:
        st.error(f"Negative ({polarity:.2f})")

    else:
        st.info(f"Neutral ({polarity:.2f})")

    # -----------------------------
    # Category Detection
    # -----------------------------

    categories = {
        "Politics": [
            "government",
            "minister",
            "parliament",
            "election"
        ],
        "Sports": [
            "cricket",
            "football",
            "match",
            "tournament"
        ],
        "Technology": [
            "ai",
            "technology",
            "software",
            "startup"
        ],
        "Business": [
            "stock",
            "market",
            "investment",
            "revenue"
        ]
    }

    predicted = "General"

    text = news_text.lower()

    for category, keywords in categories.items():

        if any(word in text for word in keywords):
            predicted = category
            break

    st.subheader("Predicted Category")
    st.success(predicted)
