import streamlit as st
import spacy
import pandas as pd
from collections import Counter
from textblob import TextBlob
import plotly.express as px

# Load model
nlp = spacy.load("en_core_web_sm")

st.set_page_config(
    page_title="NewsLens",
    layout="wide"
)

st.title("📰 NewsLens - News Analysis using NLP")

# User Input
news_text = st.text_area(
    "Paste News Article",
    height=300
)

if news_text:

    doc = nlp(news_text)

    # --------------------------
    # NER
    # --------------------------

    entities = []

    for ent in doc.ents:
        entities.append({
            "Entity": ent.text,
            "Label": ent.label_
        })

    entity_df = pd.DataFrame(entities)

    st.subheader("Named Entities")

    st.dataframe(
        entity_df,
        use_container_width=True
    )

    # --------------------------
    # Entity Counts
    # --------------------------

    entity_counts = Counter(
        entity_df["Label"]
    )

    count_df = pd.DataFrame({
        "Entity Type": entity_counts.keys(),
        "Count": entity_counts.values()
    })

    st.subheader("Entity Distribution")

    fig = px.bar(
        count_df,
        x="Entity Type",
        y="Count"
    )

    st.plotly_chart(fig)

    # --------------------------
    # Sentiment Analysis
    # --------------------------

    sentiment = TextBlob(
        news_text
    ).sentiment.polarity

    st.subheader("Sentiment Analysis")

    if sentiment > 0:
        st.success(
            f"Positive News ({sentiment:.2f})"
        )

    elif sentiment < 0:
        st.error(
            f"Negative News ({sentiment:.2f})"
        )

    else:
        st.info(
            f"Neutral News ({sentiment:.2f})"
        )

    # --------------------------
    # News Category Detection
    # --------------------------

    categories = {
        "Politics":[
            "government",
            "minister",
            "election",
            "parliament"
        ],

        "Sports":[
            "match",
            "cricket",
            "football",
            "tournament"
        ],

        "Technology":[
            "AI",
            "technology",
            "software",
            "startup"
        ],

        "Business":[
            "stock",
            "market",
            "revenue",
            "investment"
        ]
    }

    predicted = "General"

    for category, words in categories.items():

        if any(
            word.lower() in news_text.lower()
            for word in words
        ):
            predicted = category
            break

    st.subheader("Predicted Category")

    st.success(predicted)

    # --------------------------
    # Top Mentioned Entities
    # --------------------------

    if len(entity_df) > 0:

        top_entities = (
            entity_df["Entity"]
            .value_counts()
            .head(10)
        )

        top_df = pd.DataFrame({
            "Entity": top_entities.index,
            "Count": top_entities.values
        })

        st.subheader(
            "Top Mentioned Entities"
        )

        fig2 = px.pie(
            top_df,
            values="Count",
            names="Entity"
        )

        st.plotly_chart(fig2)

        # CSV Download
        csv = entity_df.to_csv(
            index=False
        )

        st.download_button(
            "Download NER Results",
            csv,
            file_name="news_entities.csv",
            mime="text/csv"
        )