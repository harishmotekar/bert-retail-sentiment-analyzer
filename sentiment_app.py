import streamlit as st
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import plotly.express as px

# ---------------------------
# Load fine-tuned model
# ---------------------------
@st.cache_resource
def load_model():
    model_path = r"C:\Users\haris\End_to_end_project\BERT_sentiment\retail_sentiment_distilbert"  # replace with your folder name
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

label_map = {0: "Negative", 1: "Neutral", 2: "Positive"}

st.title("🛍 Retail Feedback Sentiment Analyzer")
st.markdown("Upload an Excel file with a column `feedback_text` to predict sentiments.")

# ---------------------------
# Upload Excel
# ---------------------------
uploaded_file = st.file_uploader("Choose an Excel file", type=["xlsx", "xls"])

if uploaded_file:
    df = pd.read_excel(uploaded_file)

    if 'feedback_text' not in df.columns:
        st.error("Excel file must contain a column named 'feedback_text'.")
    else:
        st.write("Preview of Uploaded Data:")
        st.dataframe(df.head())

        # ---------------------------
        # Predict Sentiments
        # ---------------------------
        sentiments = []

        for feedback in df['feedback_text']:
            inputs = tokenizer(
                str(feedback),
                return_tensors='pt',
                truncation=True,
                padding=True,
                max_length=128
            )
            with torch.no_grad():
                outputs = model(**inputs)
            pred = torch.argmax(outputs.logits, dim=1).item()
            sentiments.append(label_map[pred])

        df['predicted_sentiment'] = sentiments

        st.write("Predicted Sentiments:")
        st.dataframe(df)

        # ---------------------------
        # Plot Bar Chart
        # ---------------------------
        sentiment_counts = df['predicted_sentiment'].value_counts().reset_index()
        sentiment_counts.columns = ['Sentiment', 'Count']

        fig = px.bar(
            sentiment_counts,
            x='Sentiment',
            y='Count',
            color='Sentiment',
            color_discrete_map={'Positive':'green','Neutral':'blue','Negative':'red'},
            title="Sentiment Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)
