"""
Social Media Sentiment Analyzer
HCL Python Hackathon 2026 - Pavani Tonape
"""
import streamlit as st
import pandas as pd
import re
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import plotly.express as px

st.set_page_config(page_title="Sentiment Analyzer", layout="wide")

st.title(" Social Media Sentiment Analyzer")
st.markdown("**HCL Python Hackathon** - Analyze customer opinions from social media")

# Sidebar
st.sidebar.header("📋 Requirements Met")
st.sidebar.markdown("""
- ✅ **Collect tweets** (CSV upload)
- ✅ **Text preprocessing** (stopwords, punctuation)
- ✅ **NLP sentiment** (VADER)
- ✅ **Classification** (Pos/Neg/Neutral)
- ✅ **Percentages** (Dashboard)
""")


# Setup VADER
@st.cache_resource
def load_vader():
    return SentimentIntensityAnalyzer()


sid = load_vader()

# File upload
uploaded_file = st.file_uploader("📁 Upload Kaggle CSV", type="csv")

if uploaded_file is None:
    st.info("👆 Upload Twitter_Data.csv from Kaggle")
    st.stop()

# Load data
df = pd.read_csv(uploaded_file)
st.success(f"✅ Loaded **{len(df):,} posts**")

# Auto-detect text column
text_candidates = ['text', 'Text', 'clean_text', 'tweet', 'content']
text_col = next((col for col in df.columns if any(c.lower() in col.lower() for c in text_candidates)), None)

if text_col is None:
    text_col = df.select_dtypes(include=['object']).columns[0]

if text_col != 'text':
    df.rename(columns={text_col: 'text'}, inplace=True)

df = df[['text']].dropna().reset_index(drop=True)


# Preprocessing
def preprocess(text):
    text = str(text).lower()
    tokens = re.findall(r'\b[a-z]{3,}\b', text)
    stopwords = {'the', 'be', 'to', 'of', 'and', 'a', 'in', 'that', 'have', 'i',
                 'it', 'for', 'not', 'on', 'with', 'he', 'as', 'you', 'do', 'at'}
    cleaned = [w for w in tokens if w not in stopwords]
    return ' '.join(cleaned)

# Sentiment analysis
def classify_sentiment(text):
    scores = sid.polarity_scores(text)
    compound = scores['compound']
    if compound >= 0.05:
        return '🟢 Positive'
    elif compound <= -0.05:
        return '🔴 Negative'
    return '🟡 Neutral'


if st.button("🚀 ANALYZE SENTIMENTS", type="primary"):
    with st.spinner("Processing..."):
        df['cleaned'] = df['text'].apply(preprocess)
        df['sentiment'] = df['cleaned'].apply(classify_sentiment)

    # Results
    col1, col2, col3 = st.columns(3)
    counts = df['sentiment'].value_counts()
    total = len(df)
    percs = counts / total * 100


    col1.metric("🟢 Positive", f"{percs.get('🟢 Positive', 0):.1f}%")
    col2.metric("🔴 Negative", f"{percs.get('🔴 Negative', 0):.1f}%")
    col3.metric("🟡 Neutral", f"{percs.get('🟡 Neutral', 0):.1f}%")

    # Charts
    pie_df = pd.DataFrame({'sentiment': counts.index, 'count': counts.values})
    fig = px.pie(pie_df, values='count', names='sentiment')
    st.plotly_chart(fig)

    # Table
    st.subheader("📋 Sample Results")
    st.dataframe(df[['text', 'cleaned', 'sentiment']].head(20))

    # Download
    csv = df.to_csv(index=False).encode('utf-8')
st.markdown("---")

