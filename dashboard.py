import streamlit as st
import pandas as pd
import re
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import nltk

nltk.download('vader_lexicon')

st.set_page_config(page_title="Data Dashboard", layout="wide")
st.title("🔥 Data to Dashboard — Pro VADER Insights")

sia = SentimentIntensityAnalyzer()

uploaded_file = st.file_uploader("Upload .txt or .csv", type=["txt", "csv"])
if not uploaded_file:
    st.stop()

if uploaded_file.name.endswith('.txt'):
    data = uploaded_file.read().decode().splitlines()
    df = pd.DataFrame(data, columns=["raw"])
    df['channel'] = df['raw'].str.extract(r'\[(.*?)\]')
    df['text'] = df['raw'].str.replace(r'\[.*?\]', '', regex=True).str.strip()
elif uploaded_file.name.endswith('.csv'):
    df = pd.read_csv(uploaded_file)
else:
    st.error("Unsupported file")
    st.stop()

df = df.dropna(subset=['text'])
df['compound'] = df['text'].apply(lambda x: sia.polarity_scores(x)['compound'])
df['label'] = df['compound'].apply(lambda x: "POSITIVE" if x > 0.1 else "NEGATIVE" if x < -0.1 else "NEUTRAL")

# Stats
col1, col2, col3 = st.columns(3)
col1.metric("Messages", len(df))
col2.metric("Avg Compound", f"{df['compound'].mean():.2f}")
col3.metric("Top Channel", df['channel'].mode()[0] if not df['channel'].mode().empty else "N/A")

# Word Cloud
text = " ".join(df['text'])
if text.strip():
    wc = WordCloud(width=1200, height=600, background_color='black', colormap='viridis').generate(text)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis("off")
    st.pyplot(fig)

# Sentiment Trend
fig2, ax2 = plt.subplots(figsize=(12, 4))
ax2.plot(df.index, df['compound'], color='cyan', linewidth=2)
ax2.set_title("Sentiment Trend (VADER NLP)")
ax2.set_xlabel("Message #")
ax2.set_ylabel("Compound Score (-1 to +1)")
st.pyplot(fig2)

# Breakdown
st.subheader("📊 Sentiment Breakdown")
st.bar_chart(df['label'].value_counts())

# Top Keywords
st.subheader("🔥 Top Keywords")
words = " ".join(df['text']).lower()
words = re.sub(r'\b(\w{1,3})\b', '', words)
word_freq = pd.Series(words.split()).value_counts().head(10)
st.bar_chart(word_freq)

# Table
st.dataframe(df[['channel', 'text', 'label', 'compound']], use_container_width=True)

# Export
csv = df.to_csv(index=False).encode()
st.download_button("📥 Export CSV", csv, "vader_insights.csv", "text/csv")
st.success("VADER ready")