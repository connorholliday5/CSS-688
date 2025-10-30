
import feedparser
import pandas as pd
from urllib.parse import quote_plus
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import pipeline
from pathlib import Path

# Collect Google News Headlines

def get_google_news(query: str, max_items: int = 15) -> list[str]:
    """Fetch headlines from Google News RSS for a given query."""
    q = quote_plus(query)  
    url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    feed = feedparser.parse(url)
    return [entry.title for entry in feed.entries[:max_items]]

# collect ~20 items combined
texts = get_google_news("LLM", 15) + get_google_news("Diffusion models", 15)
texts = texts[:20]  # ensure at least 20 total

print(f"Collected {len(texts)} headlines.")


# Classic Sentiment (VADER baseline)
analyzer = SentimentIntensityAnalyzer()
classic_scores = [analyzer.polarity_scores(t)["compound"] for t in texts]

#  Transformer Sentiment (DistilBERT)

llm_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

llm_scores = []
for t in texts:
    res = llm_pipeline(t[:512])[0] 
    score = res["score"] if res["label"] == "POSITIVE" else -res["score"]
    llm_scores.append(score)

# Export to Excel

output_path = Path(r"C:\Users\cwhol\OneDrive\Desktop\BU Projects\CSS 688\Week 2") \
              / "google_news_sentiment.xlsx"

df = pd.DataFrame({
    "Text": texts,
    "Classic Sentiment Score": classic_scores,
    "LLM Sentiment Score": llm_scores,
    "Theme": ""   # leave blank for manual theme keyword
})

output_file = "google_news_sentiment.xlsx"
df.to_excel(output_file, index=False)

print(f"✅ Sentiment analysis complete. Results saved to {output_file}")