
'''
import finnhub

API_KEY = "d9ehfupr01qq0pmgbeq0d9ehfupr01qq0pmgbeqg"

client = finnhub.Client(api_key=API_KEY)

news = client.general_news("general")

print(f"Number of articles: {len(news)}")

print(news[:3])'''


from pathlib import Path
import finnhub
import pandas as pd

# -----------------------------
# API Configuration
# -----------------------------
API_KEY = "d9ehfupr01qq0pmgbeq0d9ehfupr01qq0pmgbeqg"

client = finnhub.Client(api_key=API_KEY)

# -----------------------------
# Download News
# -----------------------------
print("Downloading news...")

news = client.general_news("general")

print(f"Number of articles: {len(news)}")

# -----------------------------
# Convert to DataFrame
# -----------------------------
df = pd.DataFrame(news)

print("\nPreview:")
print(df.head())

# -----------------------------
# Save to CSV
# -----------------------------
project_root = Path(__file__).resolve().parent.parent

raw_dir = project_root / "data" / "raw"
raw_dir.mkdir(parents=True, exist_ok=True)

csv_path = raw_dir / "news.csv"

df.to_csv(csv_path, index=False)

print(f"\nNews saved successfully to:\n{csv_path}")