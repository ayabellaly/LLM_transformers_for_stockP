import os
import yfinance as yf


class StockDataCollector:

    def __init__(self,
                 ticker,
                 start_date,
                 end_date):

        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date

    def download(self):

        print(f"Downloading {self.ticker}...")

        df = yf.download(
            self.ticker,
            start=self.start_date,
            end=self.end_date,
            interval="1d",
            auto_adjust=True,
            progress=False
        )

        from pathlib import Path

# Project root (one level above src)
        PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Create data/raw if it doesn't exist
        DATA_DIR = PROJECT_ROOT / "data" / "raw"
        DATA_DIR.mkdir(parents=True, exist_ok=True)

        output_path = DATA_DIR / f"{self.ticker}.csv"

        df.to_csv(output_path)

        print(f"Saved to: {output_path}")

        df.to_csv(output_path)

        print(df.head())

        print(f"\nSaved to {output_path}")

        return df


if __name__ == "__main__":

    collector = StockDataCollector(
        ticker="AAPL",
        start_date="2018-01-01",
        end_date="2025-01-01"
    )

    collector.download()