import os
import pandas as pd

from processor.stock_data_processor import StockDataProcessor
from runner.backtest_runner import BacktestRunner

if __name__ == '__main__':
    # Configuration
    STOCK_TICKER = 'TSLA'
    START_DATE = '2022-03-21'
    END_DATE = '2025-12-31'
    SENTIMENT_DATA_PATH = 'data/stock_sentiment_data.csv'

    # Create output directory
    os.makedirs('output', exist_ok=True)

    # Initialize the StockDataProcessor
    processor = StockDataProcessor(STOCK_TICKER, START_DATE, END_DATE, SENTIMENT_DATA_PATH)

    # Download stock data (not strictly needed later, but kept for clarity)
    stock_data = processor.download_stock_data()

    # Preprocess sentiment data and get merged DataFrame
    merged_df = processor.preprocess_sentiment_data()

    # Save merged data for backtesting
    merged_df.to_csv('data/merged_df.csv')

    # Run backtest
    BacktestRunner.run_backtest('data/merged_df.csv', STOCK_TICKER, START_DATE, END_DATE)
