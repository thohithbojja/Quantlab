import sys
from pathlib import Path

# Add src folder to Python path
sys.path.insert(0, "src")

from quantlab.data_loader import DataLoader


def main():

    print("Downloading Apple historical data...")

    # Download one year of stock data
    df = DataLoader.fetch_data("AAPL", period="1y")

    # Display first five records
    print("\nFIRST FIVE RECORDS:")
    print(df.head())

    # Display last five records
    print("\nLAST FIVE RECORDS:")
    print(df.tail())

    # Display dataset information
    print("\nDATA INFORMATION:")
    df.info()

    print("\nTOTAL RECORDS:", len(df))

    # Create data folder if it doesn't exist
    Path("data").mkdir(exist_ok=True)

    # Save historical data
    DataLoader.save_data(df, "data/AAPL.csv")

    print("\nData saved successfully!")


if __name__ == "__main__":
    main()
