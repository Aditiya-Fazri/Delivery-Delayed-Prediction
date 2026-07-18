import pandas as pd
from src.config import RAW_DATA_FILE


def load_raw_data():
    # baca csv mentah dari folder data
    df = pd.read_csv(RAW_DATA_FILE)
    return df


if __name__ == "__main__":
    df = load_raw_data()
    print(df.shape)
    print(df.head())