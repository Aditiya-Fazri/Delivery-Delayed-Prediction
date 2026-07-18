import pandas as pd
from sklearn.compose import ColumnTransformer 
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Kolom yang HARUS di-exclude karena baru diketahui SETELAH pengiriman selesai
# (data leakage kalau dipakai buat prediksi sebelum kirim)
LEAKAGE_COLS = [
    "delivery_status",
    "delivery_rating",
    "delivery_time_hours",
    "expected_time_hours",
]

TARGET_COL = "delayed"

CATEGORICAL_COLS = [
    "delivery_partner",
    "package_type",
    "vehicle_type",
    "delivery_mode",
    "region",
    "weather_condition",
    "distance_category",
]

NUMERIC_COLS = [
    "distance_km",
    "package_weight_kg",
]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    #Bikin fitur baru berdasarkan domain knowledge logistik: distance_category, kelompokkan jarak jadi dekat/sedang/jauh
    df = df.copy()
    df["distance_category"] = pd.cut(
        df["distance_km"],
        bins=[0, 100, 200, 300],
        labels=["DEKAT", "SEDANG", "JAUH"],
        include_lowest=True,
    ).astype(str)
    return df

def split_features_target(df: pd.DataFrame):
    # Pisahin fitur (X) dan target (y), buang kolom leakage + id
    df = add_engineered_features(df)
    y = (df[TARGET_COL] == "yes").astype(int)
    X = df[CATEGORICAL_COLS + NUMERIC_COLS].copy()
    return X, y


def build_preprocessor():
    # Bikin preprocessing pipeline: scaling numeric + one-hot encoding kategorikal.
    # Fit HANYA di data training, supaya bisa dipakai ulang buat data baru tanpa data leakage.
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ]
    )
    return preprocessor