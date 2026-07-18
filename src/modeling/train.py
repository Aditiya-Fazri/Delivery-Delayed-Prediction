import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from src.config import MODELS_DIR, FIGURES_DIR
from src.dataset import load_raw_data
from src.features import build_preprocessor, split_features_target, CATEGORICAL_COLS, NUMERIC_COLS

RANDOM_STATE = 42


def main():
    # ini bagian baseline  
    df = load_raw_data()
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    pipe = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    pipe.fit(X_train, y_train)

    # cek apakah model cuma "ngapalin" data training atau beneran belajar pola
    train_acc = pipe.score(X_train, y_train)
    print(f"Akurasi di data TRAINING: {train_acc:.4f}")

    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, y_pred, target_names=["Tidak Delayed", "Delayed"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODELS_DIR / "baseline_model.pkl")
    print(f"Model baseline tersimpan di {MODELS_DIR / 'baseline_model.pkl'}")


def main_tuned():
    # ini bagian lanjutan -- model random forest + hyperparameter tuning
    df = load_raw_data()
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    pipe = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", RandomForestClassifier(random_state=RANDOM_STATE)),
    ])

    # nyoba beberapa kombinasi parameter, dicari mana yang paling bagus
    param_grid = {
        "classifier__n_estimators": [200, 300],
        "classifier__max_depth": [8, 12, None],
    }

    # k-fold cross validation biar hasilnya ga cuma "kebetulan bagus"
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="roc_auc", n_jobs=-1)
    grid.fit(X_train, y_train)

    print("Params terbaik:", grid.best_params_)
    print("ROC-AUC pas cross validation:", grid.best_score_)

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, y_pred, target_names=["Tidak Delayed", "Delayed"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("ROC-AUC di data test:", roc_auc_score(y_test, y_proba))

    joblib.dump(best_model, MODELS_DIR / "tuned_model.pkl")
    print("Model tersimpan di", MODELS_DIR / "tuned_model.pkl")

    # abis model final ketemu, baru liat fitur mana yang paling berpengaruh
    plot_feature_importance(best_model)


def plot_feature_importance(model):
    # ambil preprocessor & random forest yang udah nempel di pipeline
    pre = model.named_steps["preprocessor"]
    clf = model.named_steps["classifier"]

    # nama fitur hasil encoding, numeric apa adanya, kategorikal jadi banyak kolom per kategori (misal weather_condition jadi 6 kolom)
    encoded_names = pre.get_feature_names_out()
    importances = clf.feature_importances_

    # kolom kategori kan udah dipecah jadi banyak kolom 0/1, digabung lagi biar balik jadi 9 kolom aja (per fitur asli)
    total_per_kolom = {}
    for name, imp in zip(encoded_names, importances):
        nama_bersih = name.split("__")[-1]
        kolom_asli = None
        for col in CATEGORICAL_COLS + NUMERIC_COLS:
            if nama_bersih.startswith(col):
                kolom_asli = col
                break
        if kolom_asli is None:
            kolom_asli = nama_bersih
        if kolom_asli not in total_per_kolom:
            total_per_kolom[kolom_asli] = 0
        total_per_kolom[kolom_asli] += imp

    imp_series = pd.Series(total_per_kolom).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    imp_series[::-1].plot(kind="barh", color="#48A8C4", ax=ax)
    ax.set_title("Feature Importance - Random Forest")
    ax.set_xlabel("Importance")
    plt.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / "feature_importance.png", dpi=150)
    plt.show()

    print("Ranking fitur dari yang paling penting:")
    print(imp_series.round(4))

main()
main_tuned()