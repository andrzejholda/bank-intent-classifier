from pathlib import Path

import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from train_baseline import wczytaj_dane

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
OUT_FILE = Path("data/processed/predictions_embeddings.csv")


def main():
    df = wczytaj_dane()
    print(f"Rozmow: {len(df)}")

    # ten sam podzial co w modelu bazowym, zeby porownanie bylo uczciwe
    train, test = train_test_split(
        df, test_size=0.2, stratify=df["category"], random_state=42
    )

    print(f"Ladowanie modelu {MODEL_NAME} (za pierwszym razem pobiera ok. 0,5 GB)...")
    encoder = SentenceTransformer(MODEL_NAME)
    x_train = encoder.encode(train["text"].tolist(), show_progress_bar=True)
    x_test = encoder.encode(test["text"].tolist(), show_progress_bar=True)

    klasyfikator = LogisticRegression(max_iter=2000)
    klasyfikator.fit(x_train, train["category"])
    pred = klasyfikator.predict(x_test)

    print("\nRaport klasyfikacji:")
    print(classification_report(test["category"], pred, digits=3))

    etykiety = sorted(df["category"].unique())
    macierz = pd.DataFrame(
        confusion_matrix(test["category"], pred, labels=etykiety),
        index=etykiety,
        columns=etykiety,
    )
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    print("Macierz pomylek (wiersze = prawda, kolumny = predykcja):")
    print(macierz)

    wyniki = test.assign(predicted=pred)
    wyniki["correct"] = wyniki["category"] == wyniki["predicted"]
    print("\nSkutecznosc dla rozmow mieszanych (True) i zwyklych (False):")
    print(wyniki.groupby("is_mixed")["correct"].mean().round(3))

    wyniki.to_csv(OUT_FILE, sep=";", index=False, encoding="utf-8")
    print(f"\nZapisano predykcje: {OUT_FILE}")


if __name__ == "__main__":
    main()