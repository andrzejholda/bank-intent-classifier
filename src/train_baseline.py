from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sqlalchemy import text

from load_to_postgres import polacz

OUT_FILE = Path("data/processed/predictions_baseline.csv")

SQL = """
SELECT c.conversation_id,
       c.category,
       c.is_mixed,
       STRING_AGG(m.content, ' ' ORDER BY m.msg_no)
           FILTER (WHERE m.role = 'klient') AS text
FROM conversations c
JOIN messages m USING (conversation_id)
GROUP BY c.conversation_id, c.category, c.is_mixed
"""


def wczytaj_dane():
    """Pobiera z bazy jeden wiersz na rozmowe: tekst wiadomosci klienta i etykiete."""
    engine = polacz()
    with engine.connect() as polaczenie:
        return pd.read_sql(text(SQL), polaczenie)


def main():
    df = wczytaj_dane()
    print(f"Rozmow: {len(df)}")

    train, test = train_test_split(
        df, test_size=0.2, stratify=df["category"], random_state=42
    )
    print(f"Zbior treningowy: {len(train)}, testowy: {len(test)}")

    model = make_pipeline(
        TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=1000),
    )
    model.fit(train["text"], train["category"])
    pred = model.predict(test["text"])

    print("\nRaport klasyfikacji:")
    print(classification_report(test["category"], pred, digits=3))

    etykiety = sorted(df["category"].unique())
    macierz = pd.DataFrame(
        confusion_matrix(test["category"], pred, labels=etykiety),
        index=etykiety,
        columns=etykiety,
    )
    pd.set_option("display.width", 250)
    print("Macierz pomylek (wiersze = prawda, kolumny = predykcja):")
    print(macierz)

    wyniki = test.assign(predicted=pred)
    wyniki["correct"] = wyniki["category"] == wyniki["predicted"]
    print("\nSkutecznosc dla rozmow mieszanych (True) i zwyklych (False):")
    print(wyniki.groupby("is_mixed")["correct"].mean().round(3))

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    wyniki.to_csv(OUT_FILE, sep=";", index=False, encoding="utf-8")
    print(f"\nZapisano predykcje: {OUT_FILE}")


if __name__ == "__main__":
    main()