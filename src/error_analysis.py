from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from load_to_postgres import polacz
from train_baseline import wczytaj_dane

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
OUT_PREDYKCJE = Path("data/processed/predictions_cv.csv")
OUT_BLEDY = Path("data/processed/errors_embeddings.csv")


def predykcje_oof(model, x, y, cv):
    """Przewidziane klasy i pewnosc modelu; kazda rozmowa oceniona modelem, ktory jej nie widzial."""
    proba = cross_val_predict(model, x, y, cv=cv, method="predict_proba")
    klasy = np.array(sorted(y.unique()))
    return klasy[proba.argmax(axis=1)], proba.max(axis=1)


def main():
    df = wczytaj_dane()
    y = df["category"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    model_tfidf = make_pipeline(
        TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=1000),
    )
    model_emb = LogisticRegression(max_iter=2000)

    print("Liczenie embeddingow...")
    x_emb = SentenceTransformer(MODEL_NAME).encode(df["text"].tolist(), show_progress_bar=True)

    wyniki = []
    for nazwa, model, x in [("tfidf", model_tfidf, df["text"]), ("embeddings", model_emb, x_emb)]:
        pred, pewnosc = predykcje_oof(model, x, y, cv)
        wyniki.append(
            pd.DataFrame(
                {
                    "conversation_id": df["conversation_id"],
                    "model": nazwa,
                    "true_category": y,
                    "predicted_category": pred,
                    "confidence": pewnosc.round(3),
                    "correct": pred == y.to_numpy(),
                    "is_mixed": df["is_mixed"],
                }
            )
        )
    predykcje = pd.concat(wyniki, ignore_index=True)

    OUT_PREDYKCJE.parent.mkdir(parents=True, exist_ok=True)
    predykcje.to_csv(OUT_PREDYKCJE, sep=";", index=False, encoding="utf-8")

    engine = polacz()
    with engine.begin() as polaczenie:
        predykcje.to_sql("predictions", polaczenie, if_exists="replace", index=False)
    print("Zapisano tabele 'predictions' w Postgresie i plik", OUT_PREDYKCJE)

    # analiza bledow modelu z embeddingami
    emb = predykcje[predykcje["model"] == "embeddings"].merge(
        df[["conversation_id", "text"]], on="conversation_id"
    )
    bledy = emb[~emb["correct"]].sort_values("confidence", ascending=False)
    bledy.to_csv(OUT_BLEDY, sep=";", index=False, encoding="utf-8")

    print(f"\nEmbeddingi: bledow {len(bledy)} z {len(emb)} ({len(bledy) / len(emb):.1%})")
    print("\nNajczestsze pomylki (prawda -> predykcja):")
    pary = bledy.groupby(["true_category", "predicted_category"]).size().sort_values(ascending=False)
    print(pary.head(10).to_string())

    print("\nBledy wg typu rozmowy (odsetek bledow):")
    print((1 - emb.groupby("is_mixed")["correct"].mean()).round(3).to_string())

    print(f"\nZapisano liste bledow: {OUT_BLEDY} (posortowana od najpewniejszych pomylek)")


if __name__ == "__main__":
    main()