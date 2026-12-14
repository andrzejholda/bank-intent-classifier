import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import make_pipeline

from train_baseline import wczytaj_dane

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


def main():
    df = wczytaj_dane()
    y = df["category"]

    model_tfidf = make_pipeline(
        TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=1000),
    )
    model_emb = LogisticRegression(max_iter=2000)

    print("Liczenie embeddingow dla wszystkich rozmow...")
    encoder = SentenceTransformer(MODEL_NAME)
    x_emb = encoder.encode(df["text"].tolist(), show_progress_bar=True)

    # 5 czesci x 3 powtorzenia = 15 ocen; ten sam cv daje identyczne podzialy obu modelom
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    scoring = ["accuracy", "f1_macro"]
    wyn_tfidf = cross_validate(model_tfidf, df["text"], y, cv=cv, scoring=scoring)
    wyn_emb = cross_validate(model_emb, x_emb, y, cv=cv, scoring=scoring)

    print("\nWalidacja krzyzowa (srednia +/- odchylenie z 15 ocen):")
    for nazwa, wyniki in [("TF-IDF", wyn_tfidf), ("Embeddingi", wyn_emb)]:
        acc = wyniki["test_accuracy"]
        f1 = wyniki["test_f1_macro"]
        print(f"{nazwa:11s} accuracy {acc.mean():.3f} +/- {acc.std():.3f}   "
              f"macro F1 {f1.mean():.3f} +/- {f1.std():.3f}")

    roznica = wyn_emb["test_accuracy"] - wyn_tfidf["test_accuracy"]
    print(f"\nRoznica accuracy (embeddingi minus TF-IDF): "
          f"{roznica.mean():+.3f} +/- {roznica.std():.3f}")
    print(f"Embeddingi lepsze w {(roznica > 0).sum()} z {len(roznica)} ocen")

    # predykcje 'out-of-fold': kazda rozmowa oceniona modelem, ktory jej nie widzial
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pred_tfidf = cross_val_predict(model_tfidf, df["text"], y, cv=skf)
    pred_emb = cross_val_predict(model_emb, x_emb, y, cv=skf)

    print(f"\nSkutecznosc wg typu rozmowy (mieszane: {int(df['is_mixed'].sum())} z {len(df)}):")
    for nazwa, pred in [("TF-IDF", pred_tfidf), ("Embeddingi", pred_emb)]:
        trafne = pd.Series(pred == y.to_numpy())
        print(nazwa)
        print(trafne.groupby(df["is_mixed"].to_numpy()).mean().round(3).to_string())


if __name__ == "__main__":
    main()