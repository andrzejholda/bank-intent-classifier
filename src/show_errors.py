import pandas as pd

df = pd.read_csv("data/processed/errors_embeddings.csv", sep=";", dtype=str)
df["confidence"] = df["confidence"].astype(float)


def pokaz(tytul, ramka):
    print("=" * 80)
    print(tytul)
    print("=" * 80)
    for _, w in ramka.iterrows():
        mieszana = " [MIESZANA]" if w["is_mixed"] == "True" else ""
        print(f"{w['conversation_id']}{mieszana}")
        print(f"  prawda: {w['true_category']}  |  model: {w['predicted_category']} "
              f"(pewnosc {w['confidence']:.2f})")
        print(f"  tekst klienta: {w['text']}\n")


pokaz("15 NAJPEWNIEJSZYCH POMYLEK", df.head(15))
pokaz("15 LOSOWYCH POMYLEK", df.sample(15, random_state=42))