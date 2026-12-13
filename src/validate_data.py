import csv
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
OUT_FILE = Path("data/processed/conversations.csv")

KATEGORIE = [
    "karty",
    "przelewy_platnosci",
    "kredyty_pozyczki",
    "konto_oplaty",
    "logowanie_bezpieczenstwo",
    "reklamacje",
]


def wczytaj_pliki():
    """Wczytuje wszystkie pliki CSV z data/raw i skleja je w jedna tabele."""
    ramki = []
    for plik in sorted(RAW_DIR.glob("*.csv")):
        try:
            df = pd.read_csv(
                plik,
                sep=";",
                dtype=str,
                keep_default_na=False,
                quoting=csv.QUOTE_NONE,
                encoding="utf-8",
            )
        except Exception as blad:
            print(f"BLAD w pliku {plik.name}: {blad}")
            continue
        df["plik"] = plik.name
        ramki.append(df)
    return pd.concat(ramki, ignore_index=True).fillna("")


def sprawdz(df):
    """Zwraca liste problemow znalezionych w danych."""
    problemy = []

    for _, wiersz in df.iterrows():
        gdzie = f"{wiersz['plik']} / {wiersz['id']}"

        if wiersz["kategoria"] not in KATEGORIE:
            problemy.append(f"{gdzie}: zla kategoria '{wiersz['kategoria']}'")

        watek = wiersz["watek_dodatkowy"]
        if watek != "" and (watek not in KATEGORIE or watek == wiersz["kategoria"]):
            problemy.append(f"{gdzie}: zly watek dodatkowy '{watek}'")

        wiadomosci = [m.strip() for m in wiersz["wiadomosci"].split("|")]
        if not 3 <= len(wiadomosci) <= 8:
            problemy.append(f"{gdzie}: liczba wiadomosci = {len(wiadomosci)}")

        for numer, tresc in enumerate(wiadomosci):
            oczekiwany = "K:" if numer % 2 == 0 else "B:"
            if not tresc.startswith(oczekiwany):
                problemy.append(f"{gdzie}: wiadomosc {numer + 1} powinna zaczynac sie od {oczekiwany}")
                break

    powtorzone = df[df.duplicated("id", keep=False)]
    for id_rozmowy in powtorzone["id"].unique():
        problemy.append(f"{id_rozmowy}: powtorzone ID")

    return problemy


def main():
    df = wczytaj_pliki()
    problemy = sprawdz(df)

    df["liczba_wiadomosci"] = df["wiadomosci"].str.count(r"\|") + 1
    df["mieszana"] = df["watek_dodatkowy"] != ""

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FILE, sep=";", index=False, encoding="utf-8")

    print(f"Wczytano plikow: {df['plik'].nunique()}, rozmow: {len(df)}")
    print("\nRozmowy na kategorie:")
    print(df["kategoria"].value_counts().to_string())
    print(f"\nRozmow mieszanych: {df['mieszana'].sum()}")
    print(f"Srednia liczba wiadomosci: {df['liczba_wiadomosci'].mean():.1f}")

    if problemy:
        print(f"\nZNALEZIONE PROBLEMY ({len(problemy)}):")
        for problem in problemy:
            print(f" - {problem}")
    else:
        print("\nBrak problemow.")


if __name__ == "__main__":
    main()