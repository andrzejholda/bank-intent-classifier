import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

IN_FILE = Path("data/processed/conversations.csv")

SCHEMA = """
DROP TABLE IF EXISTS messages;
DROP TABLE IF EXISTS conversations;

CREATE TABLE conversations (
    conversation_id TEXT PRIMARY KEY,
    category        TEXT NOT NULL,
    extra_topic     TEXT,
    is_mixed        BOOLEAN NOT NULL,
    message_count   INT NOT NULL,
    source_file     TEXT NOT NULL
);

CREATE TABLE messages (
    conversation_id TEXT NOT NULL REFERENCES conversations (conversation_id),
    msg_no          INT NOT NULL,
    role            TEXT NOT NULL,
    content         TEXT NOT NULL,
    PRIMARY KEY (conversation_id, msg_no)
);
"""


def polacz():
    """Tworzy polaczenie z baza, haslo bierze ze zmiennej srodowiskowej."""
    url = URL.create(
        "postgresql+psycopg",
        username="postgres",
        password=os.environ["BANK_DB_PASSWORD"],
        host="localhost",
        port=5432,
        database="bank_chats",
    )
    return create_engine(url)


def przygotuj_tabele(df):
    """Z jednej tabeli rozmow robi dwie: rozmowy i pojedyncze wiadomosci."""
    rozmowy = pd.DataFrame(
        {
            "conversation_id": df["id"],
            "category": df["kategoria"],
            "extra_topic": df["watek_dodatkowy"].where(df["watek_dodatkowy"] != ""),
            "is_mixed": df["watek_dodatkowy"] != "",
            "message_count": df["liczba_wiadomosci"].astype(int),
            "source_file": df["plik"],
        }
    )

    wiadomosci = []
    for _, wiersz in df.iterrows():
        for numer, tekst in enumerate(wiersz["wiadomosci"].split("|"), start=1):
            tekst = tekst.strip()
            rola = "klient" if tekst.startswith("K:") else "konsultant"
            wiadomosci.append(
                {
                    "conversation_id": wiersz["id"],
                    "msg_no": numer,
                    "role": rola,
                    "content": tekst[2:].strip(),
                }
            )
    return rozmowy, pd.DataFrame(wiadomosci)


def main():
    df = pd.read_csv(IN_FILE, sep=";", dtype=str, keep_default_na=False)
    rozmowy, wiadomosci = przygotuj_tabele(df)

    engine = polacz()
    with engine.begin() as polaczenie:
        polaczenie.execute(text(SCHEMA))
        rozmowy.to_sql("conversations", polaczenie, if_exists="append", index=False)
        wiadomosci.to_sql("messages", polaczenie, if_exists="append", index=False)

        n_rozmow = polaczenie.execute(text("SELECT COUNT(*) FROM conversations")).scalar()
        n_wiad = polaczenie.execute(text("SELECT COUNT(*) FROM messages")).scalar()

    print(f"Zaladowano rozmow: {n_rozmow}, wiadomosci: {n_wiad}")


if __name__ == "__main__":
    main()