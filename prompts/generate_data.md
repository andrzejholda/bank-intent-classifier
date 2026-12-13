Wygeneruj 20 syntetycznych rozmów klienta z konsultantem banku (czat w aplikacji bankowej), po polsku.

Kategoria: KATEGORIA

Opis kategorii: OPIS

Wymagania:
- każda rozmowa ma 3-8 wiadomości, na przemian klient i konsultant
- klienci piszą różnie: formalnie, potocznie, ze skrótami, literówkami, czasem bez polskich znaków, czasem zdenerwowani
- różne sytuacje i różna długość, bez powtarzania schematów
- żadnych prawdziwych danych: fikcyjne imiona, brak numerów kont, PESEL-i i nazw konkretnych banków
- 3 z 20 rozmów mają być mieszane: dominuje ta kategoria, ale pojawia się wątek z innej kategorii (podaj jej nazwę w polu watek_dodatkowy). Pozostałe 17 zostawia to pole puste.

Format: tylko CSV w jednym bloku kodu, bez komentarzy przed ani po, separator ";".
Pierwsza linia to nagłówek:
id;kategoria;watek_dodatkowy;wiadomosci
Kolumna id: PREFIX_NUMER_PARTII_numer rozmowy, np. KAR_1_01, KAR_1_02
W kolumnie wiadomosci każdą wiadomość zapisz jako "K: ..." (klient) lub "B: ..." (konsultant), oddzielone znakiem |
Nie używaj w tekście wiadomości średnika ani znaku |.