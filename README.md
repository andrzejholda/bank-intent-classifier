# Bank Intent Classifier
# Klasyfikator intencji klientów banku

Projekt klasyfikuje rozmowy klientów z czatem bankowym po polsku według tematu zgłoszenia
(karty, przelewy, kredyty itd.). Taki system mógłby automatycznie kierować zgłoszenia
do właściwego zespołu obsługi.

**Stos:** Python (pandas, scikit-learn, sentence-transformers), PostgreSQL, SQL, Power BI.

## Cel i założenia

- **Zadanie:** dla całej rozmowy przewidzieć jedną z 6 kategorii.
- **Dane wejściowe modelu:** tylko wiadomości klienta. Konsultant często sam nazywa
  problem ("karta została zastrzeżona"), co ułatwiałoby zadanie, a w praktyce system
  routingu widzi głównie to, co pisze klient.
- **Ocena:** zbiór testowy 20% (106 rozmów), podział z zachowaniem proporcji kategorii.

## Dane

Dane są **w pełni syntetyczne**. Nie pochodzą z żadnego banku i nie zawierają prawdziwych
danych osobowych. Wygenerowałem je modelem językowym (Claude) na podstawie promptów
z folderu `prompts/`.

| | |
|---|---|
| Rozmowy | 530 |
| Wiadomości | 3101 |
| Średnia liczba wiadomości w rozmowie | 5,9 |
| Rozmowy mieszane (wątek z innej kategorii) | 73 (ok. 14%) |

**Kategorie:**

| Kategoria | Zakres | Rozmów |
|---|---|---|
| karty | blokada, zgubiona karta, limity, PIN, płatność zbliżeniowa | 80 |
| przelewy_platnosci | przelew nie doszedł, zlecenia stałe, BLIK, błędny numer konta | 90 |
| kredyty_pozyczki | wniosek, rata, wcześniejsza spłata, wakacje kredytowe | 90 |
| konto_oplaty | prowizje, wyciągi, zmiana danych, zamknięcie konta | 90 |
| logowanie_bezpieczenstwo | aplikacja, hasło, podejrzany SMS, oszustwo | 90 |
| reklamacje | nieuznana transakcja, skargi, odwołania, status reklamacji | 90 |

**Jak powstały dane:** dla każdej kategorii wygenerowałem 3 partie rozmów (po 30 sztuk,
dla kart pierwsza partia miała 20). W promptach wymusiłem zróżnicowanie: różne style
pisania (formalny, potoczny, literówki, brak polskich znaków), różne typy klientów,
rozmowy mieszane oraz część rozmów z niejasną pierwszą wiadomością, bez słów kluczowych
kategorii. Skrypt `src/validate_data.py` sprawdza format, kategorie, liczbę wiadomości,
kolejność rozmówców i duplikaty ID, po czym łączy pliki w jeden zbiór.

## Struktura repozytorium

```
data/raw/          surowe pliki CSV z generowania (18 plików)
data/processed/    połączony zbiór i predykcje modeli
prompts/           prompty użyte do generowania danych
sql/               zapytania eksploracyjne
src/               skrypty w Pythonie
```

## Jak uruchomić

1. Zainstaluj PostgreSQL i utwórz pustą bazę `bank_chats`.
2. `python -m venv .venv`, aktywuj środowisko, potem `pip install -r requirements.txt`.
3. Ustaw hasło do bazy w zmiennej środowiskowej: `$env:BANK_DB_PASSWORD="..."` (PowerShell).
4. Uruchom kolejno:
   - `python src/validate_data.py` (walidacja i połączenie plików)
   - `python src/load_to_postgres.py` (załadowanie do bazy)
   - `python src/train_baseline.py` (model bazowy)
   - `python src/train_embeddings.py` (model z embeddingami)

## Baza danych

Dane trafiają do dwóch tabel: `conversations` (jeden wiersz na rozmowę) i `messages`
(jeden wiersz na wiadomość, z rolą klient/konsultant). Zapytania eksploracyjne
(funkcje okna, CTE, JOIN) są w `sql/exploration.sql`.

**Obserwacje z eksploracji:**
- Zbiór jest prawie zbalansowany (kategoria `karty` ma 80 rozmów, reszta po 90).
- Rozmowy mieszane rozkładają się równomiernie na pary kategorii (1-3 rozmowy na parę).
- Najczęstsze słowa w wiadomościach klientów to w dużej części zwroty grzecznościowe
  ("dziękuję", "chciałbym"), wspólne dla wszystkich kategorii. Słowa charakterystyczne
  widać w niektórych kategoriach (np. "przelew", "kredyt", "reklamację"), więc sygnał
  istnieje, ale nie jest jedynym tropem.

## Model bazowy: TF-IDF + regresja logistyczna

[OPIS: jedno zdanie, jak działa. Wzór poniżej.]

Zamieniam tekst na liczby (jak często występują słowa i pary słów, z mniejszą wagą dla
słów powtarzających się we wszystkich rozmowach), a następnie uczę regresję logistyczną.

| Kategoria | Precision | Recall | F1 |
|---|---|---|---|
| karty | 0,615 | 0,500 | 0,552 |
| konto_oplaty | 0,800 | 0,667 | 0,727 |
| kredyty_pozyczki | 0,765 | 0,722 | 0,743 |
| logowanie_bezpieczenstwo | 0,714 | 0,833 | 0,769 |
| przelewy_platnosci | 0,722 | 0,722 | 0,722 |
| reklamacje | 0,545 | 0,667 | 0,600 |

**Accuracy: 0,689, macro F1: 0,686.** Skuteczność dla rozmów zwykłych: 78,4%,
dla mieszanych: 22,2%.

## Model z embeddingami

## Model z embeddingami

Zamiast liczyć słowa, wielojęzyczny model `paraphrase-multilingual-MiniLM-L12-v2`
zamienia tekst klienta na wektor 384 liczb oddający jego znaczenie. Na tych wektorach
uczę tę samą regresję logistyczną. Model embeddingów jest wstępnie wytrenowany i nie
widzi etykiet z moich danych.

## Porównanie modeli

Ocena metodą walidacji krzyżowej (5 części × 3 powtórzenia = 15 ocen, ten sam podział
dla obu modeli, średnia ± odchylenie):

| | TF-IDF | Embeddingi |
|---|---|---|
| Accuracy | 0,658 ± 0,034 | 0,714 ± 0,047 |
| Macro F1 | 0,654 ± 0,035 | 0,714 ± 0,046 |
| Rozmowy zwykłe (457) | 69,8% | 75,5% |
| Rozmowy mieszane (73) | 45,2% | 47,9% |

Embeddingi dały średnio o ok. 5,6 p.p. wyższą accuracy i wygrały w 10 z 15 ocen, ale
różnica (0,056 ± 0,066) jest porównywalna z rozrzutem wyników, więc przewaga jest
prawdopodobna, a nie pewna. Na rozmowach mieszanych modele wypadły podobnie.

**Uwaga o ocenie:** przy pojedynczym podziale 80/20 (106 rozmów testowych) wyszło odwrotnie:
TF-IDF 68,9%, embeddingi 66,0%. Pokazuje to, jak bardzo wynik zależy od próby testowej
przy tak małym zbiorze, i dlatego wyniki podaję z walidacji krzyżowej.

## Analiza błędów

## Analiza błędów

Analizowałem predykcje modelu z embeddingami dla wszystkich 530 rozmów (każda oceniona
modelem, który jej nie widział, walidacja 5-krotna). Model pomylił się w 150 rozmowach
(28,3%). Błędy są rozproszone: najczęstsza para pomyłek to tylko 9 z 150 przypadków.
Rozmowy mieszane mylą się dwa razy częściej (52,1% vs 24,5%), ale to ok. jednej czwartej
wszystkich błędów (ok. 38 z 150).

Ręcznie przeczytałem 28 błędnych rozmów: 15 z największą pewnością modelu i 15 losowych
(2 powtórzyły się w obu grupach). Próba jest nielosowa, więc liczby są orientacyjne.

| Wzorzec | Opis | Przykład | Liczba |
|---|---|---|---|
| Nakładające się kategorie | Reklamacja dotyczy tematu innej kategorii | `REK_3_14`: odwołanie od odmowy kredytu → model: kredyty | 8 |
| Kanał zamiast tematu | Wzmianki o aplikacji, telefonie lub haśle ciągną model do logowania | `KON_1_12`: zmiana numeru telefonu → model: logowanie | 7 |
| Słowo-klucz | "Karta" lub "kredyt" przesądza o wyniku | `KON_1_22`: opłata za kartę → model: karty (pewność 0,99) | 3 |
| Niejasny lub rzadki temat | Model jest niepewny (pewność 0,3-0,6) | `KON_2_04`: sprawa konta po śmierci męża | 3 |
| Wątpliwa etykieta | Podobne sytuacje mają różne etykiety | `KRE_2_29` i `LOG_1_29` | 3 |
| Niejednoznaczne | Brak oczywistej przyczyny | | 4 |

**Wnioski:**
1. Duża część błędów wynika z **nakładania się definicji kategorii**, które sam ustaliłem
   (np. `reklamacje` obejmują odwołania od decyzji kredytowych). Model dostaje zadanie,
   w którym granice są nieostre nawet dla człowieka.
2. Część błędów to **niespójne etykiety** (dwie niemal identyczne rozmowy z różnymi
   etykietami). Dlatego 100% accuracy nie byłoby tu realnym celem.
3. Model widzi tylko wiadomości klienta, więc odpowiedzi typu "Tak" czy "Dobrze" nie niosą
   informacji. To świadoma decyzja projektowa, którą można sprawdzić w kolejnym eksperymencie.

**Co bym poprawił:** rozdzielić rodzaj zgłoszenia (reklamacja, pytanie, awaria) od tematu
(karta, kredyt, przelew), czyli przejść na klasyfikację wieloetykietową, oraz zweryfikować
ręcznie próbę etykiet.

## Dashboard w Power BI

[UZUPEŁNIJ PO KROKU Z POWER BI: screeny i krótki opis stron]

## Ograniczenia

- **Dane syntetyczne.** Rozmowy wygenerował model językowy, więc są czystsze i bardziej
  schematyczne niż prawdziwe. Wyniki nie przekładają się wprost na prawdziwe dane banku.
- **Mały zbiór testowy** (106 rozmów, w tym niewiele mieszanych). Pojedyncza rozmowa
  zmienia wynik o prawie 1 punkt procentowy, więc wyniki są orientacyjne.
- **Etykiety nadane przy generowaniu.** Kategorię rozmowy wyznaczał prompt, nie ręczna
  weryfikacja. W rozmowach mieszanych to, która kategoria "dominuje", bywa subiektywne,
  więc część pomyłek modelu może wynikać z niejednoznacznych etykiet.
- Jedna etykieta na rozmowę. W rzeczywistości zgłoszenie może dotyczyć kilku tematów.

## Możliwe rozszerzenia

- Klasyfikacja wieloetykietowa (jedna rozmowa może mieć kilka tematów)
- Porównanie z klasyfikacją zero-shot przez model językowy
- Ręczna weryfikacja próby etykiet i ocena ich jakości