-- 1. Rozklad kategorii (udzial procentowy przez funkcje okna)
SELECT category,
       COUNT(*) AS rozmowy,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS procent
FROM conversations
GROUP BY category
ORDER BY rozmowy DESC;

-- 2. Dlugosc rozmow w wiadomosciach wg kategorii
SELECT category,
       ROUND(AVG(message_count), 1) AS srednia,
       MIN(message_count) AS minimum,
       MAX(message_count) AS maksimum
FROM conversations
GROUP BY category
ORDER BY srednia DESC;

-- 3. Srednia dlugosc wiadomosci klienta (w znakach) wg kategorii
SELECT c.category,
       ROUND(AVG(LENGTH(m.content))) AS sr_dlugosc_znaki
FROM messages m
JOIN conversations c USING (conversation_id)
WHERE m.role = 'klient'
GROUP BY c.category
ORDER BY sr_dlugosc_znaki;

-- 4. Rozmowy mieszane: ktore pary kategorii wystepuja najczesciej
SELECT category, extra_topic, COUNT(*) AS rozmowy
FROM conversations
WHERE is_mixed
GROUP BY category, extra_topic
ORDER BY rozmowy DESC;

-- 5. Jak wiele rozmow zaczyna sie od krotkiej pierwszej wiadomosci (max 4 slowa)
WITH pierwsze AS (
    SELECT conversation_id,
           ARRAY_LENGTH(STRING_TO_ARRAY(content, ' '), 1) AS slowa
    FROM messages
    WHERE msg_no = 1
)
SELECT c.category,
       COUNT(*) FILTER (WHERE p.slowa <= 4) AS krotkie_pierwsze,
       COUNT(*) AS wszystkie,
       ROUND(100.0 * COUNT(*) FILTER (WHERE p.slowa <= 4) / COUNT(*), 1) AS procent
FROM pierwsze p
JOIN conversations c USING (conversation_id)
GROUP BY c.category
ORDER BY procent DESC;

-- 6. Top 5 najczestszych slow (min. 6 liter) w wiadomosciach klienta wg kategorii
WITH slowa AS (
    SELECT c.category, w AS slowo
    FROM messages m
    JOIN conversations c USING (conversation_id)
    CROSS JOIN LATERAL regexp_split_to_table(lower(m.content), '[^a-ząćęłńóśźż]+') AS w
    WHERE m.role = 'klient' AND LENGTH(w) >= 6
),
licznik AS (
    SELECT category, slowo, COUNT(*) AS n
    FROM slowa
    GROUP BY category, slowo
),
ranking AS (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY category ORDER BY n DESC) AS pozycja
    FROM licznik
)
SELECT category, pozycja, slowo, n
FROM ranking
WHERE pozycja <= 5
ORDER BY category, pozycja;