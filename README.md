# FS-Generator

Automatyczny generator plików `.funscript` z analizy wideo za pomocą MediaPipe pose estimation.

## Funkcje

- Upload pliku wideo (MP4, AVI, MKV, MOV)
- Automatyczne śledzenie punktów ciała (MediaPipe)
- Wybór punktu śledzenia: uproszczone grupy (stopy, dłonie, biodra) lub kliknięcie na landmark
- Generowanie pliku .funscript zsynchronizowanego z wideo
- Wygładzanie (Savitzky-Golay filter) z konfigurowalnymi parametrami
- Podgląd wideo z nałożonym szkieletem pose estimation
- Interaktywny timeline do edycji punktów funscript
- Eksport do pliku .funscript

## Wymagania

- Python 3.10+
- pip

## Instalacja

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> **Uwaga:** Jeśli dysk projektu ma problemy z venv, utwórz go w /tmp:
> `python3 -m venv /tmp/fs-gen-venv && source /tmp/fs-gen-venv/bin/activate`

## Uruchomienie

```bash
source venv/bin/activate  # lub source /tmp/fs-gen-venv/bin/activate
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Otwórz http://localhost:8000 w przeglądarce.

## Użycie

1. Przeciągnij lub wybierz plik wideo
2. Poczekaj na przetworzenie (śledzenie postępu na żywo)
3. Wybierz punkt śledzenia (auto lub ręcznie)
4. Dostosuj parametry (wygładzanie, częstotliwość próbkowania)
5. Kliknij "Generuj Funscript"
6. Opcjonalnie edytuj punkty na timeline (dblclick = dodaj/usuń, przeciągnij = przesuń)
7. Eksportuj plik .funscript

## Struktura projektu

```
backend/
  main.py            - API FastAPI + WebSocket
  pose_tracker.py    - MediaPipe pose estimation
  funscript.py       - Generowanie i wygładzanie funscript

frontend/
  index.html         - Strona główna
  css/style.css      - Styl (dark theme)
  js/app.js          - Kontroler aplikacji
  js/videoPlayer.js  - Odtwarzacz wideo + overlay
  js/timeline.js     - Edytor timeline
  js/api.js          - Komunikacja z backendem
```
