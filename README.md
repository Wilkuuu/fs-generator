# FS-Generator

Automatyczny generator plików `.funscript` z analizy wideo za pomocą MediaPipe pose estimation.

## Funkcje

- Upload pliku wideo (MP4, AVI, MKV, MOV)
- Automatyczne śledzenie punktów ciała (MediaPipe)
- Wybór punktu śledzenia: uproszczone grupy (stopy, dłonie, biodra) lub kliknięcie na landmark
- Detekcja peaków/dolin ruchu z filtrem górnoprzepustowym
- Podgląd wideo z nałożonym szkieletem pose estimation
- Interaktywny timeline do edycji punktów funscript
- Eksport do pliku .funscript

## Szybki start (Docker)

```bash
docker compose up -d
```

Otwórz http://localhost:8000 -- gotowe.

Modele MediaPipe pobierają się automatycznie przy budowie obrazu.

## Uruchomienie bez Dockera

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> **Uwaga:** Jeśli dysk projektu ma problemy z venv, utwórz go w `/tmp`:
> `python3 -m venv /tmp/fs-gen-venv && source /tmp/fs-gen-venv/bin/activate`

Pobierz modele do `models/`:

```bash
mkdir -p models
curl -sL -o models/pose_landmarker_lite.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
curl -sL -o models/pose_landmarker_heavy.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
```

Uruchom:

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

## Użycie

1. Przeciągnij lub wybierz plik wideo
2. Poczekaj na przetworzenie (śledzenie postępu na żywo)
3. Wybierz punkt śledzenia (auto lub kliknij landmark w wideo)
4. Dostosuj parametry (wygładzanie, czułość peaków, filtr dryfu, wzmocnienie)
5. Kliknij "Generuj Funscript"
6. Edytuj punkty na timeline (dblclick = dodaj/usuń, przeciągnij = przesuń)
7. Eksportuj plik .funscript

## Struktura projektu

```
backend/
  main.py            - API FastAPI + WebSocket
  pose_tracker.py    - MediaPipe pose estimation
  funscript.py       - Generowanie funscript (peak/valley detection)

frontend/
  index.html         - Strona główna
  css/style.css      - Styl (dark theme)
  js/app.js          - Kontroler aplikacji
  js/videoPlayer.js  - Odtwarzacz wideo + overlay
  js/timeline.js     - Edytor timeline
  js/api.js          - Komunikacja z backendem
```
