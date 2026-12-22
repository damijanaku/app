# Zaledni del

## Zagon

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --port 3000
```

Strežnik je privzeto na `http://localhost:3000`. Dokumentacija API-ja je na
`http://localhost:3000/docs`. Za zagon prek nastavitve `PORT` v datoteki `.env`
uporabi `python -m app`.

## API endpoints

| Metoda | Pot | Kaj naredi |
| --- | --- | --- |
| GET | `/api/health` | Preveri, ali strežnik deluje. |
| GET | `/api/classification/classes` | Vrne imena razredov slik. |
| POST | `/api/classification/preprocess` | Preveri in pripravi sliko velikosti 28 × 28. |
| POST | `/api/classification/predict` | Razvrsti sliko v enega od treh razredov. |
| POST | `/predict/shapes` | Razvrsti sliko kot krog, kvadrat ali trikotnik. |
| POST | `/predict/shapes/batch` | Razvrsti več slik hkrati. |
| GET | `/predict/bike-stands/info` | Vrne podatke o modelu za prosta stojala. |
| GET | `/predict/bike-stands/example` | Vrne primer vhodnega niza. |
| POST | `/predict/bike-stands` | Napove število prostih stojal iz 186 vrednosti. |
| POST | `/predict/bike-stands/batch` | Napove rezultate za več nizov vrednosti. |
| GET | `/api/regression/info` | Vrne podatke o regresijskem modelu. |
| POST | `/predict/bike-rentals` | Napove število izposoj iz ene vrstice podatkov. |
| POST | `/predict/bike-rentals/batch` | Napove število izposoj za več vrstic. |

Poti za kolesa so na voljo tudi pod predpono `/api`, na primer
`/api/predict/bike-stands`.

### Napoved prostih stojal

Pošlji natanko 186 končnih števil med 0 in 22:

```json
{"values": [12, 14, 13]}
```

Zadnji primer je namenoma skrajšan; v zahtevi mora biti 186 vrednosti. Model
lahko izbereš z dodatkom `?model=gru` ali `?model=lstm`. Privzeti model je GRU.

### Napoved izposoj

Pošlji podatke ene vrstice. Datum mora biti znotraj obdobja od 1. 12. 2017 do
30. 11. 2018.

```json
{
  "date": "01/12/2017",
  "hour": 0,
  "temperature": -5.2,
  "humidity": 37,
  "wind_speed": 2.2,
  "visibility": 2000,
  "dew_point_temperature": -17.6,
  "solar_radiation": 0,
  "rainfall": 0,
  "snowfall": 0
}
```

Manjkajoče vremenske vrednosti se dopolnijo po nastavitvah modela. Polja
`seasons`, `holiday` in `work_hours` niso potrebna.

### Razvrščanje slik

Za `/predict/shapes` pošlji sliko kot Base64 ali kot podatkovni URL:

```json
{"image_base64": "<slika v Base64>"}
```

Model sliko pretvori v sivinsko sliko velikosti 28 × 28. Rezultat je `circle`,
`square` ali `triangle`.

## Nastavitve

| Spremenljivka | Privzeta vrednost | Namen |
| --- | --- | --- |
| `PORT` | `3000` | Vrata strežnika. |
| `APP_ENV` | `development` | Okolje izvajanja. |
| `DEBUG` | `true` v razvoju | Vključi samodejno osveževanje in podrobnejše napake. |
| `CORS_ORIGIN` | `*` | Dovoljeni izvor zahtev. |

Nastavitve za pripravo vhodov v modele so v
`app/controllers/preprocessing_config.py`. Uteži modelov so v `ml_models/`.
