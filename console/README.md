# Delhi Air

Classifies the air quality category in 1 km squares of Delhi that have no working sensor, from the bus-mounted sensors that do.

It is built on a research question: should a model predict the category directly, or predict PM2.5 first and convert it? The map runs on the direct classifier and compares the two methods whenever you switch off sensors.

## Run

From the repository root:

```
pip install -r console/requirements.txt
python console/server.py
```

It opens in your browser when ready. No API keys are needed. The street map needs internet; everything else works offline.

## How it fits together

```
sensor readings ──► virtual_sensing.py ──► server.py (FastAPI) ──► web/ (plain HTML and JavaScript, MapLibre)
                    classifier + number    /api/estimate
                                           /api/predict
                                           /api/outage
                                           /api/month
```

| Endpoint | What it does |
|---|---|
| `POST /api/estimate` | Classify any places from any set of readings taken in the same hour |
| `POST /api/predict` | Classify one square, with its inputs open to change |
| `POST /api/outage` | Switch off real sensors, classify them, compare the methods |
| `POST /api/network` | Keep only a few sensors, classify the rest, check them |
| `GET /api/month` | Every reading and prediction for January, as compact binary |
| `GET /health` | Health check |

Interactive API docs are at `/docs` while it is running.

## How good it is

Trained on November and December 2020, tested on January 2021 by hiding real sensors. Share of hidden sensors given the right category:

| Test | Category directly | PM2.5 first | Simple averaging |
|---|---|---|---|
| Half the sensors off, at random | 86.4% | 86.2% | 84.5% |
| Every sensor within 3 km off | 82.2% | 82.2% | 80.2% |

With nearby readings as inputs, the two methods tie on LightGBM. On Random Forest the direct method leads by 3.9 points of macro-F1 in both tests. Without nearby readings (weather, time, place and earlier pollution only) it leads by 11 to 17 points in unseen places, and by 0.2 to 1.6 on later dates, where no model is useful.

The Severe alert catches 92% of Severe squares when a 3 km area goes dark, and 80% of its alerts are right.

It does not forecast, never predicts Good (4 readings in 92,685), and leaves squares more than 4 km from a working sensor empty.

## How many sensors are enough

Keeping only n sensors in January's busier hours (60 or more squares reporting) and classifying the rest:

| Sensors | Right, within 4 km of a sensor | Map covered | Low-cost devices ($30) | Reference instruments ($9,500) |
|---|---|---|---|---|
| 5 | 80% | 40% | $150 | $47,500 |
| 10 | 82% | 56% | $300 | $95,000 |
| 20 | 84% | 68% | $600 | $190,000 |
| 50 | 88% | 74% | $1,500 | $475,000 |

Unit prices are from the [AirDelhi paper](https://papers.neurips.cc/paper_files/paper/2023/file/ee799aff607fcf39c01df6391e96f92c-Paper-Datasets_and_Benchmarks.pdf). Installation, calibration and upkeep are not included. `python console/scripts/score_network_size.py` recreates `data/network_results.json`.

Tried and left out: a square's own reading from the last 6 hours. It added at most 0.5 points of macro-F1, and the 95% range included zero.

## Test and deploy

```
pip install pytest httpx
python -m pytest console/tests -q
docker build -t delhi-air console && docker run -p 8000:8000 delhi-air
```

`render.yaml` in the repository root puts it online on [Render](https://render.com)'s free plan. A free server sleeps after 15 minutes without visitors and takes about a minute to wake.

## Credits

Data: AirDelhi (NeurIPS 2023). Map: OpenFreeMap, OpenMapTiles, data from OpenStreetMap. Typeface: Anek Latin (OFL).
Area names: GeoNames (CC BY 4.0), checked against the Department of Posts pincode directory (GODL-India).
