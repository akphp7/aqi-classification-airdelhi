# Delhi Air Quality Console

Estimates PM2.5 and the CPCB air quality category in 1 km cells where no sensor is reporting, using the
bus-mounted sensors that are. Built on the AirDelhi dataset (NeurIPS 2023).

## Run it

From the repository root:

```
pip install -r demo_app_v2/requirements.txt
streamlit run demo_app_v2/app.py
```


## How it is tested

The estimator is trained on November–December 2020 and tested on January 2021. In each January hour some real
sensors are hidden, estimated from the rest, and compared with what they measured.

| Half of the sensors hidden | Right category | Average error |
|---|---|---|
| This console | 86.1% | 17.4 µg/m³ |
| Simple distance-weighted averaging | 84.6% | 19.4 µg/m³ |
| Copy the nearest sensor | 84.9% | 19.2 µg/m³ |
| City average | 77.6% | 30.3 µg/m³ |

## Limits

- It fills gaps between sensors. It does not forecast.
- No estimate is shown more than 4 km from a reporting sensor.
- Hidden sensors are chosen at random, so many still have a neighbour about 1 km away. Error grows with distance:
  about 16 µg/m³ within 1.2 km and 27 µg/m³ at 2.2–4 km.
- Data covers one winter in one city.

## Files

| File | Purpose |
|---|---|
| `app.py`, `ui.py` | Dashboard and its styling |
| `virtual_sensing.py` | Features and estimator behind the map |
| `scripts/build_virtual_sensing.py` | Trains and scores the estimator |
| `scripts/evaluate_models.py` | Corrected scores for the project's four original models |

Both scripts need `data/raw/train.csv` and `data/raw/test.csv`.
