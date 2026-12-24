# Freight Cost

Predicts what US freight should cost per mile, and shows how accurate that prediction is. Trained on real public prices, not made-up data.

| Load | What you get | Data |
|---|---|---|
| Truckload | Predicted price per mile, up to 26 weeks ahead | 206,788 USDA weekly prices for refrigerated trucks, 2000 to December 2026 |
| Rail | Predicted price per mile for a container or rail car | 266,443 shipments from the federal rail waybill sample, 2021 to 2024 |
| LTL | Typical real quotes for the weight and distance (a lookup, not a model) | Transportli medians from 298 routes, December 2026 |

## Start it
```bash
./start.sh        # http://127.0.0.1:8780
```
The trained models are included, so this works without downloading the data.

## What the models use
- **Truckload:** origin, destination, distance, date, recent prices on the route, the same season last year, diesel prices and truck supply
- **Rail:** origin, destination, distance, weight, equipment, container or rail car, goods, hazardous material, car owner, number of cars and date

## Accuracy
Tested on dates after the ones the models learned from. "Typical miss" is the median error.

| CatBoost | Tested on | Typical miss | Average miss | R² | Without a model |
|---|---|---|---|---|---|
| Truckload | 7,279 prices, Jan 2025 to Dec 2026 | 7.9% | $0.39 a mile | 0.93 | 8.9%, $0.44 |
| Rail | 66,600 shipments, 2024 | 18.1% | $2.12 a mile | 0.75 | 18.4%, $2.35 |

"Without a model" is the route's average over the last eight weeks (truckload), or the usual price for similar shipments (rail).

Truckload by how far ahead:

| Weeks ahead | Model | Without a model |
|---|---|---|
| 1 to 4 | 5.1% | 4.7% |
| 5 to 13 | 7.1% | 8.6% |
| 14 to 26 | 9.7% | 10.7% |

## Limits
- Truck prices are for refrigerated trailers carrying produce, to ten cities. The data has no dry van or flatbed prices and no weight.
- For the next four weeks, the route's recent average is about as good as the model.
- Rail prices are at 2021 to 2024 levels. Railroads may mask contract prices in the public file.
- The likely range aims to hold 80% of prices. In testing it held 75% for trucks and 79% for rail.
- No free LTL shipment data exists, so LTL is not predicted.
- XGBoost training code is included, but no XGBoost model has been trained yet: see below.

## Train again with newer data
```bash
.venv/bin/python -m ml.download               # about 40 seconds
.venv/bin/python -m ml.train truck catboost   # about 45 seconds
.venv/bin/python -m ml.train rail catboost    # about 90 seconds
.venv/bin/python -m ml.export                 # always run last
```
Use `xgboost` in place of `catboost` to train the other library. The app compares every model it finds and uses the one that did best on the tuning dates. On a Mac, XGBoost needs the OpenMP library (`libomp`).

## Test it
```bash
.venv/bin/python -m pytest -q
```

## Sources
- [USDA refrigerated truck rates](https://agtransport.usda.gov/d/acar-e3r8) and [diesel prices](https://agtransport.usda.gov/d/x88w-atzp)
- [Carload waybill sample](https://agtransport.usda.gov/d/xve5-xb56), Surface Transportation Board. Area names are from its reference guide.
- LTL quotes: Transportli, *US LTL Freight Prices and Transit Times*, December 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [source](https://transportli.com/ltl-freight/what-is-ltl-freight/), [DOI](https://doi.org/10.5281/zenodo.24447432)
