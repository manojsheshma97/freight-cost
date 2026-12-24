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

| Load | Model | Typical miss | Average miss | R² |
|---|---|---|---|---|
| Truckload | **XGBoost** | 7.7% | $0.39 a mile | 0.93 |
| | CatBoost | 7.9% | $0.39 a mile | 0.93 |
| | No model | 8.9% | $0.44 a mile | 0.90 |
| Rail | **XGBoost** | 17.2% | $2.00 a mile | 0.78 |
| | CatBoost | 18.1% | $2.11 a mile | 0.75 |
| | No model | 18.4% | $2.35 a mile | 0.66 |

Tested on 7,279 truck prices (January 2025 to December 2026) and 66,600 rail shipments (2024). The app uses XGBoost and shows CatBoost beside it.

"No model" is the route's average over the last eight weeks (truckload), or the usual price for similar shipments (rail).

Truckload by how far ahead:

| Weeks ahead | XGBoost | CatBoost | No model |
|---|---|---|---|
| 1 to 4 | 4.9% | 5.1% | 4.7% |
| 5 to 13 | 7.2% | 7.1% | 8.6% |
| 14 to 26 | 9.6% | 9.7% | 10.7% |

## Limits
- Truck prices are for refrigerated trailers carrying produce, to ten cities. The data has no dry van or flatbed prices and no weight.
- For the next four weeks, the route's recent average is about as good as the model.
- Rail prices are at 2021 to 2024 levels. Railroads may mask contract prices in the public file.
- The likely range aims to hold 80% of prices. In testing it held 75% for trucks and 78% for rail.
- No free LTL shipment data exists, so LTL is not predicted.

## Train again with newer data
```bash
./python.sh -m ml.download               # about 40 seconds
./python.sh -m ml.train truck xgboost    # then truck catboost, rail xgboost, rail catboost
./python.sh -m ml.export                 # always run last
```
Each training run takes 15 to 90 seconds. The app uses the model that did best on the tuning dates. `python.sh` lets XGBoost find its OpenMP library on a Mac.

## Test it
```bash
./python.sh -m pytest -q
```

## Sources
- [USDA refrigerated truck rates](https://agtransport.usda.gov/d/acar-e3r8) and [diesel prices](https://agtransport.usda.gov/d/x88w-atzp)
- [Carload waybill sample](https://agtransport.usda.gov/d/xve5-xb56), Surface Transportation Board. Area names are from its reference guide.
- LTL quotes: Transportli, *US LTL Freight Prices and Transit Times*, December 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [source](https://transportli.com/ltl-freight/what-is-ltl-freight/), [DOI](https://doi.org/10.5281/zenodo.24447432)
