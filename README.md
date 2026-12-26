# Freight Cost

Estimates what US freight should cost, and shows how accurate that estimate is. Trained on real public prices, not made-up data.

| Load | What you get | Data |
|---|---|---|
| Truckload | Estimated price between any two US cities or ZIP codes, up to 26 weeks ahead | 207,614 USDA weekly prices for refrigerated trucks, 2000 to December 2026 |
| Rail | Estimated price for a container or rail car | 266,443 shipments from the federal rail waybill sample, 2021 to 2024 |
| LTL | Typical real quotes for the weight and distance (a lookup, not a model) | Transportli medians from 298 routes, December 2026 |

The **Developer** page shows the data, training, scores, errors and model comparison, and lets you download every test prediction.

## Start it
```bash
./start.sh        # http://127.0.0.1:8780
```
The trained models are included, so this works without downloading the data.

## How a truckload price is made
1. Both places are found in a list of 31,523 US towns and 33,300 ZIP codes kept in this project. Searching sends nothing over the internet.
2. If a USDA route starts within 100 miles and ends within 75, the model predicts that route.
3. Otherwise the model's prices for all known routes are blended, and nearer ones count more. The app marks this as a rough estimate.
4. Dry van and flatbed are the refrigerated price scaled by DAT national averages for November 2026.
5. For comparison, the app asks Warp, a freight broker, for a live dry van quote. This sends the two ZIP codes and the pickup date. It is free, needs no key and books nothing. If it fails, the estimate still works.

DAT and Greenscreens lane rates need a paid contract, so the app shows only DAT's published national average.

## Accuracy
Tested on dates after the ones the models learned from. "Typical miss" is the median error.

| Load | Model | Typical miss | Average miss | R² |
|---|---|---|---|---|
| Truckload | **XGBoost** | 7.4% | $0.38 a mile | 0.93 |
| | CatBoost | 7.7% | $0.38 a mile | 0.93 |
| | No model | 8.9% | $0.44 a mile | 0.90 |
| Rail | **XGBoost** | 17.2% | $2.00 a mile | 0.78 |
| | CatBoost | 18.1% | $2.11 a mile | 0.75 |
| | No model | 18.4% | $2.35 a mile | 0.66 |

Tested on 7,279 truck prices (January 2025 to December 2026) and 66,600 rail shipments (2024). XGBoost had the smaller average miss on earlier tuning dates too, so the app uses it.

"No model" is the route's average over the last eight weeks (truckload), or the usual price for similar shipments (rail). Each covered truck estimate links to the USDA records behind that average.

Truckload by how far ahead:

| Weeks ahead | XGBoost | CatBoost | No model |
|---|---|---|---|
| 1 to 4 | 4.2% | 4.4% | 4.7% |
| 5 to 13 | 7.0% | 7.1% | 8.6% |
| 14 to 26 | 9.3% | 10.0% | 10.7% |

Truckload for places without their own prices, tested by hiding known ones:

| Nearest priced route | Typical miss |
|---|---|
| Under 300 miles away | 8.2% |
| 300 to 600 miles | 11.6% |
| Over 600 miles | 12.1% |

## Limits
- Truck prices are for refrigerated trailers carrying produce, to ten cities. Dry van and flatbed are scaled, not tested on real routes.
- The hidden-place test only had farm areas and big cities to hide. Other places may be further off.
- Live quotes are one company's price, for dry vans only. In five test trips on 26 December 2026 they were 26% to 83% above this app's dry van estimate.
- When prices swing, errors grow. In 2022 the model did worse than no model.
- Distances are estimated from a straight line. You can type the real one.
- Rail prices are at 2021 to 2024 levels. Railroads may mask contract prices in the public file.
- The likely range aims to hold 80% of prices. In testing it held 75% for covered trucks, 81% for other places and 78% for rail.
- No free LTL shipment data exists, so LTL is not predicted.

## Train again with newer data
```bash
./python.sh -m ml.download               # about 40 seconds
./python.sh -m ml.train truck xgboost    # then truck catboost, rail xgboost, rail catboost
./python.sh -m ml.uncovered              # tests places without their own prices
./python.sh -m ml.compare                # optional: compares versions on five past years
./python.sh -m ml.export                 # always run last
```
Each training run takes one to three minutes. The app uses the model that did best on the tuning dates. `python.sh` lets XGBoost find its OpenMP library on a Mac. `./python.sh -m ml.places` rebuilds the place list.

## Test it
```bash
./python.sh -m pytest -q
```

## Sources
- [USDA refrigerated truck rates](https://agtransport.usda.gov/d/acar-e3r8) and [diesel prices](https://agtransport.usda.gov/d/x88w-atzp)
- [Carload waybill sample](https://agtransport.usda.gov/d/xve5-xb56), Surface Transportation Board. Area names are from its reference guide.
- LTL quotes: Transportli, *US LTL Freight Prices and Transit Times*, December 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [source](https://transportli.com/ltl-freight/what-is-ltl-freight/), [DOI](https://doi.org/10.5281/zenodo.24447432)
- Places: US Census Bureau [gazetteer](https://www.census.gov/geographies/reference-files/time-series/geo/gazetteer-files.html) and city population estimates
- Equipment averages: DAT Freight & Analytics, [November 2026 release](https://www.stocktitan.net/news/ROP/dat-reefer-spot-rate-hits-record-3-64-a-mile-in-7gqpdeicrz0y.html)
