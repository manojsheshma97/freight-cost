# Freight Cost

Estimates what US freight should cost, and shows how accurate that estimate is. Trained on real public prices, not made-up data.

| Load | What you get | Data |
|---|---|---|
| Truckload | Estimated price between any two US cities or ZIP codes, up to 26 weeks ahead | 207,614 USDA weekly prices for refrigerated trucks, 2000 to December 2026 |
| Rail | Estimated price for a container or rail car | 1,095,906 shipments from the federal rail waybill sample, 2021 to 2024 |
| LTL | Typical real quotes for the weight and distance (a lookup, not a model) | Transportli medians from 298 routes, December 2026 |

The **Developer** page shows the data, training, scores, errors and model comparison, and lets you download every test prediction.

## Start it
```bash
./start.sh        # http://127.0.0.1:8780
./stop.sh         # stops the app and any training, and frees the memory
```
The trained models are included, so this works without downloading the data.

## How a truckload price is made
1. Both places are found in a list of 31,523 US towns and 33,300 ZIP codes kept in this project. Searching sends nothing over the internet.
2. If a USDA route starts within 100 miles and ends within 75, the model predicts that route.
3. Otherwise the model's prices for all known routes are blended, and nearer ones count more. The app marks this as a rough estimate.
4. Dry van and flatbed are the refrigerated price scaled by DAT national averages for November 2026.
5. For comparison, the app asks Warp, a freight broker, for a live dry van quote. This sends the two ZIP codes and the pickup date. It is free, needs no key and books nothing. If it fails, the estimate still works.

DAT and Greenscreens lane rates need a paid contract, so the app does not show them. DAT's published national averages are used only to scale dry van and flatbed.

![Architecture](static/architecture.svg)

## Accuracy
Tested on dates after the ones the models learned from. "Typical miss" is the median error.

| Load | Model | Typical miss | Average miss | R² |
|---|---|---|---|---|
| Truckload | **XGBoost** | 7.2% | $0.38 a mile | 0.93 |
| | CatBoost | 7.1% | $0.37 a mile | 0.93 |
| | No model | 8.9% | $0.44 a mile | 0.90 |
| Rail | **XGBoost** | 16.3% | $1.88 a mile | 0.81 |
| | CatBoost | 17.9% | $2.05 a mile | 0.77 |
| | No model | 17.8% | $2.27 a mile | 0.67 |

Tested on 7,279 truck prices (January 2025 to December 2026) and 66,594 rail shipments (2024). The app uses XGBoost because it scored best on earlier dates, not because of this test.

"No model" is the route's average over the last eight weeks (truckload), or the usual price for similar shipments (rail). Each covered truck estimate links to the USDA records behind that average.

Truckload by how far ahead:

| Weeks ahead | XGBoost | CatBoost | No model |
|---|---|---|---|
| 1 to 4 | 4.4% | 4.4% | 4.7% |
| 5 to 13 | 6.7% | 6.5% | 8.6% |
| 14 to 26 | 9.1% | 9.3% | 10.7% |

Truckload for places without their own prices, tested by hiding known ones:

| Nearest priced route | Typical miss |
|---|---|
| Under 300 miles away | 7.8% |
| 300 to 600 miles | 10.6% |
| Over 600 miles | 11.5% |

Rail by how many earlier shipments between the same two areas the model had seen:

| Past shipments | Rail car | Container |
|---|---|---|
| Under 20 (both together) | 18.9% | 18.9% |
| 20 to 499 | 15.7% | 18.1% |
| 500 or more | 16.2% | 17.2% |

Every model compared on earlier dates, with the same data. Average miss in dollars a mile:

| Model | Truckload, 2020 to 2024 | Rail, 2023 |
|---|---|---|
| **XGBoost** (used) | $0.362 | $1.74 |
| LightGBM | $0.371 | $1.77 |
| Extra trees | $0.372 | $1.86 |
| CatBoost | $0.373 | $1.95 |
| Neural network | $0.402 | $2.48 |
| No model | $0.417 | $2.14 |
| Linear | $0.421 | $2.88 |

Research papers used:

- [Rana and Caplice, 2020](https://dspace.mit.edu/handle/1721.1/124451): truck markets drift. Older truck prices now count less, which helped a little on past years.
- [Grinsztajn and others, 2022](https://arxiv.org/abs/2207.08815): tree models beat neural networks on tables. They did here too.
- [Makridakis and others, 2020](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf): averaging models helps. Averaging XGBoost and CatBoost was no better here ($0.363 against $0.362 for truckload, $1.81 against $1.74 for rail), so it is not used.

## Limits
- Truck prices are for refrigerated trailers carrying produce, to ten cities. Dry van and flatbed are scaled, not tested on real routes.
- The hidden-place test only had farm areas and big cities to hide. Other places may be further off.
- Live quotes are one company's price, for dry vans only. In test trips on 26 December 2026 they ran from about the same to 83% above this app's dry van estimate (most were tried before the latest retraining).
- When prices swing, errors grow. In 2022 the model did worse than no model.
- Distances are estimated from a straight line. You can type the real one.
- Rail prices are at 2021 to 2024 levels. Railroads may mask contract prices in the public file.
- The likely range aims to hold 80% of prices. In testing it held 75% for covered trucks, 81% for other places and 78% for rail.
- No free LTL shipment data exists, so LTL is not predicted.

## Train again with newer data
```bash
./python.sh -m ml.download               # about 2 minutes
./python.sh -m ml.train truck xgboost    # then truck catboost, rail xgboost, rail catboost
./python.sh -m ml.uncovered              # tests places without their own prices
./python.sh -m ml.compare truck          # optional: compares models on past years; also rail
./python.sh -m ml.export                 # always run last
```
Each training run takes three to ten minutes. The app uses the model that did best on the tuning dates. `python.sh` lets XGBoost find its OpenMP library on a Mac. `./python.sh -m ml.places` rebuilds the place list.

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
