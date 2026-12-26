# Freight Cost: notes for AI coding agents

Predicts US freight cost per mile. FastAPI, CatBoost, XGBoost and two HTML pages. Runs only on this computer. See README.md.

## Commands
```bash
./start.sh --no-open                     # http://127.0.0.1:8780; ./stop.sh also stops training
./python.sh -m pytest -q                 # tests, no network
./python.sh -m ml.train truck xgboost    # truck|rail, catboost|xgboost; then ml.uncovered, then ml.export
```

## Where things are
- `ml/download.py`: public data into `data/` (not committed)
- `ml/features.py`: cleaning and features, used by both training and the app
- `ml/models.py`: one wrapper per library; `ml/train.py`: training, testing, reports in `models/*.json`
- `ml/export.py`: lookup files the app needs in `models/`
- `ml/geo.py`: distances and prices for places without their own route; `ml/uncovered.py` tests them
- `ml/compare.py`: every kind of model and each improvement, scored on past years; `docs/draw_architecture.py`: draws `static/architecture*.svg`; `ml/places.py`: builds the city and ZIP list
- `app/places.py`: place search, all local
- `app/live.py`: live quotes from Warp, shown beside the estimate only. Tests must not call it for real
- `app/predict.py`: loads models and prices requests; `app/main.py`: API
- `static/index.html`: estimate page; `static/developer.html`: how it works; both use `style.css` and `shared.js`; `reference/`: LTL quote tables, rail area names, origin names

## Rules
- Use `./python.sh`, not `.venv/bin/python`: without it XGBoost cannot load on a Mac and the app quietly uses only CatBoost.
- Keep every model file under 50 MB. GitHub refuses files over 100 MB.
- Test on later dates than the training data, never a random split: prices drift and lanes repeat.
- Features may only use prices up to the cutoff (date minus `weeks_ahead`). A test checks this.
- Choose settings on the tuning dates, not the test dates. Always report the no-model guess beside the model.
- Never invent shipments. LTL is a lookup in published quotes and must not be called a prediction.
- Do not use the "Spotter" freight dataset found on GitHub: it looks like a hiring test and no licence was found.
- After retraining, update the accuracy tables in README.md. The pages read their numbers from `models/*.json`.
- If a library cannot load, the app must still start with the other one.
- Support Python 3.9: use `Optional[X]` and `List[X]`, not `X | None`.
- Design: Apple style, see `../AGENTS.md`. Colours are variables at the top of `static/style.css`.
- Dry van and flatbed are scaled by national averages in `reference/equipment.json`. Always say so; never call them predictions.
- Place search must stay local. Google search needs a paid key, so the app only links to Google Maps.
