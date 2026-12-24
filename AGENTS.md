# Freight Cost: notes for AI coding agents

Predicts US freight cost per mile. FastAPI, CatBoost, XGBoost and one HTML page. Runs only on this computer. See README.md.

## Commands
```bash
./start.sh --no-open                     # http://127.0.0.1:8780
./python.sh -m pytest -q                 # tests, no network
./python.sh -m ml.train truck xgboost    # truck|rail, catboost|xgboost; then run ml.export
```

## Where things are
- `ml/download.py`: public data into `data/` (not committed)
- `ml/features.py`: cleaning and features, used by both training and the app
- `ml/models.py`: one wrapper per library; `ml/train.py`: training, testing, reports in `models/*.json`
- `ml/export.py`: lookup files the app needs in `models/`
- `app/predict.py`: loads models and prices requests; `app/main.py`: API
- `static/index.html`: the whole UI; `reference/`: LTL quote tables, rail area names, origin names

## Rules
- Use `./python.sh`, not `.venv/bin/python`: without it XGBoost cannot load on a Mac and the app quietly uses only CatBoost.
- Keep every model file under 50 MB. GitHub refuses files over 100 MB.
- Test on later dates than the training data, never a random split: prices drift and lanes repeat.
- Features may only use prices up to the cutoff (date minus `weeks_ahead`). A test checks this.
- Choose settings on the tuning dates, not the test dates. Always report the no-model guess beside the model.
- Never invent shipments. LTL is a lookup in published quotes and must not be called a prediction.
- Do not use the "Spotter" freight dataset found on GitHub: it looks like a hiring test and no licence was found.
- After retraining, update the accuracy tables in README.md. The page reads its numbers from `models/*.json`.
- If a library cannot load, the app must still start with the other one.
- Support Python 3.9: use `Optional[X]` and `List[X]`, not `X | None`.
- Design: Apple style, see `../AGENTS.md`. Colours are variables at the top of `static/index.html`.
