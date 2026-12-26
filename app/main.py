from datetime import date as Date
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import live, places, predict

STATIC = Path(__file__).resolve().parent.parent / "static"
app = FastAPI(title="Freight Cost")


class Truck(BaseModel):
    start: str
    end: str
    date: Date
    equipment: Literal["reefer", "van", "flatbed"] = "reefer"
    miles: Optional[float] = Field(None, ge=1, le=4000, allow_inf_nan=False)


class Ltl(BaseModel):
    miles: float = Field(ge=1, le=6000, allow_inf_nan=False)
    pounds: float = Field(ge=1, le=20000, allow_inf_nan=False)


class Rail(BaseModel):
    origin: str
    destination: str
    date: Date
    mode: Literal["carload", "intermodal"]
    commodity: str
    car_type: str
    owner: Literal["P", "R", "T"] = "P"
    hazard: bool = False
    carloads: int = Field(1, ge=1, le=150)
    tons: float = Field(gt=0, allow_inf_nan=False)
    miles: Optional[float] = Field(None, ge=1, le=6000, allow_inf_nan=False)


def answer(price, body: BaseModel) -> dict:
    try:
        return price(**body.model_dump())
    except predict.BadRequest as error:
        raise HTTPException(422, str(error))


@app.get("/")
def page():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/developer")
def developer_page():
    return FileResponse(STATIC / "developer.html", headers={"Cache-Control": "no-cache"})


@app.get("/static/{name}")
def shared_file(name: Literal["style.css", "shared.js", "architecture.svg", "architecture-phone.svg"]):
    return FileResponse(STATIC / name, headers={"Cache-Control": "no-cache"})


@app.get("/api/options")
def options():
    return predict.options()


@app.get("/api/places")
def find_places(q: str = Query(max_length=80)):
    return places.search(q)


@app.get("/api/trip")
def trip(start: str, end: str):
    try:
        return predict.trip(start, end)
    except predict.BadRequest as error:
        raise HTTPException(422, str(error))


@app.get("/api/live")
def live_quote(start: str, end: str, date: Date):
    try:
        return live.quote(start, end, date)
    except live.NoQuote as error:
        raise HTTPException(503, str(error))


@app.get("/api/developer")
def developer():
    return predict.developer()


@app.get("/api/health")
def health():
    return predict.health()


@app.get("/api/proof/{kind}.csv")
def proof(kind: Literal["truck", "rail"]):
    """Every test prediction beside the real price. Stored compressed; the browser unpacks it."""
    return FileResponse(predict.FOLDER / f"proof_{kind}.csv.gz", media_type="text/csv",
                        headers={"Content-Encoding": "gzip",
                                 "Content-Disposition": f'attachment; filename="freight-cost-{kind}-test.csv"'})


@app.post("/api/truck")
def truck(body: Truck):
    return answer(lambda date, **rest: predict.truck(day=date, **rest), body)


@app.post("/api/ltl")
def ltl(body: Ltl):
    return answer(predict.ltl, body)


@app.post("/api/rail")
def rail(body: Rail):
    return answer(lambda date, **rest: predict.rail(day=date, **rest), body)
