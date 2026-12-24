from datetime import date as Date
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import predict

PAGE = Path(__file__).resolve().parent.parent / "static" / "index.html"
app = FastAPI(title="Freight Cost")


class Truck(BaseModel):
    origin: str
    destination: str
    date: Date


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
    return FileResponse(PAGE, headers={"Cache-Control": "no-cache"})


@app.get("/api/options")
def options():
    return predict.options()


@app.get("/api/accuracy")
def accuracy():
    return predict.accuracy()


@app.post("/api/truck")
def truck(body: Truck):
    return answer(lambda origin, destination, date: predict.truck(origin, destination, date), body)


@app.post("/api/ltl")
def ltl(body: Ltl):
    return answer(predict.ltl, body)


@app.post("/api/rail")
def rail(body: Rail):
    return answer(lambda date, **rest: predict.rail(day=date, **rest), body)
