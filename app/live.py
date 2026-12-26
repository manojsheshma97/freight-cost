"""Live truckload quotes from Warp, a freight broker with a free public quote service.

Only the two ZIP codes and the pickup date are sent. Asking for a quote books nothing.
Guide: https://www.wearewarp.com/freight-api (no key, 60 quotes an hour)
"""
import time
from datetime import date as Date
from datetime import timedelta

import httpx

from app import places

QUOTES = "https://www.wearewarp.com/api/v1/ftl/quote"
SITE = "https://www.wearewarp.com/"
# A full 53-foot trailer: 26 pallets, 39,000 lb.
LOAD = {"pallets": 26, "weight_lbs_per_pallet": 1500}
KEEP_SECONDS = 3600
kept = {}


class NoQuote(Exception):
    """There is no live quote. The message is shown to the user."""


def quote(start: str, end: str, day: Date) -> dict:
    if not (places.find(start) and places.find(end)):
        raise NoQuote("Choose both places from the list.")
    # Quotes cannot start in the past, and carriers need a day's notice.
    day = max(day, Date.today() + timedelta(days=1))
    trip = (places.zip_code(start), places.zip_code(end), str(day))
    if trip in kept and time.time() - kept[trip][0] < KEEP_SECONDS:
        return kept[trip][1]
    try:
        reply = httpx.post(QUOTES, timeout=30, json={
            "origin_zip": trip[0], "destination_zip": trip[1], "pickup_date": trip[2], **LOAD})
    except httpx.HTTPError:
        raise NoQuote("Warp could not be reached. Check your internet connection and try again.")
    if reply.status_code == 429:
        raise NoQuote("The free limit of 60 live quotes an hour is used up. Try again later.")
    try:
        body = reply.json()
        price = float(body["price_usd"])
        if reply.status_code != 200 or body["currency"] != "USD" or price <= 0:
            raise ValueError
        link = str(body.get("booking_url", ""))
        result = {"total": round(price), "days": body.get("transit_days"), "date": trip[2],
                  "firm": body.get("quote_tier") == "firm", "from_zip": trip[0], "to_zip": trip[1],
                  "link": link if link.startswith(SITE) else SITE}
    except (ValueError, KeyError, TypeError):
        raise NoQuote("Warp has no live quote for this trip and date.")
    kept[trip] = (time.time(), result)
    return result
