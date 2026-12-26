"""Draws the architecture diagram, wide for computers and tall for phones.

The files work on their own, so the README, the app and a website can all use them.
Run: ./python.sh docs/draw_architecture.py      (writes static/architecture*.svg)
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "static"
STYLE = """<style>
.bg{fill:#fff}.box{fill:#f5f5f7}.key{fill:#4f4bd1}.t{fill:#1d1d1f;font-weight:600;font-size:15px}
.s{fill:#6e6e73;font-size:12.5px}.h{fill:#6e6e73;font-weight:600;font-size:13px}.key~.t{fill:#fff}.key~.s{fill:#e6e5ff}
.a{stroke:#8e8e93;stroke-width:1.5;fill:none}.p{fill:#8e8e93}.dash{stroke-dasharray:4 4}
@media(prefers-color-scheme:dark){.bg{fill:#1c1c1e}.box{fill:#2c2c2e}.t{fill:#f5f5f7}.s,.h{fill:#a1a1a6}}
text{font-family:system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif}</style>"""
# Each row is a stage: (heading, [(title, line 1, line 2, is the main box)])
BUILD = ("Build: run by hand when new data arrives", [
    ("Public data", "USDA truck prices, federal", "rail records, diesel prices", False),
    ("Clean and prepare", "Drops bad rows. Uses only", "prices known at the time", False),
    ("Train and test", "Learns from old dates,", "scored on newer ones", False),
    ("Saved models", "XGBoost and CatBoost files", "with their test reports", True)])
USE = ("Use: every time someone asks for a price", [
    ("Web pages", "Estimate and Developer,", "plain HTML and JavaScript", False),
    ("API", "FastAPI checks the request", "and finds both places", False),
    ("Prediction", "Prices the route, or blends", "the nearest known ones", True),
    ("Answer", "Price, likely range and the", "test error behind it", False)])
LIVE = ("Warp live quote", "Shown beside the estimate,", "never mixed into it", False)
W, H = 200, 92


def box(x, y, item, width=W):
    title, one, two, key = item
    return (f'<g><rect class="{"key" if key else "box"}" x="{x}" y="{y}" width="{width}" height="{H}" rx="16"/>'
            f'<text class="t" x="{x + 16}" y="{y + 29}">{title}</text><text class="s" x="{x + 16}" y="{y + 51}">{one}</text>'
            f'<text class="s" x="{x + 16}" y="{y + 69}">{two}</text></g>')


def arrow(x1, y1, x2, y2, dashed=False):
    """A straight line with a small head, going right or down."""
    head = (f"M{x2 - 7} {y2 - 5}L{x2} {y2}L{x2 - 7} {y2 + 5}" if y1 == y2 else f"M{x2 - 5} {y2 - 7}L{x2} {y2}L{x2 + 5} {y2 - 7}")
    return f'<path class="a{" dash" if dashed else ""}" d="M{x1} {y1}L{x2} {y2}"/><path class="a" d="{head}"/>'


def picture(width, height, parts):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="Architecture. '
            'Build: public data is cleaned, used to train and test, and saved as models. Use: web pages call the API, which asks '
            f'the saved models for a price. A live quote from Warp is shown beside it.">{STYLE}'
            f'<rect class="bg" width="{width}" height="{height}" rx="18"/>{"".join(parts)}</svg>\n')


def wide():
    gap, left, parts = 28, 24, []
    x = [left + i * (W + gap) for i in range(4)]
    for (heading, items), y in ((BUILD, 52), (USE, 226)):
        parts.append(f'<text class="h" x="{left}" y="{y - 18}">{heading}</text>')
        parts += [box(x[i], y, item) for i, item in enumerate(items)]
        parts += [arrow(x[i] + W + 5, y + H / 2, x[i + 1] - 5, y + H / 2) for i in range(3)]
    # Saved models feed the prediction box.
    middle, drop = x[3] + W / 2, 52 + H
    parts.append(f'<path class="a" d="M{middle} {drop + 5}V{drop + 22}Q{middle} {drop + 34} {middle - 12} {drop + 34}H{x[2] + W / 2 + 12}'
                 f'Q{x[2] + W / 2} {drop + 34} {x[2] + W / 2} {drop + 46}V221"/>'
                 f'<path class="a" d="M{x[2] + W / 2 - 5} 214L{x[2] + W / 2} 221L{x[2] + W / 2 + 5} 214"/>')
    parts += [box(x[1], 362, LIVE), arrow(x[1] + W / 2, 226 + H + 5, x[1] + W / 2, 357, True)]
    return picture(x[3] + W + left, 478, parts)


def tall():
    width, left, step, parts, y = 300, 20, H + 26, [], 46
    for heading, items in (BUILD, USE):
        parts.append(f'<text class="h" x="{left}" y="{y - 16}">{heading}</text>')
        for i, item in enumerate(items):
            parts.append(box(left, y, item, width - 2 * left))
            if i < 3:
                parts.append(arrow(width / 2, y + H + 4, width / 2, y + step - 4))
            y += step
        y += 26
    parts.append(f'<text class="h" x="{left}" y="{y - 16}">Also asked for truckloads</text>{box(left, y, LIVE, width - 2 * left)}')
    return picture(width, y + H + 20, parts)


(OUT / "architecture.svg").write_text(wide())
(OUT / "architecture-phone.svg").write_text(tall())
