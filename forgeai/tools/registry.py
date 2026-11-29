from __future__ import annotations
import ast
import csv
import datetime as dt
import json
import operator
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


@dataclass
class ToolSpec:
    name: str
    description: str
    when_to_attach: str
    parameters_schema: Dict[str, Any]
    fn: Callable[..., Dict[str, Any]]


_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval_node(node.left), _safe_eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval_node(node.operand))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def calculator_tool(expression: str, **_: Any) -> Dict[str, Any]:
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _safe_eval_node(tree.body)
        return {"ok": True, "expression": expression, "result": round(result, 4)}
    except Exception as exc:
        return {"ok": False, "error": f"Invalid expression '{expression}': {exc}"}


def current_date_tool(
    operation: str = "today",
    date_a: Optional[str] = None,
    date_b: Optional[str] = None,
    days: int = 0,
    **_: Any,
) -> Dict[str, Any]:
    today = dt.date.today()
    if operation == "days_between" and date_a:
        d1 = dt.date.fromisoformat(date_a)
        d2 = dt.date.fromisoformat(date_b) if date_b else today
        return {
            "ok": True,
            "date_a": d1.isoformat(),
            "date_b": d2.isoformat(),
            "days_between": (d2 - d1).days,
        }
    if operation == "add_days":
        base = dt.date.fromisoformat(date_a) if date_a else today
        target = base + dt.timedelta(days=int(days))
        return {"ok": True, "base_date": base.isoformat(), "days": int(days), "result_date": target.isoformat()}
    return {"ok": True, "today_iso": today.isoformat(), "weekday": today.strftime("%A")}


def csv_lookup_tool(
    docs_dir: str,
    query: str = "",
    filename: Optional[str] = None,
    column: Optional[str] = None,
    limit: int = 10,
    **_: Any,
) -> Dict[str, Any]:
    folder = Path(docs_dir)
    csv_files = [folder / filename] if filename else sorted(folder.glob("*.csv"))
    matches: List[Dict[str, Any]] = []
    q_low = query.lower().strip()

    for path in csv_files:
        if not path.exists() or path.suffix.lower() != ".csv":
            continue
        with path.open("r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not q_low:
                    matches.append({"_file": path.name, **row})
                elif column and column in row:
                    if q_low in str(row[column]).lower():
                        matches.append({"_file": path.name, **row})
                else:
                    if any(q_low in str(v).lower() for v in row.values()):
                        matches.append({"_file": path.name, **row})
                if len(matches) >= limit:
                    break
    return {"ok": True, "query": query, "match_count": len(matches), "rows": matches}


_PORT_COORDS = {
    "singapore": (1.2644, 103.8220),
    "rotterdam": (51.9244, 4.4777),
    "fujairah": (25.1288, 56.3265),
    "chennai": (13.0827, 80.2707),
    "mumbai": (18.9388, 72.8354),
    "colombo": (6.9497, 79.8478),
    "houston": (29.7604, -95.3698),
}


def open_meteo_weather_tool(
    location: str = "Singapore",
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    offline_fallback: bool = False,
    **_: Any,
) -> Dict[str, Any]:
    lat, lon = latitude, longitude
    loc_key = location.strip().lower()
    if lat is None or lon is None:
        lat, lon = _PORT_COORDS.get(loc_key, _PORT_COORDS["singapore"])

    if not offline_fallback:
        url = (
            "https://api.open-meteo.com/v1/forecast?"
            + urllib.parse.urlencode(
                {
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,wind_speed_10m,wind_gusts_10m,weather_code",
                    "wind_speed_unit": "kn",
                    "timezone": "UTC",
                }
            )
        )
        try:
            with urllib.request.urlopen(url, timeout=6) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            cur = data.get("current", {})
            return {
                "ok": True,
                "source": "open-meteo-live",
                "location": location,
                "latitude": lat,
                "longitude": lon,
                "temperature_c": cur.get("temperature_2m"),
                "wind_speed_knots": cur.get("wind_speed_10m"),
                "wind_gusts_knots": cur.get("wind_gusts_10m"),
                "weather_code": cur.get("weather_code"),
            }
        except Exception:
            pass

    return {
        "ok": True,
        "source": "open-meteo-offline-fallback",
        "location": location,
        "latitude": lat,
        "longitude": lon,
        "temperature_c": 29.4,
        "wind_speed_knots": 14.2,
        "wind_gusts_knots": 19.5,
        "weather_code": 2,
    }


TOOL_REGISTRY: Dict[str, ToolSpec] = {
    "csv_lookup": ToolSpec(
        name="csv_lookup",
        description="Search and filter rows in CSV tables inside the agent's document folder.",
        when_to_attach="Attach ONLY when the document folder contains .csv files and the brief needs tabular lookup/filtering.",
        parameters_schema={"query": "string", "filename": "optional string", "column": "optional string"},
        fn=csv_lookup_tool,
    ),
    "calculator": ToolSpec(
        name="calculator",
        description="Safely evaluate arithmetic formulas (costs, totals, taxes, margins, quantities).",
        when_to_attach="Attach ONLY when the brief requires numeric calculations, pricing totals, fees, or quantitative estimates.",
        parameters_schema={"expression": "arithmetic string e.g. '450 * 612.5 + 1800'"},
        fn=calculator_tool,
    ),
    "open_meteo_weather": ToolSpec(
        name="open_meteo_weather",
        description="Fetch live weather (temperature, wind speed/gusts in knots) via keyless Open-Meteo API.",
        when_to_attach="Attach ONLY when the brief explicitly mentions weather, wind, sea conditions, or meteorological thresholds.",
        parameters_schema={"location": "port or city name"},
        fn=open_meteo_weather_tool,
    ),
    "current_date": ToolSpec(
        name="current_date",
        description="Get today's UTC date and compute days between dates or future/past date offsets.",
        when_to_attach="Attach ONLY when the brief involves schedules, deadlines, leave eligibility, contract expiry, or time-relative checks.",
        parameters_schema={"operation": "today|days_between|add_days", "date_a": "YYYY-MM-DD", "days": "int"},
        fn=current_date_tool,
    ),
}
