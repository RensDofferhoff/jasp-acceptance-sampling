"""Shared QML coercion, formula parsing, formatting, and theme-free VL6 plot helpers."""

from __future__ import annotations

import math
from typing import Any, Sequence

import altair as alt
import numpy as np
import polars as pl

import jasp


def unwrap_qml(val: Any) -> Any:
    """Unwrap Qt QML option envelopes and NEO wire float sentinels."""
    if isinstance(val, dict):
        if "$jaspFloat" in val and len(val) == 1:
            tag = str(val["$jaspFloat"]).strip().lower()
            if tag in ("inf", "+inf", "infinity", "+infinity"):
                return float("inf")
            if tag in ("-inf", "-infinity"):
                return float("-inf")
            if tag == "nan":
                return float("nan")
        if "value" in val and ("types" in val or "optionKey" in val):
            return unwrap_qml(val["value"])
    return val


def unwrap_dict(data: Any) -> Any:
    """Shallow-unwrap a mapping of QML option envelopes."""
    if not isinstance(data, dict):
        return data
    return {k: unwrap_qml(v) for k, v in data.items()}


def coerce_str(val: Any, default: str = "") -> str:
    """Coerce QML string, 1-element list, or envelope into a plain str."""
    v = unwrap_qml(val)
    if v is None:
        return default
    if isinstance(v, list):
        return str(unwrap_qml(v[0])) if v else default
    return str(v)


def coerce_bool(val: Any, default: bool = False) -> bool:
    v = unwrap_qml(val)
    if v is None:
        return default
    if isinstance(v, list):
        v = unwrap_qml(v[0]) if v else None
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    s = str(v).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no", ""):
        return False
    return bool(v)


def parse_formula(val: Any, default: float = 0.0, name: str = "value") -> float:
    """Safely evaluate a QML numeric or FormulaField expression."""
    v = unwrap_qml(val)
    if isinstance(v, list):
        v = unwrap_qml(v[0]) if v else None
    if v is None or v == "":
        return float(default)
    if isinstance(v, bool):
        raise ValueError(f"Option '{name}' must be numeric, got boolean.")
    if isinstance(v, (int, float)):
        return float(v)
    return float(jasp.parse_formula_num(v, default, name))


def coerce_int(val: Any, default: int = 0) -> int:
    v = unwrap_qml(val)
    if isinstance(v, list):
        v = unwrap_qml(v[0]) if v else None
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        fv = float(v)
        return int(round(fv)) if math.isfinite(fv) else default
    return int(round(parse_formula(v, float(default))))


def coerce_float(val: Any, default: float = 0.0) -> float:
    return parse_formula(val, default)


def coerce_str_list(val: Any) -> list[str]:
    v = unwrap_qml(val)
    if v is None or v == "":
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, list):
        out: list[str] = []
        for item in v:
            u = unwrap_qml(item)
            if isinstance(u, str) and u:
                out.append(u)
            elif isinstance(u, list):
                for sub in u:
                    su = unwrap_qml(sub)
                    if isinstance(su, str) and su:
                        out.append(su)
        return out
    return [str(v)]


def make_footnotes(items: Sequence[str | jasp.Footnote | None]) -> list[jasp.Footnote]:
    out: list[jasp.Footnote] = []
    idx = 0
    for item in items:
        if item is None:
            continue
        if isinstance(item, jasp.Footnote):
            out.append(item)
            continue
        text = str(item).strip()
        if text:
            idx += 1
            out.append(jasp.Footnote(id=f"fn_{idx}", text=text))
    return out


def format_quality(value: float) -> str:
    """Format a quality proportion/percentage retaining up to 6 significant digits (matching Classic R)."""
    if not math.isfinite(value):
        return str(value)
    # Match R's format(value, digits = 6, scientific = FALSE, trim = TRUE)
    s = f"{value:.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def is_whole_number(x: float, tol: float | None = None) -> bool:
    if not math.isfinite(x):
        return False
    if tol is None:
        tol = math.sqrt(np.finfo(np.float64).eps)
    return abs(x - round(x)) < tol


def safe_domain(vals: Sequence[float], *, min_span: float = 1e-6, pad_zero: bool = False) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return [0.0, 1.0]
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if pad_zero:
        lo = min(0.0, lo)
    if hi - lo < min_span:
        if pad_zero and lo == 0.0 and hi == 0.0:
            return [0.0, 1.0]
        pad = max(min_span, abs(lo) * 0.05 + 0.5)
        lo = max(0.0, lo - pad) if pad_zero else lo - pad
        hi = hi + pad
    return [lo, hi]


def build_plan_curve_chart(
    x_vals: Sequence[float],
    y_vals: Sequence[float],
    *,
    x_title: str,
    y_title: str,
    x_field: str = "pd",
    y_field: str = "value",
    hlines: Sequence[tuple[float, str]] | None = None,
    vlines: Sequence[tuple[float, str]] | None = None,
    y_zero: bool = False,
    y_domain: Sequence[float] | None = None,
) -> alt.LayerChart:
    """Theme-free Vega-Lite v6 curve with points + dashed line (matching Classic OC/AOQ/ATI/ASN style)."""
    xa = np.asarray(x_vals, dtype=np.float64)
    ya = np.asarray(y_vals, dtype=np.float64)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa = xa[mask]
    ya = ya[mask]

    df = pl.DataFrame({x_field: xa.tolist(), y_field: ya.tolist()})
    x_dom = safe_domain(xa.tolist() + ([v[0] for v in vlines] if vlines else []), min_span=1e-9)
    if y_domain is not None:
        y_dom = [float(y_domain[0]), float(y_domain[1])]
    else:
        y_all = ya.tolist() + ([h[0] for h in hlines] if hlines else [])
        y_dom = safe_domain(y_all, min_span=1e-9, pad_zero=y_zero)

    x_enc = alt.X(
        f"{x_field}:Q",
        title=x_title,
        scale=alt.Scale(domain=x_dom, nice=True),
    )
    y_enc = alt.Y(
        f"{y_field}:Q",
        title=y_title,
        scale=alt.Scale(domain=y_dom, nice=True, zero=y_zero),
    )

    line_layer = (
        alt.Chart(df)
        .mark_line(strokeDash=[5, 3], strokeWidth=1.8, clip=True)
        .encode(x=x_enc, y=y_enc)
    )
    point_layer = (
        alt.Chart(df)
        .mark_point(filled=True, size=36, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            tooltip=[
                alt.Tooltip(f"{x_field}:Q", title=x_title, format=".4f"),
                alt.Tooltip(f"{y_field}:Q", title=y_title, format=".4f"),
            ],
        )
    )
    layers: list[alt.Chart] = [line_layer, point_layer]

    if hlines:
        x_mid = 0.5 * (x_dom[0] + x_dom[1])
        for y_ref, lbl in hlines:
            if not math.isfinite(y_ref):
                continue
            hdf = pl.DataFrame({"y_ref": [float(y_ref)], "x_lbl": [float(x_mid)], "lbl": [str(lbl)]})
            layers.append(
                alt.Chart(hdf)
                .mark_rule(strokeDash=[2, 2], strokeWidth=1.3, clip=True)
                .encode(y=alt.Y("y_ref:Q", title=y_title))
            )
            if lbl:
                layers.append(
                    alt.Chart(hdf)
                    .mark_text(dy=-8, fontSize=11, fontWeight="bold", clip=True)
                    .encode(
                        x=alt.X("x_lbl:Q", title=x_title),
                        y=alt.Y("y_ref:Q", title=y_title),
                        text=alt.Text("lbl:N"),
                    )
                )

    if vlines:
        y_top = y_dom[1] * 0.96 if y_dom[1] > y_dom[0] else y_dom[1]
        for x_ref, lbl in vlines:
            if not math.isfinite(x_ref):
                continue
            vdf = pl.DataFrame({"x_ref": [float(x_ref)], "y_lbl": [float(y_top)], "lbl": [str(lbl)]})
            layers.append(
                alt.Chart(vdf)
                .mark_rule(strokeDash=[4, 4], strokeWidth=1.2, opacity=0.75, clip=True)
                .encode(x=alt.X("x_ref:Q", title=x_title))
            )
            if lbl:
                layers.append(
                    alt.Chart(vdf)
                    .mark_text(dx=4, dy=4, align="left", baseline="top", fontSize=11, clip=True)
                    .encode(
                        x=alt.X("x_ref:Q", title=x_title),
                        y=alt.Y("y_lbl:Q", title=y_title),
                        text=alt.Text("lbl:N"),
                    )
                )

    return alt.layer(*layers)
