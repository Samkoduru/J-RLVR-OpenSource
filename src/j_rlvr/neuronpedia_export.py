"""Lightweight, self-contained, Neuronpedia-*style* local trace viewer for
J-Space data (`LayerConceptDistribution`/`ConceptTraceStep`).

This is NOT a real integration with the hosted Neuronpedia API
(neuronpedia.org/api-doc), which requires an account API key and conformance
to their SAE-feature data model -- a mismatch for our per-position/per-layer
Jacobian-lens concept distributions. Real Neuronpedia upload is a possible
future enhancement, not implemented here.

Everything in this module writes a single local file (HTML or JSON) with zero
network calls, zero external accounts, and (for the HTML export) zero
external JS/CSS -- only inline <style> and plain HTML tables/<details>
elements.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from j_rlvr.types import ConceptTraceStep, LayerConceptDistribution

SCHEMA_VERSION = "1"

Row = dict[int, LayerConceptDistribution]


def _row_position(row: Row) -> int | None:
    """A row's position is shared by every LayerConceptDistribution in it (by
    construction) -- recover it from any entry, or None for an empty row."""
    for dist in row.values():
        return dist.position
    return None


def _rows_from_analysis(analysis: dict[int, list[LayerConceptDistribution]]) -> list[Row]:
    """Pure pivot: position-major rows, each mapping layer -> LayerConceptDistribution
    for that position (a layer missing a given position is simply absent from
    that row's dict). Rows sorted by position ascending. No I/O.
    """
    positions = sorted({dist.position for dists in analysis.values() for dist in dists})
    rows: list[Row] = []
    for pos in positions:
        row: Row = {}
        for layer, dists in analysis.items():
            for dist in dists:
                if dist.position == pos:
                    row[layer] = dist
                    break
        rows.append(row)
    return rows


def _rows_from_trace_steps(steps: list[ConceptTraceStep]) -> list[Row]:
    """Same pivot, for the streaming/demo trace shape (list[ConceptTraceStep]).
    Row order here is step order (list order), not absolute token position,
    since that's what ConceptTraceStep tracks.
    """
    return [dict(step.layer_traces) for step in steps]


def _layers_from_rows(rows: list[Row]) -> list[int]:
    layers: set[int] = set()
    for row in rows:
        layers.update(row.keys())
    return sorted(layers)


def _pivot(
    source: dict[int, list[LayerConceptDistribution]] | list[ConceptTraceStep],
) -> tuple[str, list[Row], list[int]]:
    """Dispatch on `source`'s shape. Returns (kind, rows, layers)."""
    if isinstance(source, dict):
        rows = _rows_from_analysis(source)
        return "analysis", rows, _layers_from_rows(rows)
    rows = _rows_from_trace_steps(source)
    return "trace_steps", rows, _layers_from_rows(rows)


def render_html_table(
    rows: list[Row],
    layers: list[int],
    title: str = "J-Space Trace",
    top_k: int = 5,
) -> str:
    """Pure function: returns a complete standalone HTML document string (rows
    = positions/steps, columns = tracked layers). Each cell shows the top-1
    token + probability; wrapping the cell body in <details><summary> exposes
    the remaining top_k-1 tokens with their probabilities and the position's
    entropy on click -- plain HTML5, no JS, no external CSS/CDN.
    """
    header_cells = "".join(f"<th>L{layer}</th>" for layer in layers)
    body_rows = []
    for i, row in enumerate(rows):
        position = _row_position(row)
        row_label = position if position is not None else i
        cells = []
        for layer in layers:
            dist = row.get(layer)
            if dist is None:
                cells.append("<td>&mdash;</td>")
                continue
            top_tokens = dist.top_tokens[:top_k]
            top1_tok, top1_prob = top_tokens[0] if top_tokens else ("", 0.0)
            summary = f"{html.escape(top1_tok)} ({top1_prob:.3f})"
            rest = "".join(
                f"<li>{html.escape(tok)}: {prob:.3f}</li>" for tok, prob in top_tokens[1:]
            )
            cells.append(
                "<td><details><summary>"
                f"{summary}</summary><ul>{rest}</ul>"
                f"<div class='meta'>entropy={dist.entropy:.3f}</div>"
                "</details></td>"
            )
        body_rows.append(f"<tr><th>{row_label}</th>{''.join(cells)}</tr>")

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: monospace; font-size: 13px; margin: 1.5em; }}
  table {{ border-collapse: collapse; }}
  th, td {{ border: 1px solid #ccc; padding: 4px 8px; vertical-align: top; }}
  th {{ background: #f0f0f0; text-align: left; }}
  .meta {{ color: #666; font-size: 11px; }}
  ul {{ margin: 4px 0; padding-left: 1.2em; }}
</style>
</head>
<body>
<h2>{html.escape(title)}</h2>
<p class="meta">Rows = position/step, columns = tracked layer. Click a cell to expand.</p>
<table>
<thead><tr><th>pos</th>{header_cells}</tr></thead>
<tbody>
{"".join(body_rows)}
</tbody>
</table>
</body>
</html>
"""


def analysis_to_json_dict(
    source: dict[int, list[LayerConceptDistribution]] | list[ConceptTraceStep],
) -> dict[str, Any]:
    """Pure function: {"schema_version": "1", "kind": "analysis" | "trace_steps",
    "layers": [...], "rows": [{"position_or_step": int, "cells": {layer:
    {"top_tokens": [[tok, prob], ...], "entropy": float, "top1_prob": float}}}]}.
    """
    kind, rows, layers = _pivot(source)
    json_rows = []
    for i, row in enumerate(rows):
        position = _row_position(row)
        cells = {
            str(layer): {
                "top_tokens": [list(t) for t in dist.top_tokens],
                "entropy": dist.entropy,
                "top1_prob": dist.top1_prob,
            }
            for layer, dist in row.items()
        }
        row_position = position if position is not None else i
        json_rows.append({"position_or_step": row_position, "cells": cells})
    return {"schema_version": SCHEMA_VERSION, "kind": kind, "layers": layers, "rows": json_rows}


def export_neuronpedia_style_html(
    source: dict[int, list[LayerConceptDistribution]] | list[ConceptTraceStep],
    output_path: str | Path,
    title: str = "J-Space Trace",
    top_k: int = 5,
) -> Path:
    """Dispatches on `source`'s shape, pivots, renders via render_html_table,
    writes to `output_path` (creating parent dirs), and returns the path."""
    _kind, rows, layers = _pivot(source)
    html_doc = render_html_table(rows, layers, title=title, top_k=top_k)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path


def export_neuronpedia_style_json(
    source: dict[int, list[LayerConceptDistribution]] | list[ConceptTraceStep],
    output_path: str | Path,
) -> Path:
    """Same dispatch, writes analysis_to_json_dict(source) as indented JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(analysis_to_json_dict(source), indent=2), encoding="utf-8")
    return output_path
