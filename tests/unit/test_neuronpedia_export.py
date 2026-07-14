from __future__ import annotations

import json

from j_rlvr import neuronpedia_export as npexport
from j_rlvr.types import ConceptTraceStep, LayerConceptDistribution


def _dist(
    layer: int, position: int, top_tokens: list[tuple[str, float]]
) -> LayerConceptDistribution:
    return LayerConceptDistribution(
        layer=layer,
        position=position,
        top_tokens=top_tokens,
        entropy=0.42,
        top1_prob=top_tokens[0][1],
    )


def _sample_analysis() -> dict[int, list[LayerConceptDistribution]]:
    return {
        10: [_dist(10, 0, [("for", 0.8), ("while", 0.1)]), _dist(10, 1, [("i", 0.5), ("j", 0.2)])],
        11: [_dist(11, 0, [("loop", 0.6), ("range", 0.2)])],
    }


def _sample_trace_steps() -> list[ConceptTraceStep]:
    return [
        ConceptTraceStep(
            step_index=0,
            token_id=1,
            token_str="for",
            layer_traces={10: _dist(10, 0, [("for", 0.8)])},
        ),
        ConceptTraceStep(
            step_index=1,
            token_id=2,
            token_str="i",
            layer_traces={10: _dist(10, 1, [("i", 0.5)])},
        ),
    ]


def test_rows_from_analysis_pivot():
    rows = npexport._rows_from_analysis(_sample_analysis())
    assert len(rows) == 2  # positions 0 and 1
    assert npexport._row_position(rows[0]) == 0
    assert npexport._row_position(rows[1]) == 1
    assert 11 not in rows[1]  # layer 11 has no distribution at position 1


def test_rows_from_trace_steps_pivot():
    rows = npexport._rows_from_trace_steps(_sample_trace_steps())
    assert len(rows) == 2
    assert rows[0][10].top_tokens[0][0] == "for"
    assert rows[1][10].top_tokens[0][0] == "i"


def test_render_html_table_contains_expected_tokens_and_no_external_resources():
    rows = npexport._rows_from_analysis(_sample_analysis())
    layers = npexport._layers_from_rows(rows)
    doc = npexport.render_html_table(rows, layers, title="test trace")
    assert "for" in doc
    assert "0.800" in doc
    assert "loop" in doc
    assert "<script src=" not in doc
    assert "cdn." not in doc
    assert "http://" not in doc and "https://" not in doc


def test_render_html_table_escapes_token_text():
    rows = [{0: _dist(0, 0, [("<script>", 0.9)])}]
    doc = npexport.render_html_table(rows, [0])
    assert "<script>" not in doc
    assert "&lt;script&gt;" in doc


def test_export_html_writes_file(tmp_path):
    out = npexport.export_neuronpedia_style_html(
        _sample_analysis(), tmp_path / "sub" / "trace.html"
    )
    assert out.exists()
    text = out.read_text()
    assert "for" in text


def test_export_html_dispatches_from_trace_steps(tmp_path):
    out = npexport.export_neuronpedia_style_html(_sample_trace_steps(), tmp_path / "trace.html")
    text = out.read_text()
    assert "for" in text and "i" in text


def test_export_json_round_trips(tmp_path):
    out = npexport.export_neuronpedia_style_json(_sample_analysis(), tmp_path / "trace.json")
    data = json.loads(out.read_text())
    assert data["schema_version"] == "1"
    assert data["kind"] == "analysis"
    assert set(data["layers"]) == {10, 11}
    assert len(data["rows"]) == 2
    assert data["rows"][0]["cells"]["10"]["top_tokens"][0] == ["for", 0.8]


def test_analysis_to_json_dict_trace_steps_kind():
    data = npexport.analysis_to_json_dict(_sample_trace_steps())
    assert data["kind"] == "trace_steps"
    assert data["rows"][0]["position_or_step"] == 0
