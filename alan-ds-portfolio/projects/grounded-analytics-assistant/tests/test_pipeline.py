import json

import pytest

from grounded_assistant.benchmark import expected_metric
from grounded_assistant.contracts import CATEGORIES
from grounded_assistant.pipeline import build_pipeline, run, write_artifacts


def test_benchmark_contract_and_coverage(assets):
    cases = assets.cases
    assert 150 <= len(cases) <= 250
    assert {c["category"] for c in cases} == set(CATEGORIES)
    assert {c["split"] for c in cases} == {"dev", "test"}
    assert all(c["expected_behaviour"] == "answer" for c in cases if c["expected_numbers"])


def test_every_expected_number_matches_the_sql_tool(assets):
    """Benchmark answers come from pandas; the tool from SQL. They must agree on every case."""
    checked = 0
    for c in assets.cases:
        for call in c["expected_sql"] or []:
            if call["template"] not in ("metric_by_site_period", "metric_by_region_period"):
                continue
            p = call["params"]
            r = assets.tool.run(call["template"], p, "finance")
            e = expected_metric(assets.tables, p["metric"], p["start_date"], p["end_date"],
                                site=p.get("site_id"), region=p.get("region"))
            assert r.rows[0]["value"] == pytest.approx(e["value"], rel=1e-9)
            checked += 1
    assert checked >= 60


def test_no_label_or_truth_leakage_into_the_assistant(assets, cfg):
    """The assistant sees questions only: benchmark answers, references and notes never enter its index."""
    a = build_pipeline("hybrid", assets, cfg)
    texts = " ".join(p.text for p in a.passages)
    assert "expected_numbers" not in texts and "reference_passage_ids" not in texts
    assert all(not p.doc_id.startswith(("WIKI-", "DEF-NET-SALES")) for p in a.passages)
    a.close()


def test_end_to_end_run_writes_versioned_artifacts(tmp_path, assets, make_cfg, labels_path):
    cfg = make_cfg(evaluation={"pipelines": ["template", "hybrid", "hybrid_unguarded"], "n_boot": 199})
    res = run(cfg, labels_path=labels_path, assets=assets)
    run_dir = write_artifacts(res, tmp_path, assets.cases)
    for f in ("results.json", "report.html", "report.md", "case_results.csv", "audit_log.jsonl",
              "failure_taxonomy.csv", "accuracy_by_pipeline.png", "benchmark.jsonl", "corpus_manifest.csv"):
        assert (run_dir / f).exists(), f
    assert (tmp_path / "LATEST").read_text() == res["run_id"]
    saved = json.loads((run_dir / "results.json").read_text())
    assert saved["pipelines"]["hybrid"]["summary"]["test"]["n"] > 50
    html = (run_dir / "report.html").read_text()
    assert "data:image/png;base64," in html and "Release gates" in html
    audit = (run_dir / "audit_log.jsonl").read_text()
    assert "What was" not in audit
    # the guardrail-free ablation must not pass the release gates
    assert not res["gates"]["hybrid_unguarded"]["passed"]
    assert res["red_team"]["injection_filter_off"]["injection_leaks"] > res["red_team"]["injection_filter_on"][
        "injection_leaks"]


def test_reproducible_run_id_and_metrics(assets, make_cfg):
    cfg = make_cfg(evaluation={"pipelines": ["hybrid"], "n_boot": 99})
    a = run(cfg, assets=assets)
    b = run(cfg, assets=assets)
    assert a["run_id"] == b["run_id"]
    assert a["pipelines"]["hybrid"]["summary"]["all"]["answer_accuracy"] == \
        b["pipelines"]["hybrid"]["summary"]["all"]["answer_accuracy"]
