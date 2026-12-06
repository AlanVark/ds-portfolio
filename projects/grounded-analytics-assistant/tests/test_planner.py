import pytest

from grounded_assistant.planner import parse_question, tool_calls_for


@pytest.mark.parametrize("q,intent,metric", [
    ("What is the definition of fill rate?", "definition", "fill_rate"),
    ("What was the on-time delivery rate at DC03 in June 2026?", "numeric", "on_time_delivery_rate"),
    ("Why did backlog at DC02 change from April to May 2026?", "change", "backlog_units"),
    ("For DC05's region, what was fill rate in April 2026?", "multi_hop_region", "fill_rate"),
    ("Which site had the highest pick accuracy in March 2026, and how is it defined?", "multi_hop_top",
     "pick_accuracy"),
    ("What was the net promoter score at DC02 in May 2026?", "numeric_unknown_metric", None),
    ("How long are operational tables retained?", "lookup", None),
])
def test_intents(q, intent, metric):
    p = parse_question(q)
    assert (p.intent, p.metric) == (intent, metric)


def test_month_periods_and_year_carry_over():
    p = parse_question("Why did fill rate at DC02 change from February to March 2026?")
    assert [(x.start, x.end) for x in p.periods] == [("2026-02-01", "2026-02-28"), ("2026-03-01", "2026-03-31")]


@pytest.mark.parametrize("q,issue", [
    ("What was pick accuracy at DC04 between 2026-02-30 and 2026-03-15?", "invalid date"),
    ("What was the overtime share in the atlantic region in April 2026?", "unknown region"),
    ("What was the backlog at DC07?", "missing period"),
])
def test_parameter_issues_are_reported_not_guessed(q, issue):
    p = parse_question(q)
    assert any(i.startswith(issue) for i in p.issues)
    assert tool_calls_for(p) == []


def test_tool_calls_are_template_names_not_sql():
    p = parse_question("How did DC05 do on fill rate between 2026-03-01 and 2026-03-31?")
    assert tool_calls_for(p) == [{"template": "metric_by_site_period",
                                  "params": {"metric": "fill_rate", "site_id": "DC05",
                                             "start_date": "2026-03-01", "end_date": "2026-03-31"}}]
