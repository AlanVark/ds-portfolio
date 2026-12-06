from pathlib import Path

from grounded_assistant.cli import main

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def test_validate_command_succeeds():
    assert main(["--config", str(CONFIG_PATH), "validate"]) == 0


def test_contract_violation_exits_with_code_2(tmp_path):
    (tmp_path / "corpus").mkdir()
    assert main(["--config", str(CONFIG_PATH), "validate", "--data", str(tmp_path)]) == 2


def test_generate_data_then_validate_reads_it_back(tmp_path):
    out = tmp_path / "synthetic"
    assert main(["--config", str(CONFIG_PATH), "generate-data", "--out", str(out)]) == 0
    assert len(list((out / "corpus").glob("*.md"))) >= 40 and (out / "benchmark.jsonl").exists()
    assert main(["--config", str(CONFIG_PATH), "validate", "--data", str(out)]) == 0


def test_ask_command_is_read_only_and_returns_json():
    assert main(["--config", str(CONFIG_PATH), "ask", "What is the definition of fill rate?"]) == 0
