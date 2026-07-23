from pathlib import Path

from ensi_financebench.config import load_config, resolve_work_dir, with_overrides


ROOT = Path(__file__).resolve().parents[1]


def test_range_and_work_dir_override() -> None:
    config = load_config(ROOT / "configs" / "financebench_openai.yaml")
    config = with_overrides(config, start=20, limit=10)
    assert config["dataset"]["start"] == 20
    assert config["dataset"]["limit"] == 10
    assert resolve_work_dir(config).name == "train_q20_n10"


def test_model_override_keeps_judge_fixed() -> None:
    config = load_config(ROOT / "configs" / "financebench_openai.yaml")
    judge = config["models"]["judge"]["model"]
    config = with_overrides(config, model="gpt-test")
    assert config["models"]["preprocessing"]["model"] == "gpt-test"
    assert config["models"]["qa"]["model"] == "gpt-test"
    assert config["models"]["justification"]["model"] == "gpt-test"
    assert config["models"]["judge"]["model"] == judge
