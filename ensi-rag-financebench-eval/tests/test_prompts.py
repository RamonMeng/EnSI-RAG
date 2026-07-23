import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "ensi_financebench" / "prompts" / "evaluators"


def test_sliders_prompt_hashes_are_exact() -> None:
    expected = {
        "soft_evaluator.prompt": "92ac010c7397b84ef73dca958fc5ffffc0643e60e4c5fac0141ec1e891681213",
        "hard_evaluator.prompt": "5408325690684c3115be6edc15ad76287e3ba954389d7afeff394c2bcacbb2f3",
    }
    for filename, digest in expected.items():
        assert hashlib.sha256((PROMPTS / filename).read_bytes()).hexdigest() == digest
