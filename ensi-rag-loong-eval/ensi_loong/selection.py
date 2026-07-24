from __future__ import annotations

import hashlib
import random
from collections import Counter
from pathlib import Path
from typing import Any

from .io_utils import read_jsonl, write_json, write_jsonl

BUCKETS = ("paper_en", "legal_zh", "financial_en", "financial_zh")
DOMAIN_ALIASES = {
    "paper": "paper_en",
    "paper_en": "paper_en",
    "legal": "legal_zh",
    "legal_zh": "legal_zh",
    "financial_en": "financial_en",
    "english_financial": "financial_en",
    "finance_en": "financial_en",
    "financial_zh": "financial_zh",
    "chinese_financial": "financial_zh",
    "finance_zh": "financial_zh",
}
SETS = (1, 2, 3, 4)
LEVELS = (1, 2, 3, 4)


def domain_bucket(row: dict[str, Any]) -> str:
    domain = str(row.get("type", "")).strip().lower()
    language = str(row.get("language", "")).strip().lower()
    bucket = f"{domain}_{language}"
    if bucket not in BUCKETS:
        raise ValueError(
            f"Unsupported Loong type/language combination: {domain!r}/{language!r}"
        )
    return bucket


def normalize_requested_domain(value: str) -> str:
    key = str(value).strip().lower().replace("-", "_")
    if key not in DOMAIN_ALIASES:
        supported = "paper, legal, financial_en, financial_zh"
        raise ValueError(f"Unsupported --domain {value!r}. Use one of: {supported}.")
    return DOMAIN_ALIASES[key]


def _stable_tie(seed: int, source_index: int) -> int:
    raw = f"{seed}:{source_index}".encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:16], 16)


def calculate_level_quotas(
    num_queries: int,
    level_percentages: dict[int, int],
) -> dict[int, int]:
    if num_queries <= 0:
        raise ValueError("--num-queries must be greater than zero.")
    if set(level_percentages) != set(LEVELS):
        raise ValueError(
            "selection.level_percentages must define levels 1, 2, 3, and 4."
        )
    if any(level_percentages[level] <= 0 for level in LEVELS):
        raise ValueError("Every level percentage must be greater than zero.")
    if sum(level_percentages.values()) != 100:
        raise ValueError("selection.level_percentages must sum to 100.")

    quotas: dict[int, int] = {}
    for level in LEVELS:
        numerator = num_queries * level_percentages[level]
        if numerator % 100 != 0:
            raise ValueError(
                f"{num_queries} queries cannot represent the requested "
                f"{level_percentages[level]}% Level {level} quota exactly. "
                "With 40/30/20/10, use a multiple of 10."
            )
        quotas[level] = numerator // 100
    return quotas


def select_rows(
    rows: list[dict[str, Any]],
    requested_domain: str,
    num_queries: int,
    level_percentages: dict[int, int],
    seed: int,
    require_all_sets_per_level: bool = False,
) -> list[dict[str, Any]]:
    requested_bucket = normalize_requested_domain(requested_domain)
    normalized: list[dict[str, Any]] = []
    for source_index, source in enumerate(rows):
        row = dict(source)
        try:
            level = int(row["level"])
            set_number = int(row["set"])
            bucket = domain_bucket(row)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid Loong row {source_index}: {exc}") from exc
        if level not in LEVELS or set_number not in SETS:
            raise ValueError(
                f"Loong row {source_index} has level={level}, set={set_number}; expected 1..4."
            )
        row["_source_row_index"] = source_index
        row["_domain_bucket"] = bucket
        normalized.append(row)

    quotas = calculate_level_quotas(num_queries, level_percentages)

    selected: list[dict[str, Any]] = []
    set_counts: Counter[int] = Counter()
    level_set_counts: Counter[tuple[int, int]] = Counter()
    rng = random.Random(seed)

    for level in LEVELS:
        candidates = [
            row
            for row in normalized
            if int(row["level"]) == level
            and str(row["_domain_bucket"]) == requested_bucket
        ]
        rng.shuffle(candidates)
        requested = quotas[level]
        if len(candidates) < requested:
            raise ValueError(
                f"{requested_bucket} Level {level} requests {requested} queries but "
                f"only {len(candidates)} exist."
            )
        for _ in range(requested):
            missing_level_sets = {
                set_number
                for set_number in SETS
                if level_set_counts[(level, set_number)] == 0
            }

            def rank(row: dict[str, Any]) -> tuple[int, ...]:
                set_number = int(row["set"])
                return (
                    0 if set_number in missing_level_sets else 1,
                    level_set_counts[(level, set_number)],
                    set_counts[set_number],
                    _stable_tie(seed, int(row["_source_row_index"])),
                )

            chosen = min(candidates, key=rank)
            candidates.remove(chosen)
            selected.append(chosen)
            set_number = int(chosen["set"])
            set_counts[set_number] += 1
            level_set_counts[(level, set_number)] += 1

        missing_level_sets = {
            set_number
            for set_number in SETS
            if level_set_counts[(level, set_number)] == 0
        }
        if require_all_sets_per_level and missing_level_sets:
            raise ValueError(
                f"Level {level} does not cover sets: {sorted(missing_level_sets)}"
            )

    actual_bucket_counts = Counter(
        str(row["_domain_bucket"]) for row in selected
    )
    if actual_bucket_counts != Counter({requested_bucket: num_queries}):
        raise RuntimeError("Internal error: selected rows escaped the requested domain.")

    selected.sort(key=lambda row: int(row["_source_row_index"]))
    output: list[dict[str, Any]] = []
    for execution_index, row in enumerate(selected):
        clean = {key: value for key, value in row.items() if not key.startswith("_")}
        clean["_ensi"] = {
            "execution_index": execution_index,
            "source_row_index": int(row["_source_row_index"]),
            "domain_bucket": row["_domain_bucket"],
        }
        output.append(clean)
    return output


def selection_report(
    selected: list[dict[str, Any]],
    level_percentages: dict[int, int],
) -> dict[str, Any]:
    def count(field: str) -> dict[str, int]:
        values = Counter(str(row[field]) for row in selected)
        return dict(sorted(values.items()))

    level_set = Counter(f"L{row['level']}/S{row['set']}" for row in selected)
    bucket_level = Counter(
        f"{row['_ensi']['domain_bucket']}/L{row['level']}" for row in selected
    )
    return {
        "num_selected": len(selected),
        "requested_domain_bucket": (
            selected[0]["_ensi"]["domain_bucket"] if selected else None
        ),
        "level_percentages": {
            str(level): level_percentages[level] for level in LEVELS
        },
        "by_level": count("level"),
        "by_set": count("set"),
        "by_domain_bucket": dict(
            sorted(Counter(row["_ensi"]["domain_bucket"] for row in selected).items())
        ),
        "by_level_and_set": dict(sorted(level_set.items())),
        "by_domain_bucket_and_level": dict(sorted(bucket_level.items())),
        "source_row_indices": [row["_ensi"]["source_row_index"] for row in selected],
    }


def run_selection(
    config: dict[str, Any],
    requested_domain: str,
    num_queries: int,
) -> tuple[Path, Path]:
    from .config import resolve_path

    source_path = resolve_path(config, config["data"]["loong_jsonl"])
    run_root = resolve_path(config, config["output"]["run_root"])
    run_root.mkdir(parents=True, exist_ok=True)
    selection = config["selection"]
    level_percentages = {
        int(key): int(value)
        for key, value in selection["level_percentages"].items()
    }
    selected = select_rows(
        read_jsonl(source_path),
        requested_domain=requested_domain,
        num_queries=num_queries,
        level_percentages=level_percentages,
        seed=int(selection.get("seed", 20240724)),
        require_all_sets_per_level=bool(
            selection.get("require_all_sets_per_level", False)
        ),
    )
    manifest = run_root / "selected_queries.jsonl"
    report = run_root / "selection_report.json"
    write_jsonl(manifest, selected)
    write_json(report, selection_report(selected, level_percentages))
    return manifest, report
