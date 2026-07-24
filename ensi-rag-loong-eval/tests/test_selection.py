from collections import Counter

from ensi_loong.selection import (
    BUCKETS,
    calculate_level_quotas,
    select_rows,
)


def make_rows() -> list[dict]:
    rows = []
    combinations = [
        ("paper", "en"),
        ("legal", "zh"),
        ("financial", "en"),
        ("financial", "zh"),
    ]
    for level in range(1, 5):
        for set_number in range(1, 5):
            for domain, language in combinations:
                for replica in range(4):
                    rows.append(
                        {
                            "id": (
                                f"{level}-{set_number}-{domain}-{language}-{replica}"
                            ),
                            "level": level,
                            "set": set_number,
                            "type": domain,
                            "language": language,
                            "question": "q",
                            "answer": "a",
                            "doc": [],
                        }
                    )
    return rows


def test_selection_is_exact_balanced_and_reproducible() -> None:
    percentages = {1: 40, 2: 30, 3: 20, 4: 10}
    for bucket in BUCKETS:
        first = select_rows(
            make_rows(),
            requested_domain=bucket,
            num_queries=40,
            level_percentages=percentages,
            seed=7,
            require_all_sets_per_level=True,
        )
        second = select_rows(
            make_rows(),
            requested_domain=bucket,
            num_queries=40,
            level_percentages=percentages,
            seed=7,
            require_all_sets_per_level=True,
        )
        assert first == second
        assert len(first) == 40
        assert Counter(int(row["level"]) for row in first) == {
            1: 16,
            2: 12,
            3: 8,
            4: 4,
        }
        assert set(row["_ensi"]["domain_bucket"] for row in first) == {bucket}
        for level in range(1, 5):
            level_rows = [row for row in first if int(row["level"]) == level]
            assert set(int(row["set"]) for row in level_rows) == {1, 2, 3, 4}
        assert [row["_ensi"]["execution_index"] for row in first] == list(range(40))


def test_selection_rejects_non_exact_total() -> None:
    try:
        calculate_level_quotas(
            num_queries=15,
            level_percentages={1: 40, 2: 30, 3: 20, 4: 10},
        )
    except ValueError as exc:
        assert "multiple of 10" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_quota_scaling_for_eighty_queries_in_one_domain() -> None:
    quotas = calculate_level_quotas(
        num_queries=80,
        level_percentages={1: 40, 2: 30, 3: 20, 4: 10},
    )
    assert [quotas[level] for level in range(1, 5)] == [32, 24, 16, 8]
