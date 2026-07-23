from __future__ import annotations

from ensi_oolong.scoring import render_sliders_prompt


def test_soft_prompt_matches_sliders_message_split() -> None:
    system, user = render_sliders_prompt(
        "soft_evaluator.prompt",
        question="Question text",
        gold_answer="Gold text",
        predicted_answer="Prediction text",
    )
    assert system == (
        "Evaluate the predicted answer against the gold answer. "
        "The predicted answer should match the gold answer."
    )
    assert (
        user
        == """# Question
Question text

# Gold Answer
Gold text

# Predicted Answer
Prediction text"""
    )


def test_numeric_prompt_matches_sliders_message_split() -> None:
    system, user = render_sliders_prompt(
        "numeric_extractor.prompt",
        question="How many?",
        predicted_answer="Answer: 1,234 units.",
    )
    assert system == (
        "Given the question and the assistant's full answer, extract only the final numeric answer. "
        "Return digits with an optional leading minus sign; remove commas, units, and explanation. "
        "If no numeric answer is present, return null."
    )
    assert (
        user
        == """# Question
How many?

# Predicted Answer
Answer: 1,234 units."""
    )


def test_hard_prompt_contains_the_original_strictness_criteria() -> None:
    system, _ = render_sliders_prompt(
        "hard_evaluator.prompt",
        question="Question",
        gold_answer="Gold",
        predicted_answer="Prediction",
    )
    expected = "\n".join(
        [
            "Evaluate the predicted answer against the gold answer. "
            "The predicted answer should match the gold answer.",
            "",
            "Use the following criteria to evaluate the predicted answer:",
            "- If there are rounding errors, its incorrect.",
            "- If final framing doesn't match, its incorrect.",
            "- If the justification doesn't match, its incorrect.",
            "- If the only issue is gold being in decimal and the predicted answer being "
            "in fraction or percentage, its correct.",
        ]
    )
    assert system == expected
