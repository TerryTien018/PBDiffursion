"""Pins the prompt-scope rules, including the trap that motivated them.

GPU-free: `python tests/test_prompt_selection.py`.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generation.prompt_utils import describe_prompts, select_prompts

SUBJECTS = ["dog5", "cat2", "duck_toy"]
ARCHETYPES = ["recon", "snow", "hat", "beach"]

# Same shape as data/prompts/multisubject3.csv: grouped by subject, 4 rows each.
TAGGED = [
    {"id": f"{s}_{a}", "prompt": f"<{s}> {a}", "subject_id": s}
    for s in SUBJECTS
    for a in ARCHETYPES
]
# Same shape as data/prompts/baseline.csv: no subject_id column at all.
UNTAGGED = [{"id": f"p{i:04d}", "prompt": f"prompt {i}"} for i in range(8)]


def ids(prompts):
    return [p["id"] for p in prompts]


def subjects_of(prompts):
    return sorted({p.get("subject_id") for p in prompts})


def test_limit_is_per_subject_not_a_head():
    """THE regression: `limit=4` over 3 subjects used to yield 4 dog5 rows and nothing else."""
    selected = select_prompts(TAGGED, subjects=SUBJECTS, limit=4)
    assert subjects_of(selected) == sorted(SUBJECTS), subjects_of(selected)
    assert len(selected) == 12, len(selected)

    partial = select_prompts(TAGGED, subjects=SUBJECTS, limit=2)
    assert len(partial) == 6, len(partial)
    assert subjects_of(partial) == sorted(SUBJECTS)
    assert ids(partial) == ["dog5_recon", "dog5_snow", "cat2_recon", "cat2_snow",
                            "duck_toy_recon", "duck_toy_snow"], ids(partial)


def test_subjects_filter_the_rows_not_just_the_tokens():
    """exp019's scope came from `--num-images 4`; the subject list must produce it alone."""
    selected = select_prompts(TAGGED, subjects=["dog5"])
    assert ids(selected) == [f"dog5_{a}" for a in ARCHETYPES], ids(selected)

    # And it stays exp019's four rows when the old flag is passed as well.
    assert ids(select_prompts(TAGGED, subjects=["dog5"], limit=4)) == ids(selected)


def test_file_order_is_preserved():
    """Rows come back in file order, so a truncated run stays comparable to a full one."""
    selected = select_prompts(TAGGED, subjects=["duck_toy", "dog5"], limit=1)
    assert ids(selected) == ["dog5_recon", "duck_toy_recon"], ids(selected)


def test_untagged_file_ignores_subjects_and_limit_is_a_plain_head():
    """baseline.csv has no subject_id; its behaviour must be exactly what it always was."""
    assert ids(select_prompts(UNTAGGED, subjects=SUBJECTS, limit=3)) == ids(UNTAGGED[:3])
    assert select_prompts(UNTAGGED, subjects=None, limit=None) == UNTAGGED


def test_no_subjects_configured_still_limits_per_subject():
    """Empty `subjects` means auto-detect-all, not un-tagged — every arm survives."""
    selected = select_prompts(TAGGED, subjects=[], limit=1)
    assert subjects_of(selected) == sorted(SUBJECTS), subjects_of(selected)


def test_subject_with_no_rows_raises():
    """A config/prompt-file mismatch otherwise yields a silently missing arm."""
    try:
        select_prompts(TAGGED, subjects=["dog5", "shiba_001"])
    except ValueError as exc:
        assert "shiba_001" in str(exc), str(exc)
        return
    raise AssertionError("a subject with no prompt rows was accepted")


def test_prompt_id_selects_exactly_one_and_raises_when_unknown():
    assert ids(select_prompts(TAGGED, subjects=SUBJECTS, prompt_id="cat2_beach")) == ["cat2_beach"]
    try:
        select_prompts(TAGGED, prompt_id="dog5_forest")
    except ValueError:
        return
    raise AssertionError("an unknown prompt id was accepted")


def test_describe_prompts_shows_the_breakdown():
    assert describe_prompts(UNTAGGED) == "8 prompt(s)"
    described = describe_prompts(select_prompts(TAGGED, subjects=SUBJECTS, limit=2))
    assert described == "6 prompt(s) (dog5:2, cat2:2, duck_toy:2)", described


def test_real_prompt_files_match_the_configs_that_use_them():
    """The fix must not change any committed experiment's scope."""
    from src.generation.prompt_utils import load_prompts

    multisubject = Path("data/prompts/multisubject3.csv")
    if not multisubject.exists():  # running outside the repo root
        return
    rows = load_prompts(multisubject)

    # exp019: subjects=[dog5] + --num-images 4 -> the same 4 rows, flag or not.
    assert ids(select_prompts(rows, subjects=["dog5"], limit=4)) == \
           ids(select_prompts(rows, subjects=["dog5"]))
    # exp020: all three subjects, no limit -> all 12 rows, unchanged.
    assert len(select_prompts(rows, subjects=SUBJECTS)) == 12


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
