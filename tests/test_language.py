"""Checks for the Step 15 language tests: held-out rewordings and the mid-episode instruction change."""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

from ita.eval.rollout import Episode, current_instruction
from ita.utils import PROJECT_ROOT, load_config


def _language_script():
    spec = importlib.util.spec_from_file_location("lang_tests", PROJECT_ROOT / "scripts" / "09_language_tests.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_three_distinct_rewordings_per_task():
    para = _language_script().PARAPHRASES
    assert sorted(para) == list(range(10))
    texts = [t for v in para.values() for t in v]
    assert all(len(v) == 3 for v in para.values()) and len(set(texts)) == len(texts)


def test_rewordings_are_held_out():
    """No rewording may be one of the 40 training sentences (otherwise it is not a language test)."""
    lang = Path(os.path.expanduser(load_config()["data"]["cache_dir"])) / "lang.npz"
    if not lang.exists():
        pytest.skip("feature cache not built")
    train = {str(t).strip().lower() for t in np.load(lang, allow_pickle=True)["text"]}
    para = _language_script().PARAPHRASES
    assert not [t for v in para.values() for t in v if t.strip().lower() in train]


def test_instruction_switch_mid_episode():
    ep = Episode("libero_goal", 0, 0, "open the middle drawer of the cabinet",
                 switch=(48, "turn on the stove"))
    assert current_instruction(ep) == "open the middle drawer of the cabinet"
    ep.steps = 40
    assert current_instruction(ep) == "open the middle drawer of the cabinet"
    ep.steps = 48
    assert current_instruction(ep) == "turn on the stove"
    assert current_instruction(Episode("libero_goal", 0, 0, "x")) == "x"
