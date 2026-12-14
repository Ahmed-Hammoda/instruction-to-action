"""Phase 5, Step 24: build the instruction bank (rewordings + typos, encoded once by frozen CLIP).

    python scripts/15_build_lang_bank.py                 # 113 instructions x 64 variants -> ~/ita_cache/lang_bank.npz
    python scripts/15_build_lang_bank.py --variants 16   # smaller, for a quick test
    python scripts/15_build_lang_bank.py --skills        # Step 30: + the skill sentences -> lang_bank_skills.npz
                                                         # (lang_bank.npz copied unchanged into its first rows)

Variant 0 of every row is the original sentence; the rest come from ita/data/language.py (reword + add_typos).
The hand-written test sentences (HARD_PARAPHRASES and the Phase 2 rewordings) are excluded and checked.
"""

import argparse

import numpy as np

from ita.data.language import build_bank, build_skill_bank, heldout_sentences, load_bank
from ita.utils import load_config


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variants", type=int, default=64)
    p.add_argument("--max-len", type=int, default=32, help="CLIP tokens kept per sentence (padding masked)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skills", action="store_true", help="Step 30: add the skill sentences of <cache>/skills.json")
    args = p.parse_args()
    cfg = load_config()
    if args.skills:
        from ita.data.skills import load_segments
        texts = sorted({s["text"] for s in load_segments(cfg["data"]["cache_dir"])})
        build_skill_bank(cfg["data"]["cache_dir"], cfg["encoders"]["text"], texts)
        old, bank = load_bank(cfg["data"]["cache_dir"]), load_bank(cfg["data"]["cache_dir"], "lang_bank_skills.npz")
        K = len(old["text"])
        same = all(bool((old[k] == bank[k][:K]).all()) for k in ("pooled", "tokens", "mask"))
        print(f"[check] the {K} task rows are identical to lang_bank.npz: {same} (must be True)")
        assert same
    else:
        build_bank(cfg["data"]["cache_dir"], cfg["encoders"]["text"], args.variants, args.max_len, args.seed)
        bank = load_bank(cfg["data"]["cache_dir"])
    texts = bank["text"]
    flat = {str(t) for row in texts for t in row}
    leaked = heldout_sentences() & flat
    print(f"[check] held-out test sentences found in the bank: {len(leaked)} (must be 0)")
    assert not leaked, leaked
    print(f"[check] distinct sentences: {len(flat)} of {texts.size}")
    rng = np.random.default_rng(1)
    for k in rng.choice(len(texts), 3, replace=False):
        print(f"\n[{k}] {texts[k, 0]}")
        for t in texts[k, 1:6]:
            print(f"     {t}")


if __name__ == "__main__":
    main()
