"""Language robustness (Phase 5): instruction rewordings, typos, word-level CLIP tokens and an instruction matcher.

Three pieces:

1. `reword(text, rng)` / `add_typos(text, rng)` - make training variants of an instruction automatically:
       structure   "pick up X and place it in Y" -> "put X in Y", "grab X and put it in Y", ...
       synonyms    put/place/set/move, cabinet/cupboard, plate/dish, next to/beside, back/rear, ...
       fillers     "please ...", "can you ...", "... now"
       articles    "put the bowl on the plate" -> "put bowl on plate"
       typos       swapped / missing / doubled / neighbouring-key letters ("stvoe", "plaate")
   The meaning (which object, which place) is never changed: colours, object identities and the spatial word
   itself stay; only its wording changes ("next to" -> "beside", never "left" -> "right").

2. `build_bank(...)` - for every training instruction (task index 0..112) V variants (variant 0 = the original
   sentence), encoded ONCE by the frozen CLIP text tower:
       pooled  (K, V, 512)      the sentence embedding (what the old models use, `lang`)
       tokens  (K, V, L, 512)   L = 32; CLIP's last hidden state, one vector per word piece (`lang_tokens`)
       mask    (K, V, L)        True = real token, False = padding
   Saved to <cache_dir>/lang_bank.npz. Training samples a random variant per sample (the original with
   probability p_orig); validation and the simulator evaluation use the original sentence.

3. `InstructionMatcher` - the "auto-correct" front-end for the demo: fix spelling against the training
   vocabulary, then pick the known instruction whose variants are closest for a sentence-similarity model
   (MiniLM; CLIP's sentence vectors are all too close to each other to refuse unknown commands); if nothing is
   close enough the command is refused ("I don't know this task") instead of executed.

Held-out test sentences (`HARD_PARAPHRASES`) are written by hand with wording the generator does not produce;
`check_heldout()` verifies that none of them appears in the bank.
"""

from __future__ import annotations

import difflib
import os
import re
from pathlib import Path

import numpy as np
import torch

# --------------------------------------------------------------------------- rewording rules

# Multi-word keys first (the regex alternation is built longest-first). Values: alternatives (the key itself is
# always also allowed: a rule fires with probability p_syn per occurrence).
SYNONYMS: dict[str, list[str]] = {
    # verbs
    "pick up": ["grab", "take", "lift", "pick up"],
    "put": ["place", "set", "move"],
    "place": ["put", "set"],
    "open": ["pull open", "slide open"],
    "close": ["shut"],
    "turn on": ["switch on"],
    "turn off": ["switch off"],
    "stack": ["pile"],
    "push": ["slide", "shove"],
    # objects (never one object into another)
    "wooden cabinet": ["wood cabinet", "wooden cupboard"],
    "cabinet": ["cupboard"],
    "stove": ["cooktop", "burner"],
    "plate": ["dish"],
    "basket": ["bin"],
    "moka pots": ["coffee pots", "espresso pots"],
    "moka pot": ["coffee pot", "espresso pot"],
    "wine bottle": ["bottle of wine"],
    "mug": ["cup"],
    "frying pan": ["pan", "skillet"],
    "chocolate pudding": ["pudding", "pudding cup"],
    "alphabet soup": ["soup can", "can of alphabet soup"],
    "bbq sauce": ["barbecue sauce"],
    "cream cheese box": ["box of cream cheese"],
    "salad dressing": ["dressing bottle"],
    "orange juice": ["orange juice carton"],
    "ketchup": ["ketchup bottle"],
    "milk": ["milk carton"],
    "tomato sauce": ["tomato sauce can"],
    "cookie box": ["box of cookies"],
    "caddy": ["organizer"],
    "compartment": ["section", "slot"],
    "microwave": ["microwave oven"],
    # spatial wording (same meaning)
    "next to": ["beside", "by"],
    "between": ["in between"],
    "middle": ["center"],
    "back": ["rear"],
    "top drawer": ["upper drawer"],
    "bottom drawer": ["lower drawer"],
    "table center": ["the center of the table", "the middle of the table"],
    "to the right of": ["on the right side of"],
    "to the left of": ["on the left side of"],
}
_SYN_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(SYNONYMS, key=len, reverse=True)) + r")\b")

PREFIXES = ["please ", "can you ", "could you ", "now ", "robot, ", "i want you to ", "go and ", "please, "]
SUFFIXES = [" please", " now", ".", "!", " for me", " thanks"]
_PICK = re.compile(r"^pick up (?P<x>.+?) and (?:place|put) it (?P<rest>.+)$")
_LOCATED = re.compile(r"\b(on|in|next to|between|from|at)\b")
_KEYBOARD = {c: n for c, n in zip("qwertyuiopasdfghjklzxcvbnm",
                                 ["wa", "qes", "wrd", "etf", "ryg", "tuh", "yij", "uok", "ipl", "ol", "qsz", "awdx",
                                  "sefc", "drgv", "fthb", "gyjn", "hukm", "jil", "kop", "asx", "zsdc", "xdfv",
                                  "cfgb", "vghn", "bhjm", "njk"])}


def _restructure(s: str, rng: np.random.Generator) -> str:
    m = _PICK.match(s)
    if not m:
        return s
    x, rest = m["x"], m["rest"]
    forms = ["pick up {x} and place it {r}", "pick up {x} and put it {r}", "take {x} and put it {r}",
             "grab {x} and place it {r}", "pick {x} up and put it {r}", "pick up {x}, then place it {r}"]
    if not _LOCATED.search(x):        # "put the black bowl next to the plate on the plate" would be ambiguous
        forms += ["put {x} {r}", "place {x} {r}", "move {x} {r}"]
    return forms[rng.integers(len(forms))].format(x=x, r=rest)


def reword(s: str, rng: np.random.Generator, p_syn: float = 0.5, p_then: float = 0.3, p_both: float = 0.5,
           p_onto: float = 0.4, p_fill: float = 0.3, p_article: float = 0.2) -> str:
    """A random rewording of instruction `s` with the same meaning (no typos)."""
    s = _restructure(s.strip().lower(), rng)
    if rng.random() < p_then:   # "A and put B" -> "A, then put B" (clause level only, not "X and Y in the basket")
        s = re.sub(r" and (put|close|open|place)\b", lambda m: rng.choice([" and then ", ", then "]) + m[1], s, count=1)
    if s.startswith("put both ") and rng.random() < p_both:
        s = "put " + s[len("put both "):]
    pick: dict[str, str] = {}             # one choice per word per sentence ("plate" is never "dish" AND "plate")
    s = _SYN_RE.sub(lambda m: pick.setdefault(m[1], str(rng.choice(SYNONYMS[m[1]])) if rng.random() < p_syn
                                              else m[1]), s)
    if rng.random() < p_onto:   # destination preposition of the LAST phrase only ("turn on" is not a preposition)
        i = s.rfind(" on the ")
        if i > 0 and not s[:i].endswith(("turn", "switch")):
            s = s[:i] + " onto the " + s[i + len(" on the "):]
        else:
            s = re.sub(r" in the (basket|bin|tray|bowl|microwave(?: oven)?)$", r" into the \1", s)
    if rng.random() < p_article:
        s = re.sub(r"\bthe ", lambda m: "" if rng.random() < 0.5 else m[0], s)
    if rng.random() < p_fill:
        s = rng.choice(PREFIXES) + s
    if rng.random() < p_fill:
        s = s + rng.choice(SUFFIXES)
    return re.sub(r"\s+", " ", s).strip()


def vocabulary(texts=()) -> set[str]:
    """Every real word of the instructions, the synonyms and the fillers (typos must never produce one of these)."""
    words = {w for t in texts for w in re.findall(r"[a-z]+", t.lower())}
    words |= {w for k, vs in SYNONYMS.items() for x in [k, *vs] for w in x.split()}
    words |= {w for p in PREFIXES + SUFFIXES for w in re.findall(r"[a-z]+", p)}
    return words | {"and", "then", "it", "the", "into", "onto", "of", "to", "on", "in", "both", "up", "them"}


def add_typos(s: str, rng: np.random.Generator, n: int | None = None, vocab: set[str] = frozenset()) -> str:
    """`n` (default 1-3) spelling mistakes in random words of 3+ letters: swap, drop, double or a neighbouring key.
    A mistake that happens to give another real word ("black" -> "back") is not made: that changes the meaning."""
    words = s.split(" ")
    cand = [i for i, w in enumerate(words) if sum(c.isalpha() for c in w) >= 3]
    if not cand:
        return s
    n = n if n is not None else int(rng.integers(1, 4))
    for i in rng.choice(cand, size=min(n, len(cand)), replace=False):
        for _ in range(10):
            w = _typo(words[i], rng)
            if w != words[i] and w not in vocab:
                words[i] = w
                break
    return " ".join(words)


def _typo(w: str, rng: np.random.Generator) -> str:
    """One mistake in word `w` (never in its first letter)."""
    letters = [k for k, c in enumerate(w) if c.isalpha()]
    k = int(rng.choice(letters[1:] if len(letters) > 1 else letters))   # keep the first letter (people do)
    kind = rng.integers(4)
    if kind == 0 and k + 1 < len(w):
        w = w[:k] + w[k + 1] + w[k] + w[k + 2:]                          # swap
    elif kind == 1:
        w = w[:k] + w[k + 1:]                                            # drop
    elif kind == 2:
        w = w[:k] + w[k] + w[k:]                                         # double
    else:
        w = w[:k] + str(rng.choice(list(_KEYBOARD.get(w[k], w[k])))) + w[k + 1:]   # neighbouring key
    return w


def make_variants(text: str, n: int, rng: np.random.Generator, p_typo: float = 0.4,
                  exclude: set[str] = frozenset(), vocab: set[str] = frozenset()) -> list[str]:
    """[text] + n-1 distinct variants (rewordings, some with typos). Sentences in `exclude` are never produced."""
    out, seen, tries = [text], {text}, 0
    while len(out) < n and tries < 50 * n:
        tries += 1
        v = reword(text, rng)
        if rng.random() < p_typo:
            v = add_typos(v, rng, vocab=vocab)
        if v not in seen and v not in exclude:
            out.append(v); seen.add(v)
    while len(out) < n:                       # tiny instructions ("turn on the stove") have few distinct rewordings
        out.append(add_typos(text, rng, vocab=vocab))
    return out


# --------------------------------------------------------------------------- held-out test sentences

# One rewording per original-40 instruction, written by hand for testing only, using wording and structure the
# generator above does not produce (other verbs, passive / goal-state phrasing, extra words). Keyed by the
# original sentence. The Phase 2 rewordings of LIBERO-Goal (scripts/09_language_tests.py) are a second test set.
HARD_PARAPHRASES: dict[str, str] = {
    # LIBERO-10
    "put the white mug on the left plate and put the yellow and white mug on the right plate":
        "the white mug goes on the left plate and the yellow-white mug goes on the right one",
    "put the white mug on the plate and put the chocolate pudding to the right of the plate":
        "set down the white mug onto the plate, after that leave the chocolate pudding on the plate's right side",
    "put the yellow and white mug in the microwave and close it":
        "load the yellow and white mug into the microwave, then shut its door",
    "turn on the stove and put the moka pot on it":
        "light the stove and then stand the moka pot on top of it",
    "put both the alphabet soup and the cream cheese box in the basket":
        "drop the alphabet soup and also the cream cheese box into the basket",
    "put both the alphabet soup and the tomato sauce in the basket":
        "the alphabet soup and the tomato sauce both need to end up in the basket",
    "put both moka pots on the stove":
        "set the two moka pots onto the stove",
    "put both the cream cheese box and the butter in the basket":
        "drop the cream cheese box and the butter into the basket",
    "put the black bowl in the bottom drawer of the cabinet and close it":
        "store the black bowl inside the cabinet's lowest drawer and then shut the drawer",
    "pick up the book and place it in the back compartment of the caddy":
        "slot the book into the rearmost compartment of the caddy",
    # LIBERO-Goal
    "put the bowl on the plate": "the bowl should end up sitting on the plate",
    "put the wine bottle on the rack": "store the wine bottle on the rack",
    "open the top drawer and put the bowl inside": "pull the top drawer out and drop the bowl into it",
    "put the cream cheese in the bowl": "drop the cream cheese into the bowl",
    "put the wine bottle on top of the cabinet": "the wine bottle belongs on the top of the cabinet",
    "push the plate to the front of the stove": "nudge the plate forward until it is in front of the stove",
    "turn on the stove": "light up the stove",
    "put the bowl on the stove": "the bowl should end up on the stove",
    "put the bowl on top of the cabinet": "lift the bowl up onto the cabinet top",
    "open the middle drawer of the cabinet": "pull out the cabinet's middle drawer",
    # LIBERO-Object
    "pick up the orange juice and place it in the basket": "drop the orange juice into the basket",
    "pick up the ketchup and place it in the basket": "the ketchup goes into the basket",
    "pick up the cream cheese and place it in the basket": "collect the cream cheese and drop it in the basket",
    "pick up the bbq sauce and place it in the basket": "get the bbq sauce and drop it in the basket",
    "pick up the alphabet soup and place it in the basket": "the alphabet soup goes into the basket",
    "pick up the milk and place it in the basket": "collect the milk and leave it in the basket",
    "pick up the salad dressing and place it in the basket": "get the salad dressing into the basket",
    "pick up the butter and place it in the basket": "drop the butter into the basket",
    "pick up the tomato sauce and place it in the basket": "collect the tomato sauce and drop it into the basket",
    "pick up the chocolate pudding and place it in the basket": "get the chocolate pudding and drop it in the basket",
    # LIBERO-Spatial
    "pick up the black bowl next to the cookie box and place it on the plate":
        "the black bowl near the cookie box goes onto the plate",
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate":
        "get the black bowl out of the wooden cabinet's top drawer and leave it on the plate",
    "pick up the black bowl on the ramekin and place it on the plate":
        "lift the black bowl off the ramekin and leave it on the plate",
    "pick up the black bowl on the stove and place it on the plate":
        "lift the black bowl off the stove and leave it on the plate",
    "pick up the black bowl between the plate and the ramekin and place it on the plate":
        "the black bowl sitting in the middle of the plate and the ramekin goes onto the plate",
    "pick up the black bowl on the cookie box and place it on the plate":
        "lift the black bowl off the cookie box and leave it on the plate",
    "pick up the black bowl next to the plate and place it on the plate":
        "the black bowl near the plate goes onto the plate",
    "pick up the black bowl next to the ramekin and place it on the plate":
        "the black bowl near the ramekin goes onto the plate",
    "pick up the black bowl from table center and place it on the plate":
        "the black bowl in the centre of the table goes onto the plate",
    "pick up the black bowl on the wooden cabinet and place it on the plate":
        "lift the black bowl off the wooden cabinet and leave it on the plate",
}

# Commands that are NOT any training task (for the matcher's "I don't know this task" threshold).
UNKNOWN_COMMANDS = [
    "pour the milk into the bowl", "open the fridge", "wash the plate", "throw the book in the trash",
    "turn on the lights", "close the window", "give me the ketchup", "fold the towel", "water the plant",
    "put the laptop on the shelf", "slice the bread", "dance", "stop", "hello robot",
]


# --------------------------------------------------------------------------- CLIP encoding and the bank

@torch.no_grad()
def clip_encode(tok, model, texts: list[str], max_len: int, device, batch_size: int = 512):
    """texts -> pooled (N, 512) L2-normalised, tokens (N, max_len, 512) fp16, mask (N, max_len) bool."""
    import torch.nn.functional as F
    pooled, tokens, masks = [], [], []
    for i in range(0, len(texts), batch_size):
        t = tok(texts[i:i + batch_size], padding="max_length", truncation=True, max_length=max_len,
                return_tensors="pt").to(device)
        o = model(**t)
        pooled.append(F.normalize(o.text_embeds.float(), dim=-1).cpu())
        tokens.append(o.last_hidden_state.half().cpu())
        masks.append(t["attention_mask"].bool().cpu())
    return torch.cat(pooled), torch.cat(tokens), torch.cat(masks)


def load_clip(name: str, device):
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    return CLIPTokenizer.from_pretrained(name), CLIPTextModelWithProjection.from_pretrained(name).to(device).eval()


def heldout_sentences() -> set[str]:
    """Every hand-written test sentence (never allowed in the training bank)."""
    s = set(HARD_PARAPHRASES.values())
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "lt", Path(__file__).resolve().parents[2] / "scripts" / "09_language_tests.py")
        src = Path(spec.origin).read_text()
        start = src.index("PARAPHRASES = {")
        ns: dict = {}
        exec(src[start: src.index("}\n", start) + 2], ns)      # only the dict literal, not the script
        s |= {p for v in ns["PARAPHRASES"].values() for p in v}
    except Exception:  # noqa: BLE001 - the Phase 2 list is optional
        pass
    return s


def build_bank(cache_dir: str | Path, text_encoder: str, n_variants: int = 64, max_len: int = 32, seed: int = 0,
               device: str = "cuda") -> Path:
    """Write <cache_dir>/lang_bank.npz for the instructions of <cache_dir>/lang.npz (one row per task index)."""
    cache = Path(os.path.expanduser(str(cache_dir)))
    lang = np.load(cache / "lang.npz", allow_pickle=True)
    texts = [str(t) for t in lang["text"]]
    rng = np.random.default_rng(seed)
    excl = heldout_sentences()
    vocab = vocabulary(texts)
    variants = [make_variants(t, n_variants, rng, exclude=excl, vocab=vocab) for t in texts]
    flat = [v for vs in variants for v in vs]
    tok, model = load_clip(text_encoder, device)
    lengths = [len(tok(v)["input_ids"]) for v in flat]
    pooled, tokens, mask = clip_encode(tok, model, flat, max_len, device)
    K, V = len(texts), n_variants
    path = cache / "lang_bank.npz"
    np.savez(path, text=np.array(flat, dtype=object).reshape(K, V), pooled=pooled.view(K, V, -1).numpy(),
             tokens=tokens.view(K, V, max_len, -1).numpy(), mask=mask.view(K, V, max_len).numpy(),
             task_index=np.asarray(lang["task_index"]), max_len=max_len, seed=seed)
    print(f"[bank] {K} instructions x {V} variants -> {path} | tokens per sentence: max {max(lengths)}, "
          f"mean {np.mean(lengths):.1f} (kept {max_len}; {sum(n > max_len for n in lengths)} truncated)", flush=True)
    return path


def build_skill_bank(cache_dir: str | Path, text_encoder: str, skill_texts: list[str], seed: int = 1,
                     device: str = "cuda", name: str = "lang_bank_skills.npz", base: str = "lang_bank.npz",
                     exclude: set[str] = frozenset()) -> Path:
    """Step 30: <cache_dir>/<name> = the Phase 5 bank (rows 0..K-1 copied unchanged) + one new row per skill sentence
    ("pick up the bowl", "place it on the stove"), with the same kind of variants, encoded the same way.
    The original lang_bank.npz is not modified.
    Step 34: base = "lang_bank_skills.npz" appends the generated demos' sentences after the skill rows (rows of the base
    bank stay identical); exclude = sentences no variant may become (the held-out composition test commands)."""
    cache = Path(os.path.expanduser(str(cache_dir)))
    z = np.load(cache / base, allow_pickle=True)
    old_text = z["text"]
    K, V = old_text.shape
    max_len = int(z["max_len"])
    known = {str(t) for t in old_text[:, 0]}
    new = [t for t in skill_texts if t not in known]
    rng = np.random.default_rng(seed)
    vocab = vocabulary([str(t) for t in old_text[:, 0]] + new)
    variants = [make_variants(t, V, rng, exclude=heldout_sentences() | set(exclude), vocab=vocab) for t in new]
    flat = [v for vs in variants for v in vs]
    tok, model = load_clip(text_encoder, device)
    pooled, tokens, mask = clip_encode(tok, model, flat, max_len, device)
    S = len(new)
    path = cache / name
    np.savez(path,
             text=np.concatenate([old_text, np.array(flat, dtype=object).reshape(S, V)]),
             pooled=np.concatenate([z["pooled"], pooled.view(S, V, -1).numpy()]),
             tokens=np.concatenate([z["tokens"], tokens.view(S, V, max_len, -1).numpy()]),
             mask=np.concatenate([z["mask"], mask.view(S, V, max_len).numpy()]),
             task_index=np.concatenate([np.asarray(z["task_index"]), np.full(S, -1)]),
             max_len=max_len, seed=seed, n_tasks=int(z["n_tasks"]) if "n_tasks" in z.files else K)
    print(f"[bank] {K} rows of {base} (copied) + {S} new rows x {V} variants -> {path}", flush=True)
    return path


def load_bank(cache_dir: str | Path, name: str = "lang_bank.npz") -> dict[str, torch.Tensor]:
    z = np.load(Path(os.path.expanduser(str(cache_dir))) / name, allow_pickle=True)
    return {"pooled": torch.from_numpy(z["pooled"]).float(), "tokens": torch.from_numpy(z["tokens"]),
            "mask": torch.from_numpy(z["mask"]), "text": z["text"], "max_len": int(z["max_len"])}


# --------------------------------------------------------------------------- the matcher ("auto-correct")

SENTENCE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"     # 22 M parameters, frozen; only used by the matcher


class SentenceEncoder:
    """Frozen MiniLM sentence encoder (mean of the token states, L2-normalised). Trained for paraphrase similarity,
    so unrelated commands score far lower than with CLIP's text tower (checked in scripts/16_matcher_test.py)."""

    def __init__(self, name: str = SENTENCE_MODEL, device: str = "cpu"):
        from transformers import AutoModel, AutoTokenizer
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        self.tok, self.model = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, texts: list[str], batch_size: int = 256) -> torch.Tensor:
        import torch.nn.functional as F
        out = []
        for i in range(0, len(texts), batch_size):
            t = self.tok(texts[i:i + batch_size], padding=True, truncation=True, return_tensors="pt").to(self.device)
            h = self.model(**t).last_hidden_state
            m = t["attention_mask"][..., None].float()
            out.append(F.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu())
        return torch.cat(out)


class InstructionMatcher:
    """Map any typed command to the closest known instruction, or refuse it if nothing is close enough.

        1. spelling: every word not in the training vocabulary is replaced by its closest vocabulary word
           (difflib, similarity >= 0.75), e.g. "stvoe" -> "stove"
        2. meaning: MiniLM sentence embedding of the corrected command vs every variant of every known instruction
           (the bank: rewordings and typos); the instruction with the most similar variant wins
           plus `lexical` x word overlap (F1 of the word sets): exact words decide between near-identical
           sentences ("the bowl ON the ramekin" vs "the bowl NEXT TO the ramekin"), which a sentence model blurs
        3. refusal: if the best meaning similarity is below `threshold` -> known = False ("I don't know this task")
    The bank's MiniLM embeddings are computed once and stored next to it (<cache_dir>/lang_bank_minilm.pt).
    """

    def __init__(self, cache_dir: str | Path, device: str = "cpu", threshold: float = 0.80, lexical: float = 0.3):
        cache = Path(os.path.expanduser(str(cache_dir)))
        bank = load_bank(cache)
        self.texts = bank["text"]                                       # (K, V) strings, column 0 = original
        K, V = self.texts.shape
        self.enc = SentenceEncoder(device=device)
        path = cache / "lang_bank_minilm.pt"
        if path.exists() and path.stat().st_mtime >= (cache / "lang_bank.npz").stat().st_mtime:
            self.emb = torch.load(path)
        else:
            self.emb = self.enc([str(t) for t in self.texts.reshape(-1)]).view(K, V, -1)
            torch.save(self.emb, path)
        self.threshold, self.lexical = threshold, lexical
        self.vocab = sorted(vocabulary(str(t) for t in self.texts[:, 0]))
        self.words = [[set(re.findall(r"[a-z]+", str(t))) for t in row] for row in self.texts]

    def correct_spelling(self, text: str) -> str:
        out = []
        for w in re.findall(r"[a-z]+|[^a-z\s]+", text.lower()):
            if w.isalpha() and len(w) >= 3 and w not in self.vocab:
                m = difflib.get_close_matches(w, self.vocab, n=1, cutoff=0.75)
                w = m[0] if m else w
            out.append(w)
        return re.sub(r"\s+([,.!?])", r"\1", " ".join(out))

    @torch.no_grad()
    def match(self, text: str, allowed: list[int] | None = None) -> dict:
        """-> {"task_index", "instruction" (original sentence), "score", "corrected", "known"}."""
        fixed = self.correct_spelling(text)
        sem = self.emb @ self.enc([fixed])[0]                            # (K, V) meaning similarity per variant
        q = set(re.findall(r"[a-z]+", fixed))
        f1 = torch.tensor([[2 * len(q & w) / (len(q) + len(w)) if q and w else 0.0 for w in row] for row in self.words])
        sims = (sem + self.lexical * f1).amax(dim=1)                     # (K,) best variant per instruction
        if allowed is not None:
            keep = torch.full_like(sims, float("-inf"))
            keep[allowed] = sims[allowed]
            sims = keep
        k = int(sims.argmax())
        score = float(sem[k].max())                                     # meaning similarity of the chosen one
        return {"task_index": k, "instruction": str(self.texts[k, 0]), "score": score, "corrected": fixed,
                "known": score >= self.threshold}
