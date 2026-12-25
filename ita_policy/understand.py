"""From a sentence a person types to one task of the simulator, and the list of all instructions that exist.

This only decides which objects must be on the table and how to tell that the task is done. The policy reads the
sentence itself. Nothing here sees the scene or helps the robot.
"""
import difflib
import re
from dataclasses import dataclass

from ita_policy.held_out import is_held_out
from ita_sim.assets import KINDS
from ita_sim.tasks import PICK, PLACE

SAME = {                               # other words people use -> our word
    "soap bottle": "soap bottle", "bottle of soap": "soap bottle", "soap": "soap bottle", "bottle": "soap bottle",
    "salt shaker": "salt shaker", "salt": "salt shaker", "pepper shaker": "pepper shaker", "pepper": "pepper shaker",
    "pepper pot": "pepper shaker", "glass": "cup", "dish": "plate", "dish sponge": "sponge",
    **{k: k for k in KINDS}, **{k + "s": k for k in ("apple", "egg", "mug", "cup", "bowl", "plate", "sponge")},
    "tomatoes": "tomato", "potatoes": "potato",
}
PICKING = {"pick", "lift", "grab", "take", "get", "raise", "hold", "remove"}
PUTTING = {"put", "place", "move", "set", "drop", "bring", "carry", "lay", "leave", "stack"}
CANNOT = {"open", "close", "push", "pull", "pour", "wash", "clean", "cut", "turn", "press", "throw", "give", "clear", "empty",
          "sort", "shake", "fill", "wipe", "slide", "rotate", "flip", "eat", "find", "show", "go", "fly", "switch", "cook", "swap", "release"}
WANTS = re.compile(r"\b(?:give|bring|hand|pass|fetch|get) me\b|\bi (?:need|want|would like)\b|\bi'd like\b|\b(?:can|could|may) i (?:have|get)\b")
ASKS = re.compile(r"^(?:(?:hey|hi|hello|please|robot|ok|so|and) )*(?:why|what|where|who|when|how|which|is|are|was|were|does|did|do (?:you|we|i)|has|have|am)\b")
MANY = {"two", "three", "four", "five", "all", "every", "everything", "both", "each", "several"}
NEXT_STEP = re.compile(r"\b(?:and )?(?:then|afterwards|after that)\b")
NOT_A_PLACE = {"behind", "left", "right", "under", "below", "above", "between", "away", "front", "around"}
NOT = {"not", "dont", "don't", "never", "without", "except"}
RELATIONS = [("next to", r"next to|beside|besides|near|close to|by|alongside|together with"),
             ("in", r"in|into|inside"), ("on", r"on|onto|upon|over|on top of"), ("to", r"to|with|at")]
FILLER = {"the", "and", "it", "up", "please", "you", "can", "could", "then", "top", "from", "table", "your", "this",
          "that", "a", "an", "of", "red", "green", "blue", "white", "robot", "now", "down", "there", "here", "next", "is",
          "me", "i", "want", "need", "would", "like", "have", "may", "hand", "pass", "fetch", "off", "out", "first", "after",
          "but", "back", "together", "thing", "fruit", "shaker", "hey", "hello", "why", "what", "where", "who", "when", "how",
          "which", "are", "was", "were", "does", "did", "do", "has", "them", "they", "will", "should", "my", "for", "just"}
OTHER_THINGS = {"banana", "orange", "lemon", "bread", "knife", "fork", "spoon", "pan", "pot", "kettle", "book", "phone",
                "plant", "lettuce", "drawer", "door", "fridge", "box", "basket", "lamp", "chair", "ball", "cube", "vase"}
VOCABULARY = {w for k in SAME for w in k.split()} | {w for _, r in RELATIONS for w in re.findall(r"[a-z]+", r)} \
    | PICKING | PUTTING | CANNOT | NOT_A_PLACE | NOT | FILLER | OTHER_THINGS | MANY
NAMES = re.compile(r"\b(" + "|".join(sorted(SAME, key=len, reverse=True)) + r")\b")


class CannotDo(ValueError):
    """The sentence is not a task this robot has. The message says why, for the person who typed it."""


@dataclass
class Meaning:
    words: tuple                       # (object, place or None, relation), as HouseEnv.reset takes it
    sentence: str                      # the same task in wording the robot was trained with
    typed: str                         # what was typed, lower case and with spelling fixed
    trained: bool                      # was this combination in the training demos?
    note: str = ""                     # something the person should know


def possible(a, b, relation) -> bool:
    if KINDS[a].grasp == "none" or a == b:
        return False
    if not b:
        return not relation
    if relation == "next to":
        return True
    return KINDS[b].holds == relation and (KINDS[a].small if relation == "in" else a != "bowl")


def sentences(a, b, relation) -> list[str]:
    return [t.format(a=a, b=b) for t in (PLACE[relation] if b else PICK)]


def all_instructions() -> list[dict]:
    """Every sentence the training knows how to make, and if the robot was trained on that combination."""
    rows = []
    for relation in ("", "in", "on", "next to"):
        for a in KINDS:
            for b in (KINDS if relation else [None]):
                if possible(a, b, relation):
                    rows += [dict(instruction=s, trained="no" if is_held_out(a, b, relation) else "yes",
                                  task=relation or "pick up", object=a, place=b or "") for s in sentences(a, b, relation)]
    return rows


def _spelling(word):
    if word in VOCABULARY or len(word) < 3:
        return word
    swapped = [word[:i] + word[i + 1] + word[i] + word[i + 2:] for i in range(len(word) - 1)]          # "pikc", "mgu"
    fixed = [w for w in swapped if w in VOCABULARY]
    if len(word) == 3:                                              # "bol"; other changes would make "put" from "but"
        fixed += [w for w in SAME if len(w) == 4 and any(w[:i] + w[i + 1:] == word for i in range(4))]
        return fixed[0] if fixed else word
    if fixed:
        return fixed[0]
    near = difflib.get_close_matches(word, sorted(VOCABULARY), 1, 0.78)
    return near[0] if near else word


def understand(text: str) -> Meaning:
    typed = " ".join(_spelling(w) for w in re.findall(r"[a-z']+", text.lower().replace("’", "'")))
    words = set(typed.split())
    if not words:
        raise CannotDo("Please type an instruction, for example: put the apple on the plate.")
    if words & NOT:
        raise CannotDo("Please tell me what to do, not what I should not do.")
    if words == {"help"} or re.search(r"\bwhat can you do\b", typed):
        raise CannotDo("I can pick up an object, and put it in the bowl, on the plate or next to another object. I know: " + ", ".join(KINDS) + ".")
    if ASKS.match(typed):
        raise CannotDo("That sounds like a question. I can't answer questions, I only do tasks, for example: pick up the apple.")
    if words & MANY or any(int(n) > 1 for n in re.findall(r"\b\d{1,3}\b", text)):
        raise CannotDo("I can only move one object at a time. Please name one object.")
    found = list(NAMES.finditer(typed))
    things = list(dict.fromkeys(SAME[m[1]] for m in found))
    if len(things) == 3:                                            # "move the apple from the bowl to the plate"
        shorter = re.sub(rf"\b(?:from|out of|off)(?: the| top of)* {NAMES.pattern}", " ", typed)
        found = list(NAMES.finditer(shorter))
        if len({SAME[m[1]] for m in found}) == 2:
            typed, things = shorter, list(dict.fromkeys(SAME[m[1]] for m in found))
        else:
            found = list(NAMES.finditer(typed))
    wants, steps = bool(WANTS.search(typed)), NEXT_STEP.split(typed)
    if len(steps) > 1 and any(NAMES.search(x) for x in steps[:-1]) and any(
            (m := NAMES.search(x)) and not re.search(r"\b(it|this|that)\b", x[:m.start()]) for x in steps[1:]):
        raise CannotDo(f"That is more than one task. One at a time, please. First: {steps[0].strip().removeprefix('first ')}.")
    if words & CANNOT and not words & (PICKING | PUTTING) and not wants:
        raise CannotDo(f"I can't “{sorted(words & CANNOT)[0]}” yet. I can pick up an object, and put it in the bowl, "
                       "on the plate or next to another object.")
    unknown = sorted(words & OTHER_THINGS)
    if "shaker" in words and not words & {"salt", "pepper"}:
        raise CannotDo("Which one do you mean, the salt shaker or the pepper shaker?")
    if unknown or not things:
        what = f"I don't know “{unknown[0]}”. " if unknown else "I don't see an object I know in that. "
        raise CannotDo(what + "I know: " + ", ".join(KINDS) + ".")
    if len(things) > 2:
        raise CannotDo("That is more than two objects. One task at a time, please.")

    a, b = things[0], things[1] if len(things) == 2 else None
    last = found[0].end()
    said = next((r for r, how in RELATIONS if re.search(rf"\b({how})\b", typed[last:])), "")
    if words & NOT_A_PLACE and (b or words & PUTTING):
        raise CannotDo("I only know three places: in the bowl, on the plate, and next to another object.")
    if not b:
        place = re.search(r"\b(in|into|inside|on|onto|on top of|next to|beside|near)( the)?\s*$", typed[:found[0].start()])
        if place and words & PUTTING:                               # "put the fruit in the bowl"
            raise CannotDo(f"What should I put {place[1]} the {a}? I know: " + ", ".join(k for k in KINDS if k != a) + ".")
        if len(found) > 1 and said in ("in", "on", "next to"):
            raise CannotDo(f"I need two different objects, not the {a} twice.")
        if words & PUTTING and words & {"table", "down", "back"}:
            raise CannotDo(f"I can't put the {a} just on the table yet. I can put it in the bowl, on the plate or next to another object.")
        if words & PUTTING - ({"bring"} if wants else set()) or said in ("in", "on", "next to"):
            raise CannotDo(f"Where should the {a} go? I can put it in the bowl, on the plate or next to another object.")
        if not words & PICKING and not wants:
            raise CannotDo(f"What should I do with the {a}? For example: pick up the {a}.")
        relation = ""
    else:
        second = next(m for m in found if SAME[m[1]] == b)
        between = typed[last:second.start()]
        said = next((r for r, how in RELATIONS if re.search(rf"\b({how})\b", between)), "")
        before = re.search(r"\b(next to|beside|near|in|into|inside|on|onto|on top of)( the)?\s*$", typed[:found[0].start()])
        if before and not said:                                     # "on the plate put the apple"
            a, b = b, a
            said = next(r for r, how in RELATIONS if re.search(rf"\b({how})\b", before[1]))
        holds = KINDS[b].holds
        away = re.search(r"\b(out of|off|from)( the)?( top of)?( the)?\s*$", between) and words & PICKING
        if words & {"pick", "lift"} and not words & PUTTING or away:        # "pick up the apple next to the mug"
            if "and" in words:
                raise CannotDo(f"What should I do with the {b}? One task at a time, please.")
            b, relation = None, ""
        elif "together" in words and words & PUTTING and not said:
            relation = "next to"
        elif not said:
            raise CannotDo(f"Where should the {a} go: next to the {b}" + (f", or {holds} it?" if holds else "?"))
        elif said == "next to":
            relation = "next to"
        elif said == "to":
            relation = holds if holds and possible(a, b, holds) else "next to"
        else:
            relation = holds or said                                # "in the plate" means on it
    if KINDS[a].grasp == "none":
        raise CannotDo(f"I can't pick up the {a}. I can only put things on it or next to it.")
    if not possible(a, b, relation):
        why = f"The {a} doesn't fit in the {b}." if KINDS[b].holds == "in" else \
            f"I can't put the {a} on the {b}." if KINDS[b].holds else f"Nothing can go {said} the {b}."
        raise CannotDo(f"{why} I can put it next to the {b}.")
    known = sentences(a, b, relation)
    note = "I can lift it, but I can't hand it to you." if wants and not b else ""
    return Meaning((a, b, relation), typed if typed in known else known[0], typed, not is_held_out(a, b, relation), note)
