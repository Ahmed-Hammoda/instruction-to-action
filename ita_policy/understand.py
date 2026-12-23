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
PICKING = {"pick", "lift", "grab", "take", "get", "raise", "hold"}
PUTTING = {"put", "place", "move", "set", "drop", "bring", "carry", "lay", "leave"}
CANNOT = {"open", "close", "push", "pull", "pour", "wash", "clean", "cut", "turn", "press", "throw", "stack", "give",
          "shake", "fill", "wipe", "slide", "rotate", "flip", "eat", "find", "show", "go", "fly", "switch", "cook"}
NOT_A_PLACE = {"behind", "left", "right", "under", "below", "above", "between", "away", "front", "around"}
NOT = {"not", "dont", "don't", "never", "without", "except"}
RELATIONS = [("next to", r"next to|beside|besides|near|close to|by|alongside|together with"),
             ("in", r"in|into|inside"), ("on", r"on|onto|upon|over|on top of"), ("to", r"to|with|at")]
FILLER = {"the", "and", "it", "up", "please", "you", "can", "could", "then", "top", "from", "table", "your", "this",
          "that", "a", "an", "of", "red", "green", "blue", "white", "robot", "now", "down", "there", "here", "next", "is"}
OTHER_THINGS = {"banana", "orange", "lemon", "bread", "knife", "fork", "spoon", "pan", "pot", "kettle", "book", "phone",
                "plant", "lettuce", "drawer", "door", "fridge", "box", "basket", "lamp", "chair", "ball", "cube", "vase"}
VOCABULARY = {w for k in SAME for w in k.split()} | {w for _, r in RELATIONS for w in re.findall(r"[a-z]+", r)} \
    | PICKING | PUTTING | CANNOT | NOT_A_PLACE | NOT | FILLER | OTHER_THINGS
NAMES = re.compile(r"\b(" + "|".join(sorted(SAME, key=len, reverse=True)) + r")\b")


class CannotDo(ValueError):
    """The sentence is not a task this robot has. The message says why, for the person who typed it."""


@dataclass
class Meaning:
    words: tuple                       # (object, place or None, relation), as HouseEnv.reset takes it
    sentence: str                      # the same task in wording the robot was trained with
    typed: str                         # what was typed, lower case and with spelling fixed
    trained: bool                      # was this combination in the training demos?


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
    if word in VOCABULARY or len(word) < 4:
        return word
    near = difflib.get_close_matches(word, sorted(VOCABULARY), 1, 0.78)
    return near[0] if near else word


def understand(text: str) -> Meaning:
    typed = " ".join(_spelling(w) for w in re.findall(r"[a-z']+", text.lower().replace("’", "'")))
    words = set(typed.split())
    if not words:
        raise CannotDo("Please type an instruction, for example: put the apple on the plate.")
    if words & NOT:
        raise CannotDo("Please tell me what to do, not what I should not do.")
    found = list(NAMES.finditer(typed))
    things = list(dict.fromkeys(SAME[m[1]] for m in found))
    if words & CANNOT and not words & (PICKING | PUTTING):
        raise CannotDo(f"I can't “{sorted(words & CANNOT)[0]}” yet. I can pick up an object, and put it in the bowl, "
                       "on the plate or next to another object.")
    unknown = sorted(words & OTHER_THINGS)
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
        if len(found) > 1 and said in ("in", "on", "next to"):
            raise CannotDo(f"I need two different objects, not the {a} twice.")
        if words & PUTTING or said in ("in", "on", "next to"):
            raise CannotDo(f"Where should the {a} go? I can put it in the bowl, on the plate or next to another object.")
        if not words & PICKING:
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
        if words & {"pick", "lift"} and not words & PUTTING:        # "pick up the apple next to the mug"
            if "and" in words:
                raise CannotDo(f"What should I do with the {b}? One task at a time, please.")
            b, relation = None, ""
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
    return Meaning((a, b, relation), typed if typed in known else known[0], typed, not is_held_out(a, b, relation))
