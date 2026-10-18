"""The question stream used by the load test. IDENTICAL in project1 and project2.

Real support traffic repeats itself. The stream mixes:
  * exact      - the same question again (maybe different case/spacing)  -> exact cache can hit
  * paraphrase - same meaning, different words                           -> only a semantic cache can hit
  * unique     - one-off questions, incl. near-miss "traps"              -> should go to the LLM
A fixed seed makes both projects receive the very same stream.
"""

import json
import random
from dataclasses import dataclass
from pathlib import Path

WEIGHTS = {"exact": 0.40, "paraphrase": 0.35, "unique": 0.25}


@dataclass
class Question:
    text: str
    expected_topic: str
    kind: str  # "exact" | "paraphrase" | "unique"


def load_questions(path=Path(__file__).parent / "questions.json") -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_stream(n: int, seed: int = 42, data: dict | None = None) -> list[Question]:
    data = data or load_questions()
    rng = random.Random(seed)
    one_offs = data["unique"] + data["traps"]
    stream = []
    for _ in range(n):
        kind = rng.choices(list(WEIGHTS), weights=list(WEIGHTS.values()))[0]
        if kind == "unique":
            q = rng.choice(one_offs)
            stream.append(Question(q["text"], q["topic"], kind))
            continue
        group = rng.choice(data["groups"])
        pool = [group["canonical"], *group["repeats"]] if kind == "exact" else group["paraphrases"]
        stream.append(Question(rng.choice(pool), group["topic"], kind))
    return stream
