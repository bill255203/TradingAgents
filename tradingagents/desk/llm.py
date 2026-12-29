"""The model behind a desk agent: the configured one, or canned answers for a run without a key."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from tradingagents.agents.structured import bind_structured
from tradingagents.llm_clients import create_tier_client, tier_provider


class DeskError(RuntimeError):
    """The desk cannot go on; the message says why. Nothing goes to a person half-checked."""


class CannedLLM:
    """Answers read from a JSON file, ``{schema name: answer}``. Shows the flow; judges nothing."""

    def __init__(self, path: str | Path):
        self.answers = json.loads(Path(path).read_text(encoding="utf-8"))
        self.label = f"CANNED ANSWERS from {Path(path).name}, not a model"

    def with_structured_output(self, schema: type[BaseModel]) -> Any:
        answers = self.answers

        class _Bound:
            def invoke(self, _prompt: Any) -> BaseModel:
                return schema.model_validate(answers[schema.__name__])

        return _Bound()


def desk_llm(config: dict, tier: str, canned: str | None = None) -> tuple[Any, str]:
    """(the model, a label saying what answered). ``tier`` is ``quick`` or ``deep``."""
    if canned:
        llm = CannedLLM(canned)
        return llm, llm.label
    llm = create_tier_client(config, tier).get_llm()
    return llm, f"{tier_provider(config, tier)}/{config[f'{tier}_think_llm']}"


def ask(llm: Any, schema: type[BaseModel], system: str, user: str, name: str) -> Any:
    """One structured answer. No free-text fallback: the program acts on the fields, and
    fields guessed out of prose are not what the agent said."""
    prompt = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    bound = bind_structured(llm, schema, name)
    if bound is None:
        raise DeskError(f"The {name}'s model cannot give structured answers; choose another model.")
    try:
        answer = bound.invoke(prompt)
    except Exception as exc:  # a provider error or an answer outside the schema
        raise DeskError(f"The {name} gave no usable answer ({type(exc).__name__}): {str(exc)[:300]}") from exc
    if answer is None:
        raise DeskError(f"The {name} gave no usable answer; there is nothing to act on.")
    return answer
