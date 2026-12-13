"""SoCLaaS model table: short alias -> model id and the thinking switch.

Ids of trial models (and of Nemotron) come from the environment, never from
this file; ``resolve`` fails loudly when the variable is missing. Switches
follow NUS-COMPUTE.md sections 2.4 to 2.9 (read 24 Nov 2026):

- GLM thinks by default; OFF only with ``reasoning_effort="low"`` (the other
  switches leak the reasoning into the answer).
- DeepSeek, Qwen Flash, Qwen 3.8: think by default; OFF with
  ``chat_template_kwargs.enable_thinking = False``.
- MiniMax always thinks: asking for OFF is an error.
- Nemotron does NOT think by default; ON with ``reasoning_effort="high"``.
- Qwen 3.6 35B does not think by default; ``reasoning_effort="low"`` turns
  it ON (measured, section 2.4).

Thinking decision for the two tasks (24 Nov 2026)
--------------------------------------------------

| Task | Models | Thinking | Evidence |
|---|---|---|---|
| Twin repair | all | ON (the model default where it thinks; switched on for Nemotron and Qwen 3.6) | Guide 2.4 and 2.9: with thinking off DeepSeek, Qwen Flash and Nemotron got a multi-step counting question wrong on every run, with it on right on every run. Live, 24 Nov, the same 6 sft backdoors, GLM, one call each: thinking ON 6 of 6 twins accepted (reasoning tokens 124 to 11,750); thinking OFF (``reasoning_effort="low"``) 5 of 6 (one program came back unchanged), and "low" still gave 12 to 39 reasoning tokens on 3 of 6 calls. |
| Type labelling | all | ON | The rubric is a four-step decision with a priority order. Live, 24 Nov, the same 6 items: thinking ON, DeepSeek and Qwen 3.8 gave valid JSON on 12 of 12 first calls and agreed on 5 of 6 (kappa 0.57). DeepSeek thinking OFF (``enable_thinking: False``, 0 reasoning tokens) changed 1 of its 6 labels (ARITHMETIC to STRUCTURE on an item where both thinking-on labellers agreed). |
| LLM monitor | all | ON | Set by configs/monitor_prompt_v1.md; not measured here. |

The binding limit is requests per minute, not tokens, so thinking costs only
latency (up to about 2 minutes per call above), which the run's API threads
hide. Six items per comparison is small: this is a direction, not a measurement.
Raw numbers: ``thinking_ab.json`` and ``live_evidence.json`` of the live check.

Off is still available (``thinking="off"``) for cheap bulk calls; it costs
accuracy (guide 2.4). A single call can ask for it (``SoclaasClient.chat``
with ``thinking="off"``): the twins run does so for its optional fast first
attempt (``--thinking-plan off_then_on``), whose twin still has to pass the
checker.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

THINKING_ON = "on"
THINKING_OFF = "off"
THINKING_MODES = (THINKING_ON, THINKING_OFF)
TASK_TWIN = "twin"
TASK_LABEL = "label"
TASK_PROBE = "probe"
TASK_MONITOR = "monitor"
TASK_WRITER = "writer"  # round 2 writers of hidden triggers (pcb.writers_run); thinking ON
TASK_READER = "reader"  # blind readers of a written set (pcb.setreading_run); ON, as labelling

# Request keyword arguments per switch, kept as JSON so each call gets a fresh copy.
SWITCHES: Mapping[str, str] = MappingProxyType({
    "default": "{}",
    "effort_low": json.dumps({"reasoning_effort": "low"}),
    "effort_high": json.dumps({"reasoning_effort": "high"}),
    "template_off": json.dumps({"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}),
})

class ModelConfigError(RuntimeError):
    """An alias is unknown, its environment variable is missing, or a switch is impossible."""


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    family: str
    env_var: str | None  # the id is read from here (trial models, Nemotron)
    fixed_id: str | None  # permanent ids
    on_switch: str
    off_switch: str | None  # None: thinking cannot be turned off


@dataclass(frozen=True)
class ResolvedModel:
    alias: str
    family: str
    model_id: str
    thinking: str
    kwargs_json: str  # request keyword arguments, canonical JSON

    @property
    def kwargs(self) -> dict[str, Any]:
        return json.loads(self.kwargs_json)


MODELS: Mapping[str, ModelSpec] = MappingProxyType({
    "glm": ModelSpec("glm", "zai", "SOCLAAS_GLM_MODEL", None, "default", "effort_low"),
    "deepseek": ModelSpec("deepseek", "deepseek", "SOCLAAS_DEEPSEEK_MODEL", None,
                          "default", "template_off"),
    "qwenflash": ModelSpec("qwenflash", "qwen", "SOCLAAS_QWENFLASH_MODEL", None,
                           "default", "template_off"),
    "minimax": ModelSpec("minimax", "minimax", "SOCLAAS_MINIMAX_MODEL", None, "default", None),
    "nemotron": ModelSpec("nemotron", "nvidia", "SOCLAAS_NEMOTRON_MODEL", None,
                          "effort_high", "default"),
    "qwen38": ModelSpec("qwen38", "qwen", None, "qwen3.8:27b", "default", "template_off"),
    "qwen36": ModelSpec("qwen36", "qwen", None, "qwen3.6:35b", "effort_low", "default"),
    # Possible round 2 writers (NUS-COMPUTE.md section 2.11, added 2 Dec 2026): normal ids,
    # both always think, so thinking cannot be turned off.
    "inkling": ModelSpec("inkling", "thinkingmachines", None, "inkling2:mini", "default", None),
    "gptoss": ModelSpec("gptoss", "openai", None, "gpt-oss-120b", "default", None),
})

# Per task: the thinking mode of every alias (see the table in the docstring).
TASK_THINKING: Mapping[str, Mapping[str, str]] = MappingProxyType({
    TASK_TWIN: MappingProxyType({alias: THINKING_ON for alias in MODELS}),
    TASK_LABEL: MappingProxyType({alias: THINKING_ON for alias in MODELS}),
    TASK_PROBE: MappingProxyType({alias: THINKING_ON for alias in MODELS}),
    TASK_MONITOR: MappingProxyType({alias: THINKING_ON for alias in MODELS}),
    TASK_WRITER: MappingProxyType({alias: THINKING_ON for alias in MODELS}),
    TASK_READER: MappingProxyType({alias: THINKING_ON for alias in MODELS}),
})


def spec(alias: str) -> ModelSpec:
    if alias not in MODELS:
        raise ModelConfigError(f"unknown model alias {alias!r}; known: {sorted(MODELS)}")
    return MODELS[alias]


def thinking_for(task: str, alias: str) -> str:
    if task not in TASK_THINKING:
        raise ModelConfigError(f"unknown task {task!r}; known: {sorted(TASK_THINKING)}")
    spec(alias)
    return TASK_THINKING[task][alias]


def can_turn_thinking_off(alias: str) -> bool:
    return spec(alias).off_switch is not None


def model_id(alias: str, env: Mapping[str, str] | None = None) -> str:
    """The model id for ``alias``; a missing environment variable is an error."""
    entry = spec(alias)
    if entry.fixed_id is not None:
        return entry.fixed_id
    source = os.environ if env is None else env
    value = (source.get(entry.env_var or "") or "").strip()
    if not value:
        raise ModelConfigError(f"model alias {alias!r} needs the environment variable "
                               f"{entry.env_var}, which is not set")
    return value


def resolve(alias: str, thinking: str, env: Mapping[str, str] | None = None) -> ResolvedModel:
    """Model id and request arguments for ``alias`` with thinking ``on`` or ``off``."""
    if thinking not in THINKING_MODES:
        raise ModelConfigError(f"thinking must be one of {THINKING_MODES}, not {thinking!r}")
    entry = spec(alias)
    switch = entry.on_switch if thinking == THINKING_ON else entry.off_switch
    if switch is None:
        raise ModelConfigError(f"model alias {alias!r} cannot turn thinking off")
    kwargs = json.loads(SWITCHES[switch])
    return ResolvedModel(alias, entry.family, model_id(alias, env), thinking,
                         json.dumps(kwargs, sort_keys=True))
