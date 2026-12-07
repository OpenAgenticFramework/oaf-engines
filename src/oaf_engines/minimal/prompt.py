# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The messages one turn is made of (S7; ruling S0-2), and the conversation before it (S34).

The system turn is the frozen definition's prompt and guidelines — the agent as it was published,
never anything read at run time. The user turn is the run's input: ``input.message`` is the text,
and every other key is rendered as **one** JSON block after it (S0-2). An input with neither (no
key, or only a blank ``message``) is a run of an agent that needs no input (M06 *Amendments
(2026-11-27, OpenAgenticFramework#593)* point 4): ``build_user_turn`` answers ``None`` for it, and a
one-shot run sends ``empty_input_turn()`` instead, the fixed platform text ``EMPTY_INPUT_TURN``, so
the model always gets a non-empty user turn. A long-lived run with an empty start input still waits
for its first queued input, as before.

From ``minimal@0.3.0`` (M07 *The minimal engine in slices 3 and 4*) a run may carry the prior turns
of its thread in ``EngineRunSpec.conversation``, filled and capped by M9. They go between the system
turn and the new user turn, each as a message of its own role, oldest first:
``[system, *conversation, user]``. A prior turn is the thread's text, not the publisher's: it is
never folded into the system turn, so nothing a user once wrote can speak with the agent's voice.
"""

import json
from collections.abc import Sequence
from typing import Any

from oaf_kernel.contracts.m06_agents import ConversationTurn, FrozenAgent
from oaf_kernel.providers import Message, TextPart

__all__ = [
    "EMPTY_INPUT_TURN",
    "EMPTY_TURN_TEXT",
    "MESSAGE_KEY",
    "build_conversation_turns",
    "build_messages",
    "build_system_turn",
    "build_user_turn",
    "empty_input_turn",
]

#: The run input key that carries the user's turn (S0-2).
MESSAGE_KEY = "message"

#: The user turn of a run whose input carries nothing (M06 *Amendments (2026-11-27,
#: OpenAgenticFramework#593)* point 4). Platform text, not input: the run's stored input is
#: unchanged. The same words as ``oaf_kernel.agent_input.EMPTY_INPUT_TURN``; this engine does not
#: import it so it runs on a kernel from before that module.
EMPTY_INPUT_TURN = "Run your task."

#: What an empty or whitespace-only prior turn is sent as (some providers refuse an empty block).
EMPTY_TURN_TEXT = " "


def build_system_turn(definition: FrozenAgent) -> Message | None:
    """The published prompt, and the guidelines under it when the definition has any.

    ``None`` when the definition carries neither: ``AgentConfiguration.prompt`` has no minimum
    length, and a system message holding an empty text part is a block some providers refuse and
    none can use. An agent with no prompt is a user turn and nothing else.
    """
    parts = [definition.configuration.prompt, definition.configuration.guidelines]
    text = "\n\n".join(part for part in parts if part and part.strip())
    if not text:
        return None
    return Message(role="system", parts=[TextPart(text=text)])


def build_user_turn(task_input: dict[str, Any]) -> Message | None:
    """The run's input as one user turn, or ``None`` when it carries nothing to ask.

    The other keys are serialised with ``default=str`` so a value JSON cannot represent reaches the
    model as text rather than raising out of the engine: the run's input is data M09 accepted, and
    a turn the engine cannot render is not an agent-level failure to invent a code for.
    """
    message = task_input.get(MESSAGE_KEY)
    others = {key: value for key, value in task_input.items() if key != MESSAGE_KEY}
    blocks: list[str] = []
    if isinstance(message, str):
        # Stripped before deciding, as ``build_system_turn`` does: ``{"message": "   "}`` is not a
        # turn, and sending it spends the tenant's budget on a call that cannot be answered. A
        # blank ``message`` with no other key leaves nothing, so the engine sends
        # ``empty_input_turn()`` instead of asking the model to answer whitespace (#593).
        if message.strip():
            blocks.append(message)
    elif message is not None:
        # A ``message`` that is not a string is still the user's turn; it is rendered with the
        # other keys rather than dropped, which is what a caller who sent one would expect.
        others = {MESSAGE_KEY: message, **others}
    if others:
        blocks.append(json.dumps(others, ensure_ascii=False, sort_keys=True, default=str))
    if not blocks:
        return None
    return Message(role="user", parts=[TextPart(text="\n\n".join(blocks))])


def empty_input_turn() -> Message:
    """The one-shot user turn of an input with nothing in it: ``EMPTY_INPUT_TURN`` alone."""
    return Message(role="user", parts=[TextPart(text=EMPTY_INPUT_TURN)])


def build_conversation_turns(conversation: Sequence[ConversationTurn]) -> list[Message]:
    """The thread's prior turns as plain ``user`` and ``assistant`` messages, oldest first.

    The role is the turn's own and only ever ``user`` or ``assistant`` (the kernel's
    ``ConversationTurn`` admits nothing else): a turn is never rendered as ``system``. Every turn
    is sent, in order, with its text as stored: dropping a turn would change the conversation the
    user had. The one substitution is a turn whose text is empty or only whitespace, which is sent
    as a single space (``EMPTY_TURN_TEXT``), because an empty text part is a block some providers
    refuse.
    """
    return [
        Message(
            role=turn.role,
            parts=[TextPart(text=turn.text if turn.text.strip() else EMPTY_TURN_TEXT)],
        )
        for turn in conversation
    ]


def build_messages(
    definition: FrozenAgent, conversation: Sequence[ConversationTurn], user_turn: Message
) -> list[Message]:
    """``[system, *conversation, user]`` (M07 *The minimal engine in slices 3 and 4*); the system
    turn is left out when the definition has no prompt and no guidelines."""
    system = build_system_turn(definition)
    return [
        *([system] if system is not None else []),
        *build_conversation_turns(conversation),
        user_turn,
    ]
