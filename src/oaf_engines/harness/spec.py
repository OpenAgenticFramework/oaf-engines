# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``load_spec()``: the ``EngineRunSpec`` as it reaches a box (M07 section 2, amended by S0-1).

M09 puts every ``EngineRunSpec`` field except the run token, the broker token and the fencing into
``BoxSpec.engine_spec``, so the file holds no secret, and M10 writes it to the tmpfs file
``/run/oaf/spec.json`` (``0400``) beside ``/run/oaf/run_token`` and ``/run/oaf/fencing``
(P2-G4). The broker token arrives as ``OAF_BROKER_TOKEN``, which is the box's provider API-key
setting (M10 ``start_box``).

Those four places and **no other file or environment variable**, which the contract states and
``test_load_spec_reads_no_other_environment_variable`` holds. ``OAF_API_URL`` and ``OAF_BROKER_URL``
are set in the box as well (S4) and are deliberately not read here: the API base URL and the broker
routes are fields of the spec M09 built, and reading an environment copy would let the two disagree
with nothing to say which won.

**Why a plain exception and not an M07 code.** A box whose spec file is missing or malformed is a
broken release or a broken runner, not a request a client made — the same reasoning the kernel gives
for ``list_engines`` raising on a malformed descriptor file. There is no section 5 code for it, and
inventing one would put a code in ``run.engine.failed`` that M07 does not own.
"""

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from oaf_kernel.contracts.m07_engines import EngineRunSpec
from pydantic import SecretStr, ValidationError

__all__ = [
    "BROKER_TOKEN_ENV",
    "FENCING_FILE",
    "MIN_MASKABLE_LENGTH",
    "RUN_DIR",
    "RUN_TOKEN_FILE",
    "SPEC_FILE",
    "BOX_FILES",
    "SpecUnavailable",
    "broker_token_from",
    "load_spec",
]

#: The tmpfs directory M10 writes the box's three files into (P2-G4, S0-1).
RUN_DIR = Path("/run/oaf")
SPEC_FILE = "spec.json"
RUN_TOKEN_FILE = "run_token"
FENCING_FILE = "fencing"
#: The three files M10 writes, in the order it writes them.
BOX_FILES = (RUN_TOKEN_FILE, FENCING_FILE, SPEC_FILE)

#: The one environment variable this module reads.
BROKER_TOKEN_ENV = "OAF_BROKER_TOKEN"

#: The shortest value ``MaskingFilter`` will mask. Shorter, and it refuses rather than pretend:
#: such a span would match ordinary text.
MIN_MASKABLE_LENGTH = 4

#: The three fields the spec file must not carry, because they are the run's secrets and its claim
#: generation, each delivered by its own channel (S0-1).
_SECRET_FIELDS = ("run_token", "broker_token", "fencing")


class SpecUnavailable(RuntimeError):
    """The box's run spec could not be read. Carries no secret value: every message in this
    module names a file, a field or an environment variable, never a value read from one."""


def _read(run_dir: Path, name: str) -> str:
    path = run_dir / name
    try:
        return path.read_text("utf-8")
    except FileNotFoundError as missing:
        raise SpecUnavailable(f"the box file {name} is missing from {run_dir}") from missing
    except UnicodeDecodeError:
        # A ``ValueError``, so neither of the clauses below caught it: a token file written with
        # the wrong encoding left ``load_spec`` with a traceback instead of the refusal this
        # module documents, and the box died on status 1 rather than saying what was wrong. The
        # offending byte is not quoted: it is one byte of a token.
        raise SpecUnavailable(f"the box file {name} in {run_dir} is not UTF-8 text") from None
    except OSError as unreadable:
        # ``strerror`` and not the exception: ``OSError``'s own text includes the filename, which
        # is fine, while a subclass could carry more. The file name is already in the message.
        raise SpecUnavailable(
            f"the box file {name} in {run_dir} could not be read: {unreadable.strerror}"
        ) from unreadable


def _token(name: str, text: str) -> SecretStr:
    """A token file's one value: the text with a single trailing newline removed and nothing else.

    Not ``strip()``: a token may legitimately end in ``=`` padding or hold a space, and a token
    altered by a strip authenticates as nobody — which reaches the run as
    ``auth.unauthenticated``, a report about a file that was written correctly.

    A value the masking filter cannot mask (under four characters) is refused: nothing downstream
    could then keep it out of an event, and a box that cannot mask its own secret must not start.
    """
    value = text.removesuffix("\n")
    if len(value) < MIN_MASKABLE_LENGTH:
        raise SpecUnavailable(f"the run's {name} is too short to be masked")
    return SecretStr(value)


def _fencing(text: str) -> int:
    """The claim's generation: an integer of 1 or more.

    Surrounding whitespace is allowed (the file is written with a trailing newline); anything else
    is refused rather than defaulted. A box that guessed a generation would be a stale claim
    writing events under a number M09 happens to accept.
    """
    try:
        fencing = int(text.strip())
    except ValueError as not_an_int:
        raise SpecUnavailable(
            f"the box file {FENCING_FILE} does not hold a claim generation"
        ) from not_an_int
    if fencing < 1:
        raise SpecUnavailable(f"the box file {FENCING_FILE} holds a generation below 1")
    return fencing


def broker_token_from(env: Mapping[str, str]) -> str:
    """The broker token from the box's environment, or a refusal naming the variable.

    Its own function because the readiness wait asks it first: the environment is fixed when the
    container starts, so a missing token is never something to wait for.
    """
    broker_token = env.get(BROKER_TOKEN_ENV)
    if not broker_token:
        raise SpecUnavailable(f"{BROKER_TOKEN_ENV} is not set in the box's environment")
    return broker_token


def load_spec(
    *,
    run_dir: Path = RUN_DIR,
    env: Mapping[str, str] | None = None,
) -> EngineRunSpec:
    """The run spec for this box.

    ``run_dir`` and ``env`` are arguments so a test can point at a temporary directory and a
    mapping of its own; the defaults are the contract's two sources, and nothing in the box passes
    anything else.
    """
    if env is None:
        env = os.environ

    broker_token = broker_token_from(env)
    text = _read(run_dir, SPEC_FILE)
    try:
        engine_spec: Any = json.loads(text)
    except json.JSONDecodeError as not_json:
        # ``msg`` and the position, never the document: the text is the spec file's own content.
        raise SpecUnavailable(
            f"the box file {SPEC_FILE} is not valid JSON: {not_json.msg} at line {not_json.lineno}"
        ) from not_json
    if not isinstance(engine_spec, dict):
        raise SpecUnavailable(f"the box file {SPEC_FILE} does not hold an object")

    carried = [field for field in _SECRET_FIELDS if field in engine_spec]
    if carried:
        raise SpecUnavailable(
            f"the box file {SPEC_FILE} carries {', '.join(carried)}, which S0-1 keeps out of it"
        )

    fields = {
        **engine_spec,
        "fencing": _fencing(_read(run_dir, FENCING_FILE)),
        "run_token": _token("run_token", _read(run_dir, RUN_TOKEN_FILE)),
        "broker_token": _token(BROKER_TOKEN_ENV, broker_token),
    }
    try:
        return EngineRunSpec.model_validate(fields)
    except ValidationError as invalid:
        # ``include_input=False``, and this is the reason the refusal is rebuilt here rather than
        # let out: the kernel measured that a structured ``ValidationError`` carries the offending
        # input, and for a ``missing`` error that input is the whole mapping — which at this point
        # holds both tokens. ``SecretStr`` keeps them out of the *rendered* text; it does not keep
        # them out of ``errors()``, and an exception that escapes is usually logged.
        named = ", ".join(
            ".".join(str(part) for part in error["loc"]) or "(root)"
            for error in invalid.errors(include_input=False)
        )
        raise SpecUnavailable(
            f"the box file {SPEC_FILE} is not an engine run spec; fields: {named}"
        ) from None
