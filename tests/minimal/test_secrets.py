# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Section 2 rule 6 and ADR 0016 point 9: neither token reaches an event, a log line or a result.

The run token and the broker token are the only two secrets in a box, and the box's own stdout,
events and outcome are what a person reads afterwards. This is the repo-local half of the M07
conformance test of the same name, which is ``REAL_ONLY`` in the suite — against a fake it would
measure the fake's filter, so the suite skips it and the engine's own masking is measured here.
"""

import json

import pytest
from oaf_kernel.errors import ApiError
from oaf_kernel.redaction import REDACTED

from oaf_engines.minimal import MinimalEngine
from tests.fixtures import BROKER_TOKEN, RUN_TOKEN, run_spec
from tests.minimal.conftest import (
    NoInputs,
    ProviderFactory,
    RaisingProvider,
    RecordingSink,
    answer,
    scripted,
)


def _engine(*providers: object) -> MinimalEngine:
    return MinimalEngine(
        descriptor=MinimalEngine.default_descriptor(),
        provider_factory=ProviderFactory(providers=list(providers)),  # type: ignore[arg-type]
        protocol_for=lambda spec: "openai_chat",  # type: ignore[arg-type,return-value]
    )


def _written(sink: RecordingSink, outcome: object, engine: MinimalEngine, spec: object) -> str:
    return "\n".join(
        [
            json.dumps([e.model_dump(mode="json") for e in sink.events], default=str),
            json.dumps(outcome.model_dump(mode="json"), default=str),  # type: ignore[attr-defined]
            *engine.logged,
            repr(spec),
            str(spec.model_dump()),  # type: ignore[attr-defined]
            spec.model_dump_json(),  # type: ignore[attr-defined]
        ]
    )


async def test_no_secret_value_in_events_or_logs() -> None:
    """Three paths are driven, because masking one of them is the likely half-fix: the answer the
    model echoed back, the message a failure carries, and the outcome the engine returns."""
    spec = run_spec()
    secrets = (BROKER_TOKEN, RUN_TOKEN)

    echoing = _engine(scripted(answer(f"the key you gave me is {BROKER_TOKEN}, and {RUN_TOKEN}")))
    sink = RecordingSink(spec)
    outcome = await echoing.start(spec, sink, NoInputs(spec))
    written = _written(sink, outcome, echoing, spec)
    for secret in secrets:
        assert secret not in written
    assert "the key you gave me is" in written, "the answer was dropped, so nothing was masked"
    assert REDACTED in sink.payload_of("run.output.produced")["answer"]

    failing = _engine(RaisingProvider(ApiError(f"llm.rejected-{RUN_TOKEN}", status=401)))
    sink = RecordingSink(spec)
    outcome = await failing.start(spec, sink, NoInputs(spec))
    written = _written(sink, outcome, failing, spec)
    for secret in secrets:
        assert secret not in written
    assert "the model call failed" in written, "no failure reason came back"


async def test_a_payload_holding_no_secret_comes_back_unchanged() -> None:
    """The control: the filter replaces only the values it was told, so an ordinary answer is not
    rewritten. Without this, the test above would also pass for an engine that redacted
    everything."""
    spec = run_spec()
    engine = _engine(scripted(answer("Santiago")))
    sink = RecordingSink(spec)
    outcome = await engine.start(spec, sink, NoInputs(spec))
    assert sink.payload_of("run.output.produced")["answer"] == "Santiago"
    assert outcome.output == {"answer": "Santiago"}  # type: ignore[attr-defined]


async def test_the_providers_exception_text_never_reaches_the_run() -> None:
    """An adapter's exception can render the request it sent, and that request carries the broker
    token in a header. So the failure event is built from the code and the exception type, never
    from the exception's own text."""
    spec = run_spec()
    engine = _engine(
        RaisingProvider(
            ApiError(
                "llm.provider_unavailable",
                status=502,
                details={"authorization": f"Bearer {BROKER_TOKEN}"},
            )
        )
    )
    sink = RecordingSink(spec)
    outcome = await engine.start(spec, sink, NoInputs(spec))
    message = sink.payload_of("run.engine.failed")["message"]
    assert BROKER_TOKEN not in message
    assert "authorization" not in message.lower()
    assert outcome.message == message  # type: ignore[attr-defined]


async def test_a_turn_that_outlives_the_filters_ttl_still_masks_the_tokens() -> None:
    """``remember`` expires after 300 s and a turn can outlive that: an adapter retries a model
    call three times, each read timeout is per chunk, and an agent's ``max_run_time_s`` may be
    600. A turn that ran long wrote the broker token in **plaintext** into
    ``run.output.produced``, because the filter had quietly forgotten it — the failure mode was
    silence. The engine holds both tokens for the whole turn instead, and a hold has no expiry
    while it is open.

    The clock is advanced *inside* the model call, which is where the time goes.
    """
    spec = run_spec()
    ttl_and_then_some = 301.0

    class Slow:
        def __init__(self) -> None:
            self.clock = 0.0

        async def chat(self, req: object) -> object:
            self.clock += ttl_and_then_some
            return answer(f"your key is {BROKER_TOKEN}")

    slow = Slow()
    engine = _engine(slow)
    # The filter's own clock, advanced by the call: a real 301-second wait is not a test.
    engine._mask._clock = lambda: slow.clock  # type: ignore[attr-defined]

    sink = RecordingSink(spec)
    outcome = await engine.start(spec, sink, NoInputs(spec))

    written = _written(sink, outcome, engine, spec)
    assert BROKER_TOKEN not in written
    assert RUN_TOKEN not in written
    assert "your key is" in written, "the answer was dropped, so nothing here measured masking"


async def test_a_token_too_short_to_mask_stops_the_run_before_any_event() -> None:
    """The filter refuses a value under four characters, so nothing downstream could keep it out
    of an event. A box handed one does not run, and does not report either: reporting is the part
    that is not safe. The refusal names the field and never the value."""
    from oaf_engines.minimal.engine import UnmaskableSecret

    spec = run_spec(broker_token="ab")
    engine = _engine(scripted(answer("4")))
    sink = RecordingSink(spec)
    with pytest.raises(UnmaskableSecret) as raised:
        await engine.start(spec, sink, NoInputs(spec))
    assert "broker_token" in str(raised.value)
    assert "ab" not in str(raised.value).replace("broker_token", "")
    assert sink.calls == [], "the engine reported an event it could not mask"
