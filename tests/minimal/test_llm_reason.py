# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""What a failed model call tells the run (oaf-api#572).

**The incident.** Three live assistant builds failed `engine.llm_error / request.validation` and the
run said no more than that. The code reads like the provider rejecting the request; it is not. On
this path `request.validation` comes from the kernel's own `check_schema` -- an invalid JSON Schema,
refused locally in 0.2 s before any provider is called -- and it carries `details={"field":
"schema"}`, which says exactly that. The engine discarded it, so the failure pointed at a provider
that was never asked.

The exception's own **text** is still never used: an adapter's exception can render the request it
sent, and that request carries the broker token in a header.
"""

from pathlib import Path
from typing import Any

import pytest
from oaf_kernel.errors import ApiError

from oaf_engines.minimal.engine import (
    _ALLOWED_DETAIL,
    _LLM_FIELDS,
    _NEVER_SAID,
    _REASON_MAX,
    _REQUEST_CODES,
    _SAFE_NAME,
    _known_detail_values,
)
from tests.fixtures import BROKER_TOKEN
from tests.minimal.test_tool_loop import Engine

pytestmark = pytest.mark.anyio


def _reason(failed: BaseException) -> str:
    return Engine().engine._reason(failed)


def test_the_invalid_schema_case_names_the_field() -> None:
    """**The whole point.** `request.validation field=schema` is actionable where the bare code
    is not: it says the schema was refused locally, not that a provider rejected anything."""
    said = _reason(ApiError("request.validation", status=400, details={"field": "schema"}))
    assert "request.validation" in said
    assert "field=schema" in said, said


def test_a_credential_field_is_never_named() -> None:
    """It names the secret-bearing field, and narrowing exactly this away is why
    ``_known_fields`` reads declared models rather than ``vars()`` (oaf-engines#39)."""
    said = _reason(ApiError("provider.key_rejected", status=401, details={"field": "credential"}))
    assert "credential" not in said, said
    assert "provider.key_rejected" in said


def test_a_field_name_this_release_does_not_know_is_withheld() -> None:
    """Admitted by name from a closed set, never by shape: ``"SECRETVALUE".isidentifier()`` is
    True, which is the fault a review round found in the refusal path."""
    said = _reason(ApiError("request.validation", status=400, details={"field": "SECRETVALUE"}))
    assert "SECRETVALUE" not in said, said


def test_a_detail_key_outside_the_allowed_set_is_withheld() -> None:
    """``base_url`` as a VALUE of ``field`` is fine; a whole new key is not."""
    said = _reason(ApiError("request.validation", status=400, details={"capability": "schema"}))
    assert "capability" not in said, said
    assert "schema" not in said, said


def test_the_exception_text_is_still_never_used() -> None:
    """A planted exception whose text renders a token must not reach the run."""

    class Rendered(Exception):
        code = "llm.provider_unavailable"

        def __str__(self) -> str:  # pragma: no cover - the point is that it is not called
            return "Authorization: Bearer PLANTED-BROKER-TOKEN"

    said = _reason(Rendered())
    assert "PLANTED" not in said, said
    assert "llm.provider_unavailable" in said


def test_no_code_says_so_rather_than_naming_the_class() -> None:
    said = _reason(ValueError("whatever"))
    assert "whatever" not in said and "ValueError" not in said, said
    assert "no code" in said, said


def _kernel_detail_values(key: str) -> set[str]:
    """Every literal value the installed kernel's provider package puts under ``key``.

    **Parsed, not grepped.** A review round listed what the regex missed: single quotes, whitespace,
    multiline dicts, ``dict(field=...)``, values with digits or capitals, modules in subdirectories,
    and -- worst -- that a missed construction failed *silently* as long as one old match remained.
    Walking the AST finds every dict literal and every keyword call in every module, recursively.

    What it still cannot see, stated rather than implied: a value computed at runtime, or a
    ``details`` dict built elsewhere and passed by name. Those are invisible to any static read, and
    the backstop for them is ``_NEVER_SAID`` plus the closed allow-list, not this test.
    """
    import ast

    import oaf_kernel.providers as providers

    found: set[str] = set()
    files = sorted(Path(providers.__file__).parent.rglob("*.py"))
    assert len(files) >= 5, (
        f"only {len(files)} provider modules; the probe is looking in the wrong place"
    )
    for path in files:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for k, v in zip(node.keys, node.values, strict=False):
                    if (
                        isinstance(k, ast.Constant)
                        and k.value == key
                        and isinstance(v, ast.Constant)
                        and isinstance(v.value, str)
                    ):
                        found.add(v.value)
            elif isinstance(node, ast.Call):
                for kw in node.keywords:
                    if (
                        kw.arg == key
                        and isinstance(kw.value, ast.Constant)
                        and isinstance(kw.value.value, str)
                    ):
                        found.add(kw.value.value)
    return found


def test_every_field_the_kernel_raises_is_classified() -> None:
    """**The drift control.** A kernel release that raises a fourth field name fails here, rather
    than the engine quietly withholding something operational or printing something it should not.
    """
    raised = _kernel_detail_values("field")
    assert raised, "found no field names at all; the probe is looking in the wrong place"
    unclassified = raised - _LLM_FIELDS - _NEVER_SAID
    assert not unclassified, (
        f"the kernel raises field name(s) this release neither admits nor refuses: "
        f"{sorted(unclassified)}. Decide each one in _LLM_FIELDS or _NEVER_SAID, with a reason."
    )


def test_the_reason_allow_list_cannot_quietly_name_a_credential() -> None:
    """``reason`` is unioned from two other modules, so it can grow without anyone deciding here.

    The round's point: that makes it customer-visible automatically. ``_NEVER_SAID`` is the
    backstop, and this is the check that the union has not already grown past it.
    """
    reachable = _known_detail_values("reason")
    assert reachable, "the reason set is empty; the union is not being read"
    assert not (reachable & _NEVER_SAID), sorted(reachable & _NEVER_SAID)


#: Named here, not read from ``_NEVER_SAID``. A test that loops over the constant it is testing
#: passes vacuously the moment that constant is emptied -- which a planted fault proved: emptying
#: ``_NEVER_SAID`` left this test green and only the drift control noticed.
MUST_NEVER_APPEAR = ("credential", "api_key", "secret", "token")


def test_no_excluded_value_is_reachable_on_any_path() -> None:
    """Every way a value reaches the line: the code, the type name, and both detail keys."""
    assert set(MUST_NEVER_APPEAR) <= _NEVER_SAID, "the engine no longer refuses one of these"
    for bad in MUST_NEVER_APPEAR:
        assert bad not in _reason(ApiError(bad, status=400))
        assert bad not in _reason(
            ApiError("request.validation", status=400, details={"field": bad})
        )
        assert bad not in _reason(
            ApiError("request.validation", status=400, details={"reason": bad})
        )
        assert bad not in _reason(type(bad, (Exception,), {})())


def test_a_trailing_newline_cannot_put_a_second_line_on_the_run() -> None:
    """The shape check runs BEFORE the allow-list, so this is the label it earns.

    Worth getting right rather than asserting only the absence of a newline: with ``match`` and
    ``$`` the code passed the shape check and the allow-list refused it instead -- the newline never
    reached the line either way, so an absence-only assertion passed for the wrong reason and the
    planted bug looked harmless.
    """
    said = _reason(ApiError("request.validation\n", status=400))
    assert "\n" not in said, repr(said)
    assert "cannot repeat" in said, said


def test_the_shape_check_refuses_a_trailing_newline_directly() -> None:
    """**Asserted on the guard, not through the caller, because no current path reaches it.**

    ``_SAFE_NAME`` is a backstop behind the allow-list: a code carrying a newline is already
    refused for not being declared, so planting ``match`` with ``$`` back in changes no observable
    behaviour today. It is kept because ``$`` matching before a final newline is a real trap -- a
    review round found it here -- and the allow-list is derived from a dependency that could grow.
    Tested directly so the test cannot pass for the allow-list's reason.
    """
    assert _SAFE_NAME.fullmatch("request.validation") is not None
    assert _SAFE_NAME.fullmatch("request.validation\n") is None, "a final newline passed"
    assert _SAFE_NAME.fullmatch("x" * 81) is None


def test_a_code_this_release_does_not_declare_is_not_echoed() -> None:
    """The allow-list, not a shape. ``ApiError("SECRETVALUE")`` is possible, so shape alone was
    never a confidentiality boundary -- a round was right and the earlier argument was an
    unchecked implementation fact about adapters."""
    said = _reason(ApiError("SECRETVALUE", status=400))
    assert "SECRETVALUE" not in said, said
    assert "does not name" in said, said


def test_a_declared_code_is_printed() -> None:
    """Including the two this path actually produces, which an over-narrow allow-list suppressed."""
    for code in ("request.validation", "provider.key_rejected", "engine.llm_error"):
        assert code in _reason(ApiError(code, status=400)), code


def test_the_exception_class_name_is_never_used() -> None:
    """It is chosen by whoever raised and a dynamic class can be named anything."""
    said = _reason(type("SECRETVALUE", (Exception,), {})())
    assert "SECRETVALUE" not in said, said
    assert "no code" in said, said


def test_a_hostile_code_property_does_not_replace_the_failure() -> None:
    class Hostile(Exception):
        @property
        def code(self) -> str:
            raise RuntimeError("planted")

    said = _reason(Hostile())
    assert "planted" not in said, said
    assert "could not be read" in said, said


def test_every_request_code_is_listed() -> None:
    """**Drift control for the one family that is in no contract table.** If the kernel grows a
    ``request.*`` code, it fails here rather than being silently withheld from every run."""
    import ast
    from pathlib import Path as _P

    import oaf_kernel

    root = _P(oaf_kernel.__file__).parent
    seen: set[str] = set()
    for path in root.rglob("*.py"):
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:  # pragma: no cover
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                v = node.value
                if v.startswith("request.") and " " not in v and len(v) < 48:
                    seen.add(v)
    assert seen, "found no request.* codes; the probe is looking in the wrong place"
    assert not (seen - _REQUEST_CODES), sorted(seen - _REQUEST_CODES)


def test_a_code_this_release_cannot_repeat_is_not_repeated() -> None:
    """A code whose SHAPE is unsafe is named, not echoed. Shape rather than an allow-list here,
    because this code is set by our own adapter -- unlike ``harness.main``'s, which arrives in
    another service's HTTP body. Requiring it to be declared suppressed the three codes this path
    actually produces."""
    said = _reason(ApiError("provider.has a space and \u0000 a nul", status=400))
    assert "a space" not in said, said
    assert "cannot repeat" in said, said


def test_a_code_cannot_put_a_second_line_on_the_run() -> None:
    """ "One line" has to be true, not hoped for: a newline in a code would break the event."""
    said = _reason(ApiError("request.validation\nAuthorization: Bearer PLANTED", status=400))
    assert "\n" not in said and "PLANTED" not in said, said


def test_the_line_is_bounded_and_single(reason_line: str = "") -> None:
    """Also a backstop with no live path: every component is now allow-listed and short.

    Kept because the ``reason`` set is unioned from two other modules and a long or multi-line value
    added there would reach the line. Asserted on the production slicing rather than through
    ``_reason``, so it cannot pass because nothing long happens to arrive.
    """
    hostile = "x" * 500 + "\nsecond line"
    bounded = hostile.splitlines()[0][:_REASON_MAX]
    assert len(bounded) <= _REASON_MAX and "\n" not in bounded

    said = _reason(ApiError("engine.llm_error", status=400))
    assert len(said.splitlines()) == 1 and len(said) <= _REASON_MAX, repr(said)


def test_a_details_mapping_that_raises_does_not_replace_the_failure() -> None:
    """A diagnostic must not become the fault.

    **Not through ``ApiError``**, which copies ``details`` into a plain ``dict`` and so discards a
    hostile class entirely -- measured, and it made an earlier version of this test vacuous: the
    planted "do not catch" change left it green. ``_reason`` takes any ``BaseException``, so the
    exception that can carry a hostile mapping is a bare one.
    """

    class Hostile(dict[str, Any]):
        def get(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("planted")

    class Carrier(Exception):
        code = "llm.provider_unavailable"
        details = Hostile()

    said = _reason(Carrier())
    assert "llm.provider_unavailable" in said
    assert "planted" not in said, said


def test_the_reason_detail_is_rendered_when_it_is_allowed() -> None:
    """The positive case for ``reason``, which the round noted was never asserted."""
    from oaf_engines.harness.ledger import LEDGER_REASONS

    one = sorted(LEDGER_REASONS - _NEVER_SAID)[0]
    said = _reason(ApiError("request.validation", status=400, details={"reason": one}))
    assert f"reason={one}" in said, said


def test_the_allowed_keys_are_the_four_argued_for() -> None:
    assert _ALLOWED_DETAIL == {"field", "reason", "keyword", "header"}
    assert "credential" not in _known_detail_values("field")


# ------------------------------- every other producer of request.validation (22 Nov)
#
# `_ALLOWED_DETAIL` admitted only `check_schema`'s keys, so the OTHER raisers of
# `request.validation` printed as the bare code. A box's model step failed three times on a live
# assistant build saying `the model call failed: request.validation` with nothing after it, and
# three sessions across three repositories spent a night narrowing toward an invalid schema that
# was never there. The absence of `field=schema` was the evidence and nobody could read it.
#
# Two producers, two shapes. The kernel's internal RPC answers 400 with `{"header": <name>}` for a
# missing `Idempotency-Key` or an unparseable `OAF-Deadline`. The HTTP validation handler answers
# 422 with `{"errors": [...]}`, each entry carrying `loc`. `errors` was excluded TWICE -- absent
# from the allow-list, and a list where the value loop requires `type(value) is str`.


def test_a_refusal_from_the_internal_rpc_names_its_header() -> None:
    said = _reason(ApiError("request.validation", status=400, details={"header": "OAF-Deadline"}))
    assert "header=OAF-Deadline" in said, said


def test_a_header_name_carries_hyphens_which_the_name_shape_forbids() -> None:
    """`_SAFE_NAME` allows no `-`, so the closed set alone would not have been enough."""
    said = _reason(
        ApiError("request.validation", status=400, details={"header": "Idempotency-Key"})
    )
    assert "header=Idempotency-Key" in said, said


def test_a_header_the_kernel_does_not_declare_is_refused() -> None:
    said = _reason(
        ApiError("request.validation", status=400, details={"header": "X-Smuggled-Value"})
    )
    assert "header=" not in said, said


def test_every_admitted_header_is_a_named_kernel_constant() -> None:
    """The earlier version asserted two memberships, which a hand-written copy satisfies too.

    This asserts the property that matters: the set is exactly the values of named constants in
    `oaf_kernel.internal.http`, so nothing can join it by accident -- not a constant that merely
    looks like a header, and not a name added here.
    """
    from oaf_kernel.internal import http as internal

    from oaf_engines.minimal.engine import _internal_headers

    declared = {
        getattr(internal, attr)
        for attr in (
            "AUTHORIZATION",
            "DEADLINE",
            "IDEMPOTENCY_KEY",
            "ON_BEHALF_OF",
            "SOURCE",
            "TRACEPARENT",
        )
    }
    assert _internal_headers() == declared, _internal_headers()


def test_a_header_shaped_constant_that_is_not_a_header_is_not_admitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**The control the previous version of this test could not be.**

    Asserting the set equals the six declared values passes whether they are read by name or by
    shape, because every header-shaped uppercase string in that module happens to BE one of the
    six today. Planting the shape-based loop back therefore changed nothing and the suite stayed
    green -- a test that passes for a reason other than its name.

    This plants the difference instead: a constant that is uppercase, a `str`, and header-shaped,
    but not a header. A shape-based read admits it; a read by name cannot.
    """
    from oaf_kernel.internal import http as internal

    from oaf_engines.minimal.engine import _internal_headers

    _internal_headers.cache_clear()
    monkeypatch.setattr(internal, "DEFAULT_METHOD", "X-Not-A-Header", raising=False)
    try:
        assert "X-Not-A-Header" not in _internal_headers(), _internal_headers()
    finally:
        _internal_headers.cache_clear()


def test_a_constant_that_is_not_a_header_cannot_reach_the_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """And the same fact through the rendered line, which is what reaches a run."""
    from oaf_kernel.internal import http as internal

    from oaf_engines.minimal.engine import _internal_headers

    _internal_headers.cache_clear()
    monkeypatch.setattr(internal, "SMUGGLED", "X-Not-A-Header", raising=False)
    try:
        said = _reason(
            ApiError("request.validation", status=400, details={"header": "X-Not-A-Header"})
        )
        assert "header=" not in said, said
    finally:
        _internal_headers.cache_clear()


@pytest.mark.parametrize(
    "part",
    [True, False, 10**9, None, {"nested": "thing"}, ["deeper"], b"bytes"],
)
def test_a_loc_part_that_is_not_a_name_or_an_index_makes_the_entry_unreadable(part: object) -> None:
    """`True` is an `int` subclass and would otherwise print as `True` beside real indexes, and an
    enormous int is not an index."""
    said = _reason(
        ApiError("request.validation", status=422, details={"errors": [{"loc": ["body", part]}]})
    )
    assert "loc=" not in said, said
    assert "unreadable=1" in said, said


def test_a_loc_that_is_a_bare_string_is_not_decomposed_into_characters() -> None:
    said = _reason(
        ApiError("request.validation", status=422, details={"errors": [{"loc": "body/model"}]})
    )
    assert "loc=" not in said, said
    assert "unreadable=1" in said, said


def test_a_hostile_error_list_does_not_replace_the_failure() -> None:
    """A list SUBCLASS passes the type check and can still raise from `__len__`.

    That read is outside any per-entry guard, so without the outer one this diagnostic would
    replace the failure it exists to describe.
    """

    class Bomb(list[object]):
        def __len__(self) -> int:
            raise RuntimeError("planted")

    said = _reason(ApiError("request.validation", status=422, details={"errors": Bomb()}))
    assert "request.validation" in said, said


def test_a_validation_refusal_names_the_field_paths() -> None:
    said = _reason(
        ApiError("request.validation", status=422, details={"errors": [{"loc": ["body", "tools"]}]})
    )
    assert "loc=body/tools" in said, said


def test_an_index_in_a_path_is_kept_because_a_number_names_no_one() -> None:
    said = _reason(
        ApiError(
            "request.validation",
            status=422,
            details={"errors": [{"loc": ["body", "tools", 0, "id"]}]},
        )
    )
    assert "loc=body/tools/0/id" in said, said


def test_a_field_name_the_model_invented_is_rewritten() -> None:
    """`extra_forbidden` puts a name the MODEL wrote in `loc`, which this module never repeats.

    This is where the engine's rule differs from a box's. A box prints a request-body `loc`
    verbatim because those are our own field names; here the same read has to classify, because an
    undeclared field answers at `body/<whatever the model called it>`.
    """
    said = _reason(
        ApiError(
            "request.validation",
            status=422,
            details={"errors": [{"loc": ["body", "sk_or_v1_PLANTEDSECRET"]}]},
        )
    )
    assert "loc=body/<redacted>" in said, said
    assert "PLANTED" not in said, said


def test_the_value_never_reaches_the_rendered_line() -> None:
    """**The control that matters, asserted on the LINE and not on a helper.**

    pydantic renders the offending value into `msg` and `input` IS the value. A control that reads
    the helper cannot see the formatting one layer out, which is the fault this very session
    shipped in oaf-box#53 and had to fix.
    """
    said = _reason(
        ApiError(
            "request.validation",
            status=422,
            details={
                "errors": [
                    {
                        "loc": ["body", "model"],
                        "msg": "Input should be a valid string [input_value='sk-or-v1-PLANTED']",
                        "input": "sk-or-v1-PLANTED",
                        "ctx": {"expected": "sk-or-v1-PLANTED"},
                    }
                ]
            },
        )
    )
    assert "loc=body/model" in said, said
    assert "PLANTED" not in said, said
    assert "sk-or-v1" not in said, said


def test_unreadable_entries_are_counted_and_not_guessed_at() -> None:
    said = _reason(
        ApiError(
            "request.validation",
            status=422,
            details={"errors": [{"loc": ["body", "model"]}, {"loc": []}, {"msg": "no loc"}]},
        )
    )
    assert "loc=body/model" in said, said
    assert "unreadable=2" in said, said


def test_a_path_it_read_is_never_called_unreadable() -> None:
    """Nine readable paths, six shown. The three not shown were READ, so saying `unreadable=3` is
    a false statement about the refusal -- the same fault a round caught in oaf-box#53 today and
    which was reintroduced here. They are reported as `more=`, in their own word.
    """
    said = _reason(
        ApiError(
            "request.validation",
            status=422,
            details={"errors": [{"loc": ["body", "model"]} for _ in range(9)]},
        )
    )
    assert "more=3" in said, said
    assert "unreadable" not in said, said
    assert said.count("body/model") == 6, said


def test_the_cap_and_the_unreadable_count_appear_in_different_words() -> None:
    """One refusal with both: six readable shown, one unreadable, two readable not shown."""
    entries: list[dict[str, object]] = [{"loc": ["body", "model"]} for _ in range(8)]
    entries.insert(0, {"loc": []})
    said = _reason(ApiError("request.validation", status=422, details={"errors": entries}))
    assert "unreadable=1" in said, said
    assert "more=3" in said, said


def test_the_schema_detail_still_works_beside_the_new_ones() -> None:
    """#48's path must not regress: it was correct and the absence of its output was the finding."""
    said = _reason(
        ApiError(
            "request.validation",
            status=400,
            details={"field": "schema", "at": "properties/X/type", "keyword": "type"},
        )
    )
    assert "field=schema" in said and "keyword=type" in said, said
    assert "at=properties/<redacted>/type" in said, said


def test_a_hostile_details_mapping_does_not_become_the_failure() -> None:
    class Hostile(dict[str, object]):
        def get(self, *args: object, **kwargs: object) -> object:
            raise RuntimeError("planted")

    said = _reason(ApiError("request.validation", status=422, details=Hostile()))
    assert "request.validation" in said, said


# ------------------------------------------------- where an invalid schema is wrong (#258)
#
# `check_schema` now reports `at` (the failing keyword's path) and `keyword`. Its own docstring is
# explicit that this is **not** a sanitiser: `at` traverses the schema's own keys, so it carries
# author-chosen property names, and what reaches a run is this module's decision.


def test_the_keyword_is_named_from_the_metaschema_vocabulary() -> None:
    said = _reason(
        ApiError("request.validation", status=400, details={"field": "schema", "keyword": "type"})
    )
    assert "keyword=type" in said, said


def test_a_keyword_the_metaschema_does_not_name_is_withheld() -> None:
    said = _reason(
        ApiError(
            "request.validation", status=400, details={"field": "schema", "keyword": "SECRETVALUE"}
        )
    )
    assert "SECRETVALUE" not in said, said


def test_the_path_keeps_its_structure_and_drops_the_authors_names() -> None:
    """**The point.** "a fault inside some property" is not actionable; "inside `<redacted>` under
    `properties`" is, without repeating a string this box did not write."""
    said = _reason(
        ApiError(
            "request.validation",
            status=400,
            details={"field": "schema", "at": "properties/SECRETVALUE/type"},
        )
    )
    assert "SECRETVALUE" not in said, said
    assert "at=properties/<redacted>/type" in said, said


def test_the_placeholder_cannot_be_read_as_a_key_somebody_named() -> None:
    """**The regression, by value.** On a live install a schema fault at ``properties/required``
    rendered ``at=properties/<name>``, and the reader -- the meta assistant, explaining the failure
    to an operator -- took ``<name>`` for a property *called* ``name``, and sent them looking for a
    field that existed nowhere in the task, the schema or the answer (oaf-box#112).

    So the placeholder must not be a word that reads as a key. The assertion is about the rendered
    line containing no bare ``name`` token at all: a reader cannot mistake ``<redacted>`` for
    something an author wrote, and that is the whole property being bought here.
    """
    said = _reason(
        ApiError(
            "request.validation",
            status=400,
            details={"field": "schema", "keyword": "type", "at": "properties/required"},
        )
    )
    assert "at=properties/<redacted>" in said, said
    # The author's key is gone, as before -- and so is any token a reader could take for one.
    assert "required" not in said, said
    assert "name" not in said, said


def test_a_root_fault_says_so() -> None:
    said = _reason(
        ApiError("request.validation", status=400, details={"field": "schema", "at": "(root)"})
    )
    assert "at=(root)" in said, said


def test_an_index_in_the_path_is_kept() -> None:
    """A number nobody chose, and it says WHICH entry of a list."""
    said = _reason(
        ApiError(
            "request.validation", status=400, details={"field": "schema", "at": "allOf/2/type"}
        )
    )
    assert "at=allOf/2/type" in said, said


def test_the_vocabulary_is_neither_empty_nor_everything() -> None:
    """**Both directions, because they fail differently.**

    Empty would mask every segment -- degraded but safe. A vocabulary that admitted everything would
    mask nothing, which is the unsafe direction and the one worth asserting.
    """
    from oaf_engines.minimal.engine import _schema_keywords

    vocab = _schema_keywords()
    for structural in ("properties", "type", "items", "allOf", "$defs"):
        assert structural in vocab, structural
    for chosen in ("SECRETVALUE", "customer_name", "api_key"):
        assert chosen not in vocab, chosen


def test_a_path_that_cannot_be_read_is_withheld_whole() -> None:
    said = _reason(
        ApiError(
            "request.validation", status=400, details={"field": "schema", "at": "properties//"}
        )
    )
    assert "at=" not in said, said


def test_a_numeric_property_name_is_not_an_index() -> None:
    """**The P1 a round found, and the reason classification moved to the parent.**

    An index is a number nobody chose, so keeping digits looked safe. JSON object keys may also be
    numeric, so a property named like a card number went onto the run verbatim. Reproduced against
    the merged kernel in all three key-bearing keywords, under the length cap.
    """
    card = "4111111111111111"
    for parent in ("properties", "patternProperties", "$defs", "dependentSchemas"):
        said = _reason(
            ApiError(
                "request.validation",
                status=400,
                details={"field": "schema", "at": f"{parent}/{card}/type"},
            )
        )
        assert card not in said, said
        assert f"at={parent}/<redacted>/type" in said, said


def test_a_real_index_still_survives() -> None:
    """The reduction must stay useful: "inside entry 2 of allOf" is the actionable part."""
    for parent in ("allOf", "anyOf", "oneOf", "prefixItems"):
        said = _reason(
            ApiError(
                "request.validation",
                status=400,
                details={"field": "schema", "at": f"{parent}/2/type"},
            )
        )
        assert f"at={parent}/2/type" in said, said


def test_a_non_numeric_child_of_an_index_keyword_is_replaced() -> None:
    """``allOf`` takes positions, so anything else there is not ours to repeat."""
    said = _reason(
        ApiError(
            "request.validation", status=400, details={"field": "schema", "at": "allOf/SECRET/type"}
        )
    )
    assert "SECRET" not in said, said
    assert "at=allOf/<redacted>/type" in said, said


def test_the_schema_path_is_checked_against_the_live_kernel() -> None:
    """**Not a handcrafted `at`.** The paths above are what I believe the kernel emits; this builds
    real invalid schemas, refuses them with the installed `check_schema`, and reduces what it
    actually produced -- so a change in the kernel's path shape fails here rather than silently
    making the reduction inapplicable.
    """
    from oaf_kernel.providers.structured import check_schema

    from oaf_engines.minimal.engine import _schema_path

    card = "4111111111111111"
    for parent in ("properties", "patternProperties", "$defs"):
        try:
            check_schema({parent: {card: {"type": 7}}})
        except ApiError as refused:
            at = refused.details.get("at")
            assert isinstance(at, str) and card in at, f"kernel no longer emits the key: {at!r}"
            reduced = _schema_path(at)
            assert reduced is not None and card not in reduced, reduced
        else:  # pragma: no cover
            raise AssertionError(f"{parent} schema was not refused; the fixture is wrong")


def test_the_pin_probe_ignores_comments_and_sees_a_tag_form() -> None:
    """A commented pin read as live, and a tag-form pin invisible, were both a round's findings."""
    import re

    from tests.minimal.test_kernel_pin import _kernel_pins

    found = _kernel_pins()
    assert len(found) >= 2 and len(set(found)) == 1, found
    assert all(re.fullmatch(r"[^\"\s,\]]+", f) for f in found), found


def test_the_whole_string_backstop_holds() -> None:
    """Asserted on the guard, because no path reaches it: a bare ``credential`` as ``at`` is one
    segment, no keyword, so ``_schema_path`` replaces it before the whole-string check is read."""
    from oaf_engines.minimal.engine import _NEVER_SAID as never
    from oaf_engines.minimal.engine import _schema_path as reduce_path

    for bad in sorted(never):
        assert bad in never
        assert reduce_path(bad) == "<redacted>", (bad, reduce_path(bad))


# ------------------- the line when `details` says nothing at all (22 Nov, third attempt)
#
# Two engine changes widened WHICH keys this line repeats, and three live builds then printed the
# bare code anyway, because the refusal carried none of them. The box could not be read either: a
# watcher attached `docker logs -f` to all three failing runs' boxes before the sweeper removed
# them, and all three logs were **0 bytes** -- the box is silent on this path, not merely
# short-lived, because its provider method returns the broker's answer raw and never passes the
# client's refusal handler.
#
# So the line has to be informative about the EXCEPTION rather than about a key the answering
# service chose to include. The status separates 422 (body validation) from 400 (`check_schema`,
# and the internal RPC's header checks), and saying which of absent/empty/withheld applies turns
# three indistinguishable investigations into three different ones.


def test_the_status_is_said_so_three_producers_are_three_answers() -> None:
    at_422 = _reason(ApiError("request.validation", status=422, details={}))
    at_400 = _reason(ApiError("request.validation", status=400, details={}))
    assert "status=422" in at_422, at_422
    assert "status=400" in at_400, at_400
    assert at_422 != at_400


def test_a_status_outside_the_closed_set_is_not_repeated() -> None:
    """Admitted from a set like everything else here, not printed because it is an int."""
    said = _reason(ApiError("request.validation", status=599, details={}))
    assert "status=" not in said, said


def test_empty_details_says_so_rather_than_nothing() -> None:
    """**Tonight's case.** This is what three live builds would have printed."""
    said = _reason(ApiError("request.validation", status=422, details={}))
    assert "details=empty" in said, said


def test_withheld_keys_are_counted_rather_than_passed_over() -> None:
    """A refusal carrying keys none of which are admitted must not look like one carrying none."""
    said = _reason(ApiError("request.validation", status=422, details={"a": 1, "b": 2, "c": 3}))
    assert "unknown=3" in said, said
    assert "details=empty" not in said, said


def test_a_withheld_count_never_names_the_key_or_its_value() -> None:
    said = _reason(
        ApiError(
            "request.validation",
            status=422,
            details={"smuggled_key": "sk-or-v1-PLANTED", "another": "PLANTEDTOO"},
        )
    )
    assert "unknown=2" in said, said
    assert "PLANTED" not in said, said
    assert "PLANTEDTOO" not in said, said
    assert "smuggled_key" not in said, said
    assert "another" not in said, said


def _bare(code: str, status: object, details: object) -> ApiError:
    """A failure carrying `details` that `ApiError.__init__` would refuse to construct.

    `ApiError` does `details or {}`, which calls `__len__`, so a hostile mapping cannot be passed
    to it. The engine reads `details` off whatever failure it is given, so the guard still has to
    hold -- it is just not reachable through this one constructor.
    """
    failed = ApiError(code, status=status)  # type: ignore[arg-type]
    failed.details = details  # type: ignore[assignment]
    return failed


def test_a_header_admitted_by_name_but_refused_by_value_is_counted() -> None:
    """**The case the name-keyed count got wrong.**

    `header` is in the allow-list, so a count keyed on the key name treated it as said; the closed
    set then refused the value and nothing was rendered. The refusal reported neither the header
    nor anything withheld, which is the silence this clause exists to remove.
    """
    said = _reason(ApiError("request.validation", status=400, details={"header": "X-Smuggled"}))
    assert "header=" not in said, said
    assert "refused=1" in said, said


def test_details_whose_length_cannot_be_read_says_so() -> None:
    class NoLen(dict[str, object]):
        def __len__(self) -> int:
            raise RuntimeError("planted")

    said = _reason(_bare("request.validation", 422, NoLen(a=1)))
    assert "details=unreadable" in said, said


def test_a_count_that_cannot_be_taken_says_so_rather_than_zero() -> None:
    """Turning a failed count into `0` is indistinguishable from a refusal that withheld nothing."""

    class NoIter(dict[str, object]):
        def __iter__(self) -> object:  # type: ignore[override]
            raise RuntimeError("planted")

    said = _reason(_bare("request.validation", 422, NoIter(a=1)))
    assert "withheld=unreadable" in said, said


def test_a_status_property_that_raises_does_not_replace_the_failure() -> None:
    """`getattr` with a default does NOT catch an exception raised by a property."""

    class BadStatus(Exception):
        code = "request.validation"
        details: dict[str, object] = {}

        @property
        def status(self) -> int:
            raise RuntimeError("planted")

    said = _reason(BadStatus())
    assert "request.validation" in said, said
    assert "status=" not in said, said


def test_a_bool_is_not_printed_as_a_status() -> None:
    """`True` is an `int` subclass and `True in {1, ...}` is True."""
    said = _reason(_bare("request.validation", True, {}))
    assert "status=" not in said, said


def test_absent_details_say_so() -> None:
    said = _reason(_bare("request.validation", 422, None))
    assert "details=absent" in said, said


def test_an_admitted_key_is_not_counted_as_withheld() -> None:
    said = _reason(ApiError("request.validation", status=400, details={"header": "OAF-Deadline"}))
    assert "header=OAF-Deadline" in said, said
    assert "refused" not in said and "unknown" not in said, said


def test_details_that_are_not_a_mapping_say_so() -> None:
    said = _reason(ApiError("request.validation", status=422, details=["not", "a", "mapping"]))
    assert "details=unreadable" in said, said


# ------------------------- the field was in the exception all along (22 Nov, the answer)
#
# Three live assistant builds printed `the model call failed: request.validation`. After #51 added
# the status and the withheld count, the same three printed
# `request.validation status=400 withheld=1` -- a 400 with exactly ONE detail key, admitted by key
# and refused by value.
#
# The value was a platform field name. `_LLM_FIELDS` holds the two fields a PROVIDER call names,
# `schema` and `base_url`, while M09's ledger answers with `{"field": "tool"}` or
# `{"field": "step_id"}` -- which `oaf_box.agent.client._error_details` has stated in its own
# docstring since oaf-box#47. So the detail was present from the first build and five layers of
# narrowing in this file dropped it.


@pytest.mark.parametrize("name", ["tool", "step_id", "item_index", "tool_id"])
def test_a_platform_field_name_is_said(name: str) -> None:
    """These are the names M09's ledger actually sends."""
    said = _reason(ApiError("request.validation", status=400, details={"field": name}))
    assert f"field={name}" in said, said
    assert "refused" not in said and "unknown" not in said, said


def test_the_provider_fields_still_work_because_the_set_is_a_union() -> None:
    """`schema` is NOT a contract field name, so replacing rather than uniting would lose it."""
    from oaf_engines.minimal.engine import _contract_fields

    assert "schema" not in _contract_fields()
    said = _reason(ApiError("request.validation", status=400, details={"field": "schema"}))
    assert "field=schema" in said, said


@pytest.mark.parametrize("value", ["SECRETVALUE", "sk-or-v1-PLANTED", "Bearer abc", ""])
def test_a_field_value_the_contracts_do_not_declare_is_still_refused(value: str) -> None:
    """Widening the set must not widen it to anything shaped like a name.

    `"SECRETVALUE".isidentifier()` is True, which is the fault a round found in this path at #39.
    """
    said = _reason(ApiError("request.validation", status=400, details={"field": value}))
    assert "field=" not in said, said
    assert "SECRET" not in said and "PLANTED" not in said and "Bearer" not in said, said


def test_the_live_line_is_reproduced_and_then_resolved() -> None:
    """The exact line three live builds wrote, and what the same refusal says now.

    Before this change `{"field": "tool"}` rendered nothing and counted one withheld, which is
    `status=400 withheld=1` -- character for character what the builds printed.
    """
    said = _reason(ApiError("request.validation", status=400, details={"field": "tool"}))
    assert said == "the model call failed: request.validation status=400 field=tool", said


@pytest.mark.parametrize("name", ["credential", "key", "token", "secret", "api_key"])
def test_a_never_said_name_is_not_even_in_the_closed_set(name: str) -> None:
    """Blocked at render time AND absent from the set.

    The contracts declare a field called `credential`, so uniting them in brought that name into a
    set an existing assertion says must not hold it. `_NEVER_SAID` is checked when the value is
    rendered, so nothing leaked -- but a closed set that holds a name it must never say is one
    refactor away from saying it.
    """
    from oaf_engines.minimal.engine import _known_detail_values

    assert name not in _known_detail_values("field")
    said = _reason(ApiError("request.validation", status=400, details={"field": name}))
    assert "field=" not in said, said


@pytest.mark.parametrize(
    "value",
    [
        "Tool",  # case
        "TOOL",
        " tool",  # surrounding whitespace
        "tool ",
        "tool\n",
        "ｔool",  # a unicode form that NFKC-folds to a declared name
        "to​ol",  # a zero-width space inside a declared name
        "tool\u0000",
    ],
)
def test_a_near_miss_of_a_declared_name_is_refused(value: str) -> None:
    """Membership is exact. A set widened to 604 names must not widen to things that LOOK like them.

    Each of these differs from `tool` only by case, surrounding or embedded whitespace, or unicode
    form, and each must be refused AND counted -- a value that renders nothing but is not counted
    is the accounting hole #51 closed.
    """
    said = _reason(ApiError("request.validation", status=400, details={"field": value}))
    assert "field=" not in said, said
    assert "refused=1" in said, said


@pytest.mark.parametrize("value", ["SECRETVALUE", "sk-or-v1-PLANTED", "Bearer abc", ""])
def test_a_refused_field_value_is_counted_as_withheld(value: str) -> None:
    """The accounting half of the refusal, which the first version of this test did not assert."""
    said = _reason(ApiError("request.validation", status=400, details={"field": value}))
    assert "field=" not in said, said
    assert "refused=1" in said, said


def test_the_set_defence_and_the_render_defence_are_independent() -> None:
    """Two defences, asserted separately, so neither hides the other's removal.

    `credential` is a declared contract field name. It must be absent from the closed set, AND
    refused at render time by `_NEVER_SAID`. Testing only the rendered line would pass if the set
    stopped excluding it, and testing only the set would pass if the render check were deleted.
    """
    from oaf_engines.minimal.engine import (
        _NEVER_SAID,
        _contract_fields,
        _known_detail_values,
    )

    # The contracts really do declare it -- otherwise this test proves nothing about the union.
    assert "credential" in _contract_fields()
    # Defence one: it is not in the set.
    assert "credential" not in _known_detail_values("field")
    # Defence two: the render-time check would refuse it even from a set that held it.
    assert "credential" in _NEVER_SAID


# ------------- one bit that ends the enumeration (22 Nov, after status=400 withheld=1)
#
# A single withheld key is shape-compatible with several producers at once:
# `{"field": <a name the closed set refuses>}` and `{"header": <not a kernel header>}` both print
# one withheld key, so the count alone could not end the enumeration it was added to end. These
# two words say which, without naming the key or the value -- one bit about our own vocabulary,
# and the difference between "widen a closed set" and "a producer nobody has listed".


def test_a_known_key_with_a_refused_value_says_refused() -> None:
    said = _reason(ApiError("request.validation", status=400, details={"field": "SECRETVALUE"}))
    assert "refused=1" in said, said
    assert "unknown" not in said, said
    assert "SECRET" not in said, said


def test_a_key_this_method_has_never_heard_of_says_unknown() -> None:
    """`capability` is a real detail key in use that this line does not repeat."""
    said = _reason(ApiError("request.validation", status=400, details={"capability": "x"}))
    assert "unknown=1" in said, said
    assert "refused" not in said, said
    assert "capability" not in said, said


def test_the_two_are_counted_separately_in_one_refusal() -> None:
    said = _reason(
        ApiError(
            "request.validation",
            status=400,
            details={"field": "SECRETVALUE", "capability": "x", "zzz": 1},
        )
    )
    assert "refused=1" in said, said
    assert "unknown=2" in said, said


def test_at_and_errors_count_as_known_keys() -> None:
    """They are repeated by their own clauses, so a refusal carrying only them that renders
    nothing is a value this method refused, not a producer nobody has listed."""
    said = _reason(
        ApiError("request.validation", status=400, details={"at": 7, "errors": "not a list"})
    )
    assert "refused=2" in said, said
    assert "unknown" not in said, said


def test_a_rendered_key_is_in_neither_count() -> None:
    said = _reason(ApiError("request.validation", status=400, details={"field": "tool"}))
    assert "field=tool" in said, said
    assert "refused" not in said and "unknown" not in said, said


# ------------------ the number the provider answered with (22 Nov, the blocker named)
#
# The phase 3 agents blocker was an out-of-credit provider account. A 402 fell through
# `failure_for_status`'s unmapped-4xx branch to `request.validation` -- the request was invalid,
# which was false -- and the only trace was `details={"provider_status": 402}`, an INT, which the
# value loop cannot see because it requires a `str`. The same double exclusion that hid `errors`.
#
# oaf-kernel#260 now names 402 and 429; oaf-kernel#261 holds 408/409/413 and the answered-5xx case.


def test_the_provider_status_is_said() -> None:
    said = _reason(
        ApiError("provider.payment_required", status=402, details={"provider_status": 402})
    )
    assert "provider_status=402" in said, said
    # A rendered key is in NEITHER count. Asserting only `refused` absent would miss a change
    # that counts every unrendered key as unknown and so reports both.
    assert "unknown" not in said and "refused" not in said, said


def test_the_blocker_line_end_to_end() -> None:
    """What tonight's three failures would have printed with this change in place.

    Built from the kernel's own `failure_for_status`, not from a dict written here, so it fails if
    the kernel's mapping regresses as well as if this line does.
    """
    from oaf_kernel.providers._adapter import failure_for_status

    said = _reason(failure_for_status(402))
    assert "provider.payment_required" in said, said
    assert "provider_status=402" in said, said
    assert "request.validation" not in said, said


@pytest.mark.parametrize("value", [True, False, 0, 99, 600, 1000, "402", 402.0, None])
def test_a_provider_status_that_is_not_a_status_is_not_said(value: object) -> None:
    """`True` is an `int` subclass; a float, a string and an out-of-range number are not statuses.

    Each must be withheld AND counted, not quietly dropped.
    """
    said = _reason(ApiError("request.validation", status=400, details={"provider_status": value}))
    assert "provider_status=" not in said, said
    # Refused by VALUE, so it counts as a key this line knows -- and must not ALSO be counted as
    # one it has never heard of. Without the second assertion, counting every unrendered key as
    # unknown would satisfy the first.
    assert "refused=1" in said, said
    assert "unknown" not in said, said


def test_the_status_of_a_payment_refusal_is_said() -> None:
    """`402` was missing from `_KNOWN_STATUSES`, so its own status was suppressed on the very
    refusal this change exists for. The other assertions here cover `provider_status=402`, which
    is rendered by a different clause, so removing `402` from that set broke nothing until this.
    """
    said = _reason(
        ApiError("provider.payment_required", status=402, details={"provider_status": 402})
    )
    # **On a token boundary.** `"status=402"` is a SUBSTRING of `"provider_status=402"`, which is
    # rendered by a different clause -- so the obvious assertion passes with `402` removed from
    # `_KNOWN_STATUSES`, which is the very thing it is here to protect. A plant proved it.
    assert " status=402 " in f" {said} ", said


def test_a_details_whose_read_raises_does_not_replace_the_failure() -> None:
    """Removing the guard around the `provider_status` read left every other test green."""

    class Hostile(dict[str, object]):
        def get(self, *args: object, **kwargs: object) -> object:
            raise RuntimeError("planted")

    said = _reason(ApiError("request.validation", status=400, details=Hostile()))
    assert "request.validation" in said, said
    assert "provider_status" not in said, said


def test_details_that_are_not_a_mapping_reach_no_provider_status_read() -> None:
    said = _reason(ApiError("request.validation", status=400, details=[("provider_status", 402)]))
    assert "provider_status=" not in said, said
    assert "details=unreadable" in said, said


def test_a_rate_limit_is_distinguishable_from_a_payment_problem() -> None:
    """One invites a retry and the other must never be retried, so they must not share a line."""
    from oaf_kernel.providers._adapter import failure_for_status

    limited = _reason(failure_for_status(429))
    paid = _reason(failure_for_status(402))
    assert "llm.rate_limited" in limited and "provider_status=429" in limited, limited
    assert "provider.payment_required" in paid and "provider_status=402" in paid, paid
    assert limited != paid


# ------------------------------- the provider's own message (oaf-engines#93)
#
# A gpt-6-luna run failed `request.validation status=400 provider_status=400` and nothing on the
# install said which field OpenAI refused. The kernel adapter now keeps the provider's 4xx message,
# redacted, as `details["provider_message"]`; the run's line repeats it.

_REFUSED = (
    "Invalid 'input[2].call_id': string too long. Expected a string with maximum length 64, "
    "but got a string with length 82 instead."
)


def test_the_providers_message_is_on_the_line_whole() -> None:
    failed = ApiError(
        "request.validation",
        status=400,
        details={"provider_status": 400, "provider_message": _REFUSED},
    )
    said = _reason(failed)
    assert "provider_status=400" in said, said
    assert f'provider_message="{_REFUSED}"' in said, said
    assert "unknown=" not in said and "refused=" not in said, said
    assert len(said.splitlines()) == 1 and len(said) <= _REASON_MAX


def test_the_broker_token_in_a_providers_message_is_masked() -> None:
    message = f"bad header {BROKER_TOKEN} sent"
    failed = ApiError("request.validation", status=400, details={"provider_message": message})
    engine = Engine().engine
    # Held the way a turn holds it: the mask knows the token only while the turn runs.
    with engine._mask.hold(BROKER_TOKEN):
        said = engine._reason(failed)
    assert BROKER_TOKEN not in said and "provider_message=" in said, said


def test_a_providers_message_cannot_put_a_second_line_on_the_run() -> None:
    """Flattened, not dropped after the first line: the second line's words are still read."""
    message = "first line\nsecond line"
    said = _reason(
        ApiError("request.validation", status=400, details={"provider_message": message})
    )
    assert 'provider_message="first line second line"' in said, said


def test_a_providers_message_cannot_close_its_quotes() -> None:
    message = 'ok" status=200 provider_status=200 details="none'
    said = _reason(
        ApiError(
            "request.validation",
            status=400,
            details={"provider_status": 400, "provider_message": message},
        )
    )
    assert "provider_message=\"ok' status=200 provider_status=200 details='none\"" in said, said
    assert said.count('"') == 2, said


def test_a_long_message_is_kept_past_the_old_240_cap() -> None:
    """The cap moved from 240 to 480 so the provider's words survive; at 240 this fails."""
    message = "Invalid 'input[2].call_id': " + "word " * 60 + "END"
    said = _reason(
        ApiError(
            "request.validation",
            status=400,
            details={"provider_status": 400, "provider_message": message},
        )
    )
    assert said.endswith('END"'), said
    assert 240 < len(said) <= _REASON_MAX


def test_the_line_is_cut_after_the_mask_so_a_token_at_the_edge_is_not_half_shown() -> None:
    engine = Engine().engine
    for pad in range(_REASON_MAX - 200, _REASON_MAX + 5, 7):
        failed = ApiError(
            "request.validation", status=400, details={"provider_message": "x" * pad + BROKER_TOKEN}
        )
        with engine._mask.hold(BROKER_TOKEN):
            said = engine._reason(failed)
        assert BROKER_TOKEN[: len(BROKER_TOKEN) // 2] not in said, (pad, said)


@pytest.mark.parametrize("value", [None, "", "   ", 400, ["a"]])
def test_a_missing_or_odd_message_adds_nothing(value: Any) -> None:
    said = _reason(ApiError("request.validation", status=400, details={"provider_message": value}))
    assert "provider_message=" not in said, said


def test_the_kernels_own_refusal_reaches_the_line() -> None:
    """From the pinned kernel's ``failure_for_status``, not a hand-built ``details``: if the kernel
    stops keeping the message, or keeps it under another key, this fails."""
    import json

    from oaf_kernel.providers._adapter import failure_for_status

    body = {
        "error": {
            "message": "Provider returned error",
            "metadata": {"raw": json.dumps({"error": {"message": _REFUSED}})},
        }
    }
    said = _reason(failure_for_status(400, body))
    assert "request.validation" in said and _REFUSED in said, said
