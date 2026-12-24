# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The minimal engine's side of the tool loop: what the model is offered, and how a call is run.

**What the model is offered.** The agent's pinned tools (``FrozenAgent.tools``), each as a
``ToolSpec`` built from the tool's descriptor. The descriptors come from the in-box tool library
(``oaf_box.tools.BUILTIN_TOOLS``, read from its ``builtin_tools.json``, the one schema source S10-2
names), so the schema the model sees is the schema the runner validates against.

**What this engine registers** (``REGISTERED_TOOL_IDS``): the slice 2 four, and from S34 the
reviewer's two ``github.*`` tools (M05 *Slices 3 and 4 additions*). Only a registered tool can be
offered, and only when the agent pins it: a tool the library grows later is not offered by an engine
that has not said it runs it. Every registered id must be in the library this image bundles, which
is checked when the module loads, so an image built against the wrong ``oaf-box`` fails its
self-test rather than a run.

**The name on the wire.** A tool id has a dot in it (``files.list``), and OpenAI's and Anthropic's
function names admit only letters, digits, ``_`` and ``-``. So the name a model sees is the tool id
with each ``.`` written as ``_`` (``files_list``, ``git_open_pull_request``), and the engine maps
the answer back. The mapping is checked to be one-to-one for the tools of a run; a scripted model
stub that drives this engine must use these names.

**The meta assistant's tools** (M15 section 3; oaf-engines#5, ruling option A). A run whose memory
binding is ``assistant_conversation`` is the assistant's: its tools are the signed ``oaf/assistant``
package's, phase 3's and phase 4's workflow tools, built by ``assistant_runner`` with oaf-box's own
``assistant_tool_runner`` (the run's pinned copy, mounted at ``/oaf/packages/<64 hex>``, verified
against the run's mounted trust root and the installed code
checked byte for byte against the signed wheel, or the box does not start). They run in this
process under the run's own token and report one tool-call line per public call they make; the
engine forwards those lines through its sink and reports none of its own for them
(``REPORTS_TOOL_CALLS``).

**How a call is run.** Through M05's ``ToolRunner.execute`` (``oaf_box``'s ``BuiltinToolRunner`` in
a box). A runner returns failures as ``ToolResult.error`` and never raises; ``run_tool`` still turns
anything that does escape into a ``platform.internal`` error result, because rule 3 says a failed
call goes back to the agent, and a runner defect must not become an engine crash.
"""

import hashlib
import json
import os
import re
import urllib.parse
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from oaf_box.assistant_tools.executor import PACKAGE_NAME as ASSISTANT_PACKAGE
from oaf_box.assistant_tools.executor import REPORTS_TOOL_CALLS, assistant_tool_runner
from oaf_box.broker_proxy import BrokerProxy, origin_of
from oaf_box.library import TRUST_DIR, BoxToolRunner, read_trust_root, routes_from_spec
from oaf_box.library.routes import WEB_ACCESS_ENV, credential_free_route, web_access_routes
from oaf_box.library.runner import FREE_ROUTE_TOOLS
from oaf_box.openapi_client import import_id_of
from oaf_box.tools import BUILTIN_TOOLS, CHECKOUT_PATH, BuiltinToolRunner, GitBinding
from oaf_kernel.contracts.m05_tools import (
    PLATFORM_PUBLISHER,
    UNTRUSTED_RESULT_TOOLS,
    PackageMount,
    ToolCall,
    ToolDescriptor,
    ToolError,
    ToolResult,
    ToolRunner,
    mcp_server_of_tool,
)
from oaf_kernel.contracts.m07_engines import EngineRunSpec
from oaf_kernel.contracts.m09_orchestrator import ToolPin
from oaf_kernel.providers import ToolSpec

from oaf_engines.harness.broker import harness_proxy, spec_broker
from oaf_engines.harness.ledger import _client_for

__all__ = [
    "ASSISTANT_PACKAGE",
    "AssistantRunnerFactory",
    "Emit",
    "assistant_runner",
    "BUILTIN_TOOLS",
    "REGISTERED_TOOLS",
    "REGISTERED_TOOL_IDS",
    "WORKING_TREE_TOOL_IDS",
    "OfferedTool",
    "ToolRunnerFactory",
    "ToolsUnavailable",
    "PackagePreparer",
    "box_runner",
    "fetch_mcp_descriptors",
    "fetch_openapi_descriptors",
    "is_openapi_pin",
    "openapi_free_routes",
    "is_mcp_pin",
    "McpDescriptorFetcher",
    "mcp_routes",
    "builtin_runner",
    "package_mounts",
    "prepare_packages",
    "offered_tools",
    "result_content",
    "run_tool",
    "unknown_tool_result",
    "wire_name",
]

#: Builds the box's runner. Called as ``factory(spec)``, with ``mcp_tools=...`` only when the run
#: pins imported MCP tools and ``openapi_tools=...`` only when it pins imported API operations, so
#: a factory that runs neither needs no new argument.
ToolRunnerFactory = Callable[..., ToolRunner]

#: Reads the pinned descriptors of a run's imported MCP tools (``fetch_mcp_descriptors``).
McpDescriptorFetcher = Callable[
    [EngineRunSpec, Sequence[ToolPin]], Awaitable[Sequence[ToolDescriptor]]
]

#: The broker's base URL inside a box, as the runner sets it (oaf-runner ``backends/docker.py``).
BROKER_URL_ENV = "OAF_BROKER_URL"

#: How the assistant's executor hands the engine one event line: ``(type, payload)``.
Emit = Callable[[str, dict[str, Any]], None]

#: Builds an assistant run's runner and answers the tools its verified package offers. Raises when
#: anything fails to verify: the box must not start.
AssistantRunnerFactory = Callable[
    [EngineRunSpec, Emit], tuple[ToolRunner, Sequence[ToolDescriptor]]
]

#: Verifies and installs the run's pinned packages in the runner; answers their tool descriptors.
PackagePreparer = Callable[[ToolRunner, Sequence[ToolPin]], Awaitable[Sequence[ToolDescriptor]]]

_WIRE_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

#: The tools this engine runs: slice 2's four (S10-2) and the reviewer's two (S34).
REGISTERED_TOOL_IDS: frozenset[str] = frozenset(
    {
        "files.list",
        "files.read",
        "files.write",
        "git.open_pull_request",
        "github.get_pull_request_files",
        "github.post_pull_request_review",
    }
)


#: Write/act tools whose effect is built from the box's working tree: ``git.open_pull_request``
#: commits what the run's earlier ``files.write`` calls left in the checkout, pushes the run's
#: branch and opens the pull request. ``files.write`` is ``effect=read`` and reaches no ledger, so
#: nothing an earlier box wrote survives its box: a box re-claimed after an approval clones the
#: checkout afresh. Such a call cannot be run from M9's stored copy on a resume -- it would find
#: nothing to commit -- so the model makes the tree again and proposes the call again, under the
#: same ledger item (``MinimalEngine._item_for``), which spends the same approval.
WORKING_TREE_TOOL_IDS: frozenset[str] = frozenset({"git.open_pull_request"})


def _registered(library: Sequence[ToolDescriptor]) -> tuple[ToolDescriptor, ...]:
    missing = REGISTERED_TOOL_IDS - {d.tool_id for d in library}
    if missing:
        raise ToolsUnavailable(
            f"the bundled tool library lacks the registered tools {sorted(missing)}"
        )
    return tuple(d for d in library if d.tool_id in REGISTERED_TOOL_IDS)


class ToolsUnavailable(LookupError):
    """The agent pins a tool this engine cannot run. Carries tool ids, never a value."""


#: The library's descriptors of the registered tools: what the engine offers from, by default.
REGISTERED_TOOLS: tuple[ToolDescriptor, ...] = _registered(BUILTIN_TOOLS)


class OfferedTool:
    """One pinned tool as the model is offered it."""

    def __init__(self, pin: ToolPin, descriptor: ToolDescriptor) -> None:
        self.pin = pin
        self.descriptor = descriptor
        self.name = wire_name(pin.tool_id)

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.descriptor.description or self.descriptor.name,
            parameters=self.descriptor.input_schema,
        )

    @property
    def writes(self) -> bool:
        """A write/act tool: it goes through M09's ledger (rule 4); a read tool runs directly."""
        return self.descriptor.effect == "write_act"

    def call(self, arguments: dict[str, Any]) -> ToolCall:
        # No idempotency key here: a write/act call gets M09's key from ``beginOperation``
        # (``minimal.ledger``), and a read call needs none.
        return ToolCall(
            tool_id=self.pin.tool_id, schema_version=self.pin.schema_version, input=arguments
        )


#: Providers refuse a tool name over 64 characters, and an MCP tool id's prefix alone is 38.
_WIRE_NAME_MAX = 64
#: Hex digits of the tool id's hash kept when a name is shortened: 48 bits.
_WIRE_HASH_LEN = 12


def wire_name(tool_id: str) -> str:
    """``files.list`` -> ``files_list``: a name every supported protocol accepts.

    A name past the 64-character cap keeps its head and ends in a hash of the whole tool id, so it
    is the same on every call and two long ids that share a head still differ (oaf-engines#27).
    The model's call comes back by that name and is looked up in ``offered_tools``, which holds
    the real tool id.
    """
    name = tool_id.replace(".", "_")
    if len(name) > _WIRE_NAME_MAX:
        digest = hashlib.sha256(tool_id.encode()).hexdigest()[:_WIRE_HASH_LEN]
        name = f"{name[: _WIRE_NAME_MAX - _WIRE_HASH_LEN - 1]}_{digest}"
    if not _WIRE_NAME.fullmatch(name):
        raise ToolsUnavailable(f"the tool {tool_id} has no name a model can be offered")
    return name


def offered_tools(
    pins: Sequence[ToolPin], descriptors: Sequence[ToolDescriptor]
) -> dict[str, OfferedTool]:
    """The tools a run offers, by wire name. Every pin must have its descriptor (same tool id and
    schema version) in the library, and no two pins may share a wire name."""
    known = {(d.tool_id, d.schema_version): d for d in descriptors}
    offered: dict[str, OfferedTool] = {}
    for pin in pins:
        descriptor = known.get((pin.tool_id, pin.schema_version))
        if descriptor is None:
            raise ToolsUnavailable(
                f"the agent pins {pin.tool_id} version {pin.schema_version}, "
                "which this engine's tool library does not have"
            )
        tool = OfferedTool(pin, descriptor)
        if tool.name in offered:
            raise ToolsUnavailable(f"two pinned tools share the name {tool.name}")
        offered[tool.name] = tool
    return offered


def _broker_access(spec: EngineRunSpec) -> BrokerProxy:
    """The harness's proxy to the spec's broker (``harness.broker``); ``ToolsUnavailable`` when
    the spec's routes do not name one broker."""
    try:
        return harness_proxy(spec_broker(spec))
    except ValueError as unusable:
        raise ToolsUnavailable(str(unusable)) from None


def _same_broker(url: str, spec: EngineRunSpec) -> bool:
    try:
        return origin_of(url) == spec_broker(spec)
    except ValueError:
        return False


def builtin_runner(spec: EngineRunSpec) -> BuiltinToolRunner:
    """The box's runner: oaf-box's ``BuiltinToolRunner`` over the run's checkout.

    The file tools are confined to the checkout, and ``git.open_pull_request`` and the two
    ``github.*`` tools get the run's repository, branch and ``github_api`` route from the spec
    (``GitBinding.from_run_spec``). The API calls present the broker token from this process; a git
    command gets a lease of the harness's broker proxy, never the token (``harness.broker``,
    oaf-engines#133). The binding carries the
    spec's ``run_id`` (S34): ``github.post_pull_request_review`` marks its review with it, and the
    library answers ``tool.not_found`` for that tool on a binding without one. The library also
    refuses a ``run_id`` whose ``run_branch`` is not the checkout's branch, so the marker and the
    branch can never name different runs. A run with no checkout has no workspace for any of the
    tools, which publish already refuses (S10-6); it is refused here too rather than pointed at a
    directory that does not exist.
    """
    if spec.checkout is None:
        raise ToolsUnavailable("the agent pins tools but the run has no checkout to use them in")
    try:
        binding = GitBinding.from_run_spec(spec.checkout, spec.routes, run_id=spec.run_id)
    except ValueError as unusable:
        raise ToolsUnavailable(f"the run's checkout cannot be used: {unusable}") from None
    return BuiltinToolRunner(
        checkout=spec.checkout.path,
        git=binding,
        broker_token=spec.broker_token,
        broker_access=_broker_access(spec),
    )


def is_openapi_pin(pin: ToolPin) -> bool:
    """An imported API operation's pin: no package, and a tool id ``<opi id>.<segment>``
    (the kernel's ``imported_tool_id``; oaf-box's ``import_id_of`` decides the shape)."""
    if pin.package is not None:
        return False
    try:
        import_id_of(pin.tool_id)
    except ValueError:
        return False
    return True


def is_mcp_pin(pin: ToolPin) -> bool:
    """An imported MCP tool's pin: no package, and a tool id ``<mcps id>.<segment>`` (oaf-api's
    ``mcp_tool_id``; the kernel's ``mcp_server_of_tool`` decides the shape)."""
    return pin.package is None and mcp_server_of_tool(pin.tool_id) is not None


async def fetch_mcp_descriptors(
    spec: EngineRunSpec, pins: Sequence[ToolPin]
) -> Sequence[ToolDescriptor]:
    """The default ``McpDescriptorFetcher``: each pinned MCP tool's descriptor, read from M05's
    ``getToolVersion`` with the run's own token (contract M05 section 3 admits a ``run``
    credential).

    **The pinned version, never the server's listing.** The descriptor is the immutable schema
    version the import registered and publish pinned (ADR 0002 rule 10), so a server that changed
    its tools since changes nothing this run offers or validates. An answer that is not an imported
    MCP tool, or names another tool or version, is refused; so is any failure to read one: the
    run cannot offer a tool whose schema it does not hold.
    """
    return await _fetch_pinned(spec, pins, source="mcp", kind="MCP tool")


async def fetch_openapi_descriptors(
    spec: EngineRunSpec, pins: Sequence[ToolPin]
) -> Sequence[ToolDescriptor]:
    """Each pinned imported API operation's descriptor, read exactly as ``fetch_mcp_descriptors``
    reads an MCP tool's: the pinned version from ``getToolVersion``, never the import's current
    snapshot. Its ``http_call`` is what the box sends, so an answer without one is refused too."""
    found = await _fetch_pinned(spec, pins, source="openapi", kind="API operation")
    for descriptor in found:
        if descriptor.http_call is None:
            raise ToolsUnavailable(
                f"the descriptor read for {descriptor.tool_id} version "
                f"{descriptor.schema_version} carries no call to send"
            )
    return found


async def _fetch_pinned(
    spec: EngineRunSpec, pins: Sequence[ToolPin], *, source: str, kind: str
) -> Sequence[ToolDescriptor]:
    from oaf_engines.harness.ledger import _client_for

    client = _client_for(spec)
    found: list[ToolDescriptor] = []
    for pin in pins:
        path = f"/v1/tools/{urllib.parse.quote(pin.tool_id, safe='')}/versions/{pin.schema_version}"
        try:
            answer, _ = await client.call("GET", path)
            descriptor = ToolDescriptor.model_validate(answer)
        except Exception as failed:  # noqa: BLE001 - the reason is named by type, never a value
            raise ToolsUnavailable(
                f"the pinned {kind} {pin.tool_id} version {pin.schema_version} could not be "
                f"read ({type(failed).__name__})"
            ) from None
        if (
            descriptor.source != source
            or descriptor.tool_id != pin.tool_id
            or descriptor.schema_version != pin.schema_version
        ):
            raise ToolsUnavailable(
                f"the descriptor read for {pin.tool_id} version {pin.schema_version} is not that "
                f"imported {kind}"
            )
        found.append(descriptor)
    return tuple(found)


def mcp_routes(tools: Sequence[ToolDescriptor], broker_url: str) -> dict[str, str]:
    """The broker route of each pinned server: ``<broker>/c/<mcps id>``. The runner binds one
    route per server the run pins, named by the server id (oaf-runner#77); M9 lists none in the
    spec's ``routes``, so the box forms it from the broker it was given."""
    base = broker_url.rstrip("/")
    servers = sorted({mcp_server_of_tool(t.tool_id) or "" for t in tools} - {""})
    return {server: f"{base}/c/{server}" for server in servers}


def free_routes(hosts: Sequence[str], broker_url: str) -> dict[str, str]:
    """The credential-free route of each of the agent's allowed hosts: ``free.<host>`` on
    ``<broker>/c/free.<host>``. The runner opens these on the broker from the same frozen
    definition (C41, ``oaf_runner.broker.credential_free``), and M9 lists none in the spec's
    ``routes`` (the runner refuses a ``free.`` binding), so the box forms them from the broker it
    was given, as it does an MCP server's route. Without them ``rss.read``, ``web.fetch`` and the
    ``http.*`` tools find no route for an allowed host and refuse it inside the box
    (``broker.destination_not_bound``) before any request leaves it."""
    base = broker_url.rstrip("/")
    names = sorted({credential_free_route(h) for h in hosts})
    return {name: f"{base}/c/{name}" for name in names}


def openapi_free_routes(tools: Sequence[ToolDescriptor], broker_url: str) -> dict[str, str]:
    """The credential-free route ``free.<server_host>`` of each pinned API operation that has no
    connection kind (a public catalogue API), on ``<broker>/c/free.<host>``. An operation with a
    connection kind takes its import route ``<connection id>.<opi id>`` instead, which M05 names
    and M9 lists in the spec's ``routes``; the box forms none of those. The executor sends each
    operation only on its own host's route, so offering one host's route gives no other tool it."""
    hosts = sorted(
        {t.http_call.server_host for t in tools if t.http_call and t.connection_kind is None}
    )
    return free_routes(hosts, broker_url)


def box_runner(
    spec: EngineRunSpec,
    mcp_tools: Sequence[ToolDescriptor] = (),
    openapi_tools: Sequence[ToolDescriptor] = (),
) -> ToolRunner:
    """The box's runner (P3-1b): oaf-box's ``BoxToolRunner``, with the built-in tools behind it.

    The built-ins run as before, over the run's checkout (``builtin_runner``); a run with no
    checkout gets no built-ins, and a built-in pin is refused before this is called. Package tools
    run each in its own venv, built afresh at every box start from the signed archive the runner
    mounted (oaf-box#24). Which routes a package tool may use: every route of the run except the
    provider's is offered as *bound*, and the library gives a tool only the bound routes its
    descriptor also *declares* (a connection kind's templates, or its hosts' credential-free
    routes). The library's filter is the boundary; the binding here is the widest it may narrow.
    Isolation between two tools of one box is a documented limit of the library (oaf-box#25): the
    box is the boundary, one run and one agent with its tools pinned at publish.
    """
    builtins = builtin_runner(spec) if spec.checkout is not None else None
    bound = tuple(r.route for r in spec.routes if r.provider_id is None)
    packaged = {t.pin.tool_id for t in spec.definition.tools if t.pin.package is not None}
    routes = routes_from_spec(spec.routes)
    broker = os.environ.get(BROKER_URL_ENV, "")
    access = _broker_access(spec)
    if broker and not _same_broker(broker, spec):
        # The routes built from the box's broker setting must be on the broker the proxy serves.
        raise ToolsUnavailable(f"the box's {BROKER_URL_ENV} is not the broker the run's routes use")
    if mcp_tools:
        if not broker:
            raise ToolsUnavailable(
                f"the agent pins MCP tools but the box has no {BROKER_URL_ENV} to reach them"
            )
        routes.update(mcp_routes(mcp_tools, broker))
    public = openapi_free_routes(openapi_tools, broker) if broker else {}
    if any(t.connection_kind is None for t in openapi_tools) and not broker:
        raise ToolsUnavailable(
            f"the agent pins a public API but the box has no {BROKER_URL_ENV} to reach it"
        )
    for name, base in public.items():
        routes.setdefault(name, base)
    hosts = spec.definition.allowed_hosts or ()
    if hosts and packaged:
        if not broker:
            raise ToolsUnavailable(
                f"the agent has allowed hosts but the box has no {BROKER_URL_ENV} to reach them"
            )
        free = free_routes(hosts, broker)
        routes.update(free)
        # Offered like every other route; the library gives them only to a tool that may take
        # one (``FREE_ROUTE_TOOLS``, or a descriptor's own hosts).
        bound = bound + tuple(name for name in free if name not in bound)
    # Under ``ask`` and ``any_public`` the web tools send a site the run has not listed through
    # ``free.*`` and the broker asks the person (OpenAgenticFramework#55), so it is there whether
    # or not the agent lists any site. Only the platform's four web tools get it: the library gives
    # a tool that declares ``hosts`` its whole bound list, so binding it wider would let a
    # third-party tool reach any site.
    web_tools = {
        t.pin.tool_id
        for t in spec.definition.tools
        if t.pin.tool_id in FREE_ROUTE_TOOLS
        and (t.pin.package or "").split("/", 1)[0] == PLATFORM_PUBLISHER
    }
    wildcard = web_access_routes(os.environ.get(WEB_ACCESS_ENV), broker) if web_tools else {}
    if wildcard and not broker:
        raise ToolsUnavailable(
            f"the run may ask for new sites but the box has no {BROKER_URL_ENV} to reach them"
        )
    routes.update(wildcard)
    # ``files.save_artifact`` runs in this process and uploads through ``artifacts``: the run's own
    # client, M18 under the run's credential (OpenAgenticFramework#740; without it every call was
    # ``platform.unavailable``). A ``path`` is read from the run's checkout, where ``files.write``
    # writes; a run with no checkout stores ``content`` (``files.save_artifact@2``). The memory
    # tools read and write through the same client (``memory``, oaf-engines#43), and
    # ``files.read_text`` downloads a run file through it (``files``, oaf-box#16).
    workspace = spec.checkout.path if spec.checkout is not None else CHECKOUT_PATH
    client = _client_for(spec)
    return BoxToolRunner(
        builtins=builtins,
        routes=routes,
        tool_routes={
            tool_id: bound + tuple(wildcard) if tool_id in web_tools else bound
            for tool_id in sorted(packaged)
        },
        broker_token=spec.broker_token,
        broker_access=access,
        mcp_tools=tuple(mcp_tools),
        openapi_tools=tuple(openapi_tools),
        artifacts=client,
        memory=client,
        files=client,
        workspace=workspace,
    )


def assistant_runner(
    spec: EngineRunSpec, emit: Emit
) -> tuple[ToolRunner, Sequence[ToolDescriptor]]:
    """The default ``AssistantRunnerFactory``: oaf-box's ``assistant_tool_runner`` over a client
    built from the spec (the run token, the API relay, the fencing), reporting through ``emit``.
    The mount and the platform root come from the box's environment, as oaf-box reads them."""
    from oaf_engines.harness.ledger import _client_for

    if REPORTS_TOOL_CALLS is not True:  # pragma: no cover - the executor's own promise
        raise ToolsUnavailable("the assistant's executor does not report its own tool calls")
    conversation = spec.memory_binding.conversation_id
    if spec.memory_binding.kind != "assistant_conversation" or conversation is None:
        raise ToolsUnavailable("only an assistant conversation's run has the assistant's tools")
    # The run's own oaf/assistant pin decides which mount is read (/oaf/packages/<64 hex>/, the
    # runner's), verified against the run's mounted trust root (M15 section 3, oaf-orchestrator#6).
    # The mode the platform wrote into the run's input when it started it. A missing one is None,
    # for which oaf-box asks for the agent's test run before a publish (OpenAgenticFramework#68).
    mode = spec.task_input.get("mode")
    runner = assistant_tool_runner(
        _client_for(spec),
        conversation_id=conversation,
        mode=mode if isinstance(mode, str) else None,
        pins=[t.pin for t in spec.definition.tools],
        emit=emit,
    )
    return runner, tuple(runner.descriptors)


def package_mounts(pins: Sequence[ToolPin]) -> list[PackageMount]:
    """One ``PackageMount`` per pinned package version, from the pins themselves.

    The spec carries no mount list (M07 ``EngineRunSpec`` names none), and the library locates and
    checks a mount by what a pin holds: the identity digest (its directory under
    ``/oaf/packages``), the package and its version (each must match the verified manifest). The
    archive and signature fields are the runner's M18 handles, which the box never sees; they are
    set to the file names the runner writes into the mount (oaf-box#24 ruling 1), and nothing reads
    them in the box.
    """
    mounts: dict[str, PackageMount] = {}
    for pin in pins:
        if pin.package is None or pin.package_version is None or pin.identity_digest is None:
            raise ToolsUnavailable(f"the agent pins {pin.tool_id} with no package identity")
        mounts.setdefault(
            pin.identity_digest,
            PackageMount(
                package=pin.package,
                package_version=pin.package_version,
                identity_digest=pin.identity_digest,
                archive_object="package.oafx",
                signature_objects=("package.oafx.sig",),
            ),
        )
    return list(mounts.values())


async def prepare_packages(runner: ToolRunner, pins: Sequence[ToolPin]) -> Sequence[ToolDescriptor]:
    """The default ``PackagePreparer``: verify every pinned package against the runner-supplied
    trust root and install it, at this box start (ADR 0002 rules 4-5), then answer the descriptors
    of the tools the packages provide. Any refusal raises the library's ``ApiError`` and installs
    nothing."""
    await runner.prepare_box(package_mounts(pins), read_trust_root(TRUST_DIR))
    descriptors = getattr(runner, "descriptors", ())
    return tuple(descriptors)


async def run_tool(runner: ToolRunner, call: ToolCall) -> ToolResult:
    """``runner.execute(call)``, and a ``platform.internal`` error result if it raised anyway.

    The exception's text is dropped: it may name a path or hold a value the agent should not see.
    A result that stands in for a raising read tool is still ``untrusted`` when the tool's results
    always are (S10-2), so an error never hides the first read of outside content.
    """
    try:
        return await runner.execute(call)
    except Exception:  # noqa: BLE001 - rule 3: a failed call goes back to the agent
        return ToolResult(
            error=ToolError(code="platform.internal", message="the tool failed inside the box"),
            untrusted=call.tool_id in UNTRUSTED_RESULT_TOOLS
            or mcp_server_of_tool(call.tool_id) is not None,
        )


def unknown_tool_result(name: str) -> ToolResult:
    """What a call naming a tool the run did not offer gets back (rule 3: never a crash)."""
    return ToolResult(
        error=ToolError(code="tool.not_found", message=f"no tool named {name} is offered"),
        untrusted=False,
    )


def result_content(result: ToolResult) -> str:
    """The text a tool result goes back to the model as: the output, or the error, as JSON."""
    if result.error is not None:
        body: dict[str, Any] = {
            "error": {"code": result.error.code, "message": result.error.message}
        }
    else:
        body = result.output or {}
    return json.dumps(body, ensure_ascii=False, sort_keys=True)
