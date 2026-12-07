# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The public API as the assistant's run reaches it through the relay, in memory.

``AssistantPlatform`` serves, over an ``httpx.MockTransport`` behind the box's real ``BoxClient``,
the operations the assistant's workflow exit test needs:

* **M08**, the kernel's own ``FakeWorkflows`` with the **real** expression library
  (``CelExpressionLibrary``) and node-kind catalogue: drafts, the lock, ``If-Match``,
  ``checkExpression`` and graph problems are the kernel's, not this file's. The run's credential is
  the assistant's on-behalf-of run: ``run_scope`` names its user and the kernel's
  ``ASSISTANT_ALLOWED_OPERATIONS``;
* **M15**, ``recordAssistantChange`` (checked against M08's audit entry for the forward call's
  request id, as M15 does) and the conversation's turns (``listAssistantTurns``,
  ``appendAssistantTurns``).

Every route is one of oaf-box's ``OPERATIONS`` (the paths the tools call) or a turns route; any
other request is ``request.not_found``. Every request must carry the run token. ``checked``
records every ``checkExpression`` the assistant made and what M08 answered.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any

import httpx
from oaf_box.agent.client import BoxClient, new_http_client
from oaf_box.agent.tokens import BoxTokens
from oaf_box.assistant_tools._api import OPERATIONS
from oaf_kernel.context import Actor, TenantContext
from oaf_kernel.contracts.m01_identity import RunScope
from oaf_kernel.contracts.m08_workflows import WorkflowGraph
from oaf_kernel.contracts.m15_assistant import ASSISTANT_ALLOWED_OPERATIONS
from oaf_kernel.errors import ApiError
from oaf_kernel.expressions import CelExpressionLibrary
from oaf_kernel.fakes.m08_workflows import FakeWorkflows
from oaf_kernel.ids import new_id
from oaf_kernel.workflows.recipes import DEFAULT_LIMIT, search_recipes
from pydantic import SecretStr, ValidationError

from tests.fixtures import API_BASE_URL, RUN_ID, RUN_TOKEN

TENANT = "tnt_0190c0de00007000800000000000000e"
USER = "usr_0190c0de00007000800000000000000f"
CONVERSATION = "asc_0190c0de0000700080000000000000aa"
TURNS = f"/v1/assistant/conversations/{CONVERSATION}/turns"

_ROUTES = [
    (op, method, re.compile("^" + re.sub(r"\{(\w+)\}", r"(?P<\1>[^/]+)", path) + "$"))
    for op, (method, path) in OPERATIONS.items()
]


class _Identity:
    """M01 as M08's fake asks it: the assistant run's on-behalf-of scope (R12)."""

    async def run_scope(self, ctx: TenantContext, run_id: str) -> RunScope:
        if run_id != RUN_ID:
            raise ApiError("auth.forbidden", status=403)
        return RunScope(
            version_ref="assistant@2",
            started_by=USER,
            bound_connection_ids=frozenset(),
            providers=frozenset(),
            child_refs=frozenset(),
            on_behalf_of_user_id=USER,
            allowed_operations=ASSISTANT_ALLOWED_OPERATIONS,
        )


class _Unused:
    """M05 and M06 as M08 needs them only at publish, which the exit test does not reach."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"the exit test does not publish ({name})")


def _error(status: int, code: str) -> httpx.Response:
    return httpx.Response(status, json={"error": {"code": code, "message": "refused"}})


@dataclass
class AssistantPlatform:
    library: CelExpressionLibrary = field(default_factory=CelExpressionLibrary)
    workflows: FakeWorkflows = field(init=False)
    turns: list[dict[str, Any]] = field(default_factory=list)
    changes: list[dict[str, Any]] = field(default_factory=list)
    #: Every ``checkExpression`` body and M08's answer, in order.
    checked: list[tuple[dict[str, Any], dict[str, Any]]] = field(default_factory=list)
    #: Every operation served, in order.
    operations: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.workflows = FakeWorkflows(
            tools=_Unused(), agents=_Unused(), identity=_Identity(), library=self.library
        )
        self.workflows.set_role(USER, "builder")

    def client(self) -> BoxClient:
        tokens = BoxTokens(
            run_id=RUN_ID,
            fencing=1,
            run_token=SecretStr(RUN_TOKEN),
            api_url=API_BASE_URL,
            broker_url=None,
            broker_token=None,
            provider_base_url=None,
        )
        return BoxClient(tokens, new_http_client(httpx.MockTransport(self._handle)))

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def graph(self, workflow_id: str) -> WorkflowGraph:
        """The draft graph as M08 holds it now."""
        return self.workflows._rows[(TENANT, workflow_id)].graph.model_copy(deep=True)

    def workflow_ids(self) -> list[str]:
        return [wf for (tenant, wf) in self.workflows._rows if tenant == TENANT]

    # ------------------------------------------------------------------ transport

    def _ctx(self) -> TenantContext:
        return TenantContext(
            tenant_id=TENANT,
            actor=Actor(kind="run", id=RUN_ID),
            credential="run",
            credential_hash=SecretStr("planted-hash"),
            source="assistant",
            request_id=new_id("req"),
        )

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == f"Bearer {RUN_TOKEN}"
        path = request.url.path
        body = json.loads(request.content) if request.content else None
        if path == TURNS:
            return self._turns(request, body)
        found = [
            (operation, m)
            for operation, method, pattern in _ROUTES
            if method == request.method and (m := pattern.match(path))
        ]
        if not found:
            return _error(404, "request.not_found")
        operation, match = found[0]
        self.operations.append(operation)
        ctx = self._ctx()
        try:
            status, answer = await self._serve(operation, ctx, match.groupdict(), request, body)
        except ApiError as refused:
            return _error(refused.status, refused.code)
        except ValidationError:
            return _error(422, "request.validation")
        response = httpx.Response(status) if answer is None else httpx.Response(status, json=answer)
        response.headers["X-Request-ID"] = ctx.request_id
        return response

    def _turns(self, request: httpx.Request, body: Any) -> httpx.Response:
        if request.method == "POST":
            for message in body["turns"]:
                self.turns.append(
                    {
                        "id": new_id("atn"),
                        "conversation_id": CONVERSATION,
                        "seq": len(self.turns) + 1,
                        "run_id": RUN_ID,
                        "message": message,
                        "created_at": "2026-11-19T00:00:00Z",
                    }
                )
            return httpx.Response(204)
        return httpx.Response(200, json={"items": list(self.turns), "next_cursor": None})

    async def _serve(
        self,
        op: str,
        ctx: TenantContext,
        path: dict[str, str],
        request: httpx.Request,
        body: Any,
    ) -> tuple[int, Any]:
        wf = path.get("workflow_id", "")
        flows = self.workflows
        if op == "createWorkflow":
            view = await flows.create_workflow(
                ctx, body["name"], description=body.get("description", "")
            )
            return 201, view.model_dump(mode="json")
        if op == "getWorkflow":
            return 200, (await flows.get_workflow(ctx, wf)).model_dump(mode="json")
        if op == "updateWorkflowDraft":
            if_match = int(request.headers["if-match"])
            graph = WorkflowGraph.model_validate(body["graph"])
            view = await flows.update_draft(ctx, wf, if_match, graph=graph)
            return 200, view.model_dump(mode="json")
        if op in ("acquireWorkflowLock", "renewWorkflowLock"):
            take = flows.acquire_lock if op == "acquireWorkflowLock" else flows.renew_lock
            state = await take(ctx, wf)
            return 200, {
                "holder": state.holder_user_id,
                "acquired_at": state.acquired_at.isoformat(),
                "renewed_at": state.renewed_at.isoformat(),
                "expires_at": state.renewed_at.isoformat(),
            }
        if op == "releaseWorkflowLock":
            await flows.release_lock(ctx, wf)
            return 204, None
        if op == "listRecipes":
            # OpenAgenticFramework#743: the kernel's own search, as oaf-api's M08 answers it.
            params = request.url.params
            found = search_recipes(params["q"], limit=int(params.get("limit", DEFAULT_LIMIT)))
            return 200, found.model_dump(mode="json")
        if op == "listNodeKinds":
            kinds = [
                k.model_dump(mode="json", exclude={"expressions"}) for k in flows.list_node_kinds()
            ]
            group = request.url.params.get("group")
            return 200, {
                "items": [k for k in kinds if group is None or k["group"] == group],
                "next_cursor": None,
            }
        if op == "checkExpression":
            answer = await flows.check_expression(ctx, body)
            dumped = json.loads(json.dumps(answer, default=_dump))
            self.checked.append((body, dumped))
            return 200, dumped
        if op == "previewExpression":
            answer = await flows.preview_expression(ctx, body)
            return 200, json.loads(json.dumps(answer, default=_dump))
        if op == "recordAssistantChange":
            return 201, self._record(body)
        raise ApiError("auth.forbidden", status=403)  # never reached by the exit test

    def _record(self, body: dict[str, Any]) -> dict[str, Any]:
        """M15's check, in short: the reference names a call this run made, audited by M08 with
        source ``assistant``, on that target, at that revision."""
        entry = next((e for e in self.workflows.audit if e.request_id == body["request_id"]), None)
        if (
            entry is None
            or entry.source != "assistant"
            or entry.target_id != body["target_id"]
            or (entry.after or {}).get("revision") != body["revision_after"]
        ):
            raise ApiError("assistant.change_not_recorded", status=409)
        change = {"id": new_id("ach"), **body, "undoable": True, "state": "applied"}
        self.changes.append(change)
        return change


def _dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    raise TypeError(type(value).__name__)
