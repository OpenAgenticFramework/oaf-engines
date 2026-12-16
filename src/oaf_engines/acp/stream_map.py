# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The ACP client's lines (``acp.client``) as the base engine's stream items (``coding.stream``).

ACP reports no model, no key source and no tool-server state, so ``Init`` carries none of them and
the base logs them as unreported. Usage is ``None``: the step gate reports each call's counts."""

import json
from typing import Any

from oaf_engines.coding.stream import Init, Log, Result, StreamItem, cut

__all__ = ["AcpStreamMap"]


class AcpStreamMap:
    """One ACP process's lines, as items. Satisfies ``coding.stream.StreamSource``."""

    def __init__(self) -> None:
        self._session: str | None = None

    def feed(self, raw: str) -> list[StreamItem]:
        try:
            line: Any = json.loads(raw)
        except ValueError:
            line = None
        if not isinstance(line, dict):
            text = raw.strip()
            return [Log(cut(text))] if text else []
        kind = line.get("t")
        if kind == "init":
            session = line.get("session")
            self._session = session if isinstance(session, str) else None
            return [Init(session_id=self._session, model=None, api_key_source=None)]
        if kind == "log":
            return [Log(cut(str(line.get("line", ""))))]
        if kind == "result":
            return [
                Result(
                    ok=line.get("ok") is True,
                    text=str(line.get("text", "")),
                    subtype=str(line.get("stop", "")),
                    usage=None,
                    session_id=self._session,
                    closing=True,
                )
            ]
        return []
