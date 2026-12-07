# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""An output too large for one event, stored as a file of the run (OpenAgenticFramework#759).

M09 refuses an event payload over 65,536 bytes (``run.event_too_large``, measured as
``harness.bounded`` measures it), and the refusal ends the box. ``run.output.produced`` **is** the
run's output, so it cannot be cut the way a tool call's record is. M07 and M09 already give the
event a ``file_ids`` list, and M09's own words for the 413 are "store large data as a file". So an
answer, or a structured ``data``, that would push the event over the limit is stored as a file
owned by the run (M18 ``createFile`` then ``uploadFileContent``, under the run credential, as
``files.save_artifact`` and engine A already store theirs) and named in ``file_ids``.

``OutputFiles`` is the one call this needs. ``BoxOutputFiles`` is the production side, over
oaf-box's ``BoxClient.save_file``. It does not widen ``RunServices``: adding a method to that
protocol would break every implementer of it for an operation only this path calls.
"""

from collections.abc import Callable
from typing import Protocol

from oaf_box.agent.client import BoxClient
from oaf_box.agent.errors import BoxStop, Refused, Unreachable
from oaf_kernel.contracts.m07_engines import EngineRunSpec
from oaf_kernel.errors import ApiError

from oaf_engines.harness.ledger import LEDGER_UNREACHABLE, _as_api_error, _client_for

__all__ = [
    "ANSWER_CONTENT_TYPE",
    "ANSWER_FILE",
    "DATA_CONTENT_TYPE",
    "DATA_FILE",
    "BoxOutputFiles",
    "OutputFiles",
    "OutputFilesFactory",
    "box_output_files",
]

#: The file an answer over the event limit is stored as.
ANSWER_FILE = "answer.txt"
ANSWER_CONTENT_TYPE = "text/plain; charset=utf-8"
#: The file a structured output (``data``) over the event limit is stored as.
DATA_FILE = "output.json"
DATA_CONTENT_TYPE = "application/json"


class OutputFiles(Protocol):
    """Store one file owned by the run; answer its id."""

    async def save(self, name: str, content_type: str, data: bytes) -> str: ...


OutputFilesFactory = Callable[[EngineRunSpec], OutputFiles]


class BoxOutputFiles:
    """``OutputFiles`` over the box's ``BoxClient``: the run token on every call.

    Errors arrive as ``ApiError`` so the engine can treat them like any other platform refusal:
    a stop answer keeps its code (it ends the box), a refusal keeps its code, and an API that
    could not be reached is ``run.ledger_unreachable``, as for the other services."""

    def __init__(self, client: BoxClient) -> None:
        self._client = client

    def __repr__(self) -> str:
        return f"BoxOutputFiles({self._client!r})"

    async def save(self, name: str, content_type: str, data: bytes) -> str:
        try:
            return await self._client.save_file(name, content_type, data)
        except BoxStop as stop:
            raise _as_api_error(stop) from None
        except Refused as refused:
            raise ApiError(refused.code, status=refused.status) from None
        except Unreachable:
            raise ApiError(LEDGER_UNREACHABLE, status=503) from None


def box_output_files(spec: EngineRunSpec) -> OutputFiles:
    """The default ``OutputFilesFactory``."""
    return BoxOutputFiles(_client_for(spec))
