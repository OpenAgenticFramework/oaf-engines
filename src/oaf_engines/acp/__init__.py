# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Any coding tool that speaks ACP (the Agent Client Protocol), described by one settings file.

=====================  ==========================================================================
``acp.settings``       the settings file: what the tool is, how it is started, which settings
                       point it at the step gate, what it may do, and what a workspace must not
                       carry for it
``acp.client``         the ACP client over the tool's stdin and stdout
``acp.stream_map``     what the client prints, as the base engine's stream items
``acp.cli``            ``AcpCli``: the ``coding.cli.CodingCli`` seam for any ACP tool
``acp.engine``         ``AcpEngine``: the base coding engine with that seam
=====================  ==========================================================================

No code here names a tool. The tools we know are the files in ``acp/tools``; an image carries one
of them at the path in ``OAF_CODING_TOOL``. Nothing is imported eagerly (see ``coding``).
"""

__all__: list[str] = []
