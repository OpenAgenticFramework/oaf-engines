# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The harness's broker proxy: one per broker, started on first use (oaf-engines#133).

The agent's shell runs as the box's user, so it can read the environment of every process the
harness starts. No such process is given the broker token. Each git command and each package tool
with routes gets a lease of this proxy instead (oaf-box ``BrokerProxy``): a token of its own,
accepted only here, for that call's routes, until the call ends. The proxy is a thread of the
harness, which is non-dumpable (#134), so the broker token stays in memory the shell cannot read.

The proxy forwards only to the broker it was built for, and that broker is read from the run's
spec (``spec_broker``: the one origin every ``BoxRoute`` is on), never from anything in the
workspace. A box has one broker, so one proxy.

Every place in this package that starts such a child takes this proxy as its ``broker_access``:
the checkout (``minimal.engine``'s clone step) and the tool runners (``minimal.tools``).
"""

import threading

from oaf_box.broker_proxy import BrokerProxy, origin_of
from oaf_kernel.contracts.m07_engines import EngineRunSpec

__all__ = ["harness_proxy", "spec_broker"]

_proxies: dict[str, BrokerProxy] = {}
_lock = threading.Lock()


def spec_broker(spec: EngineRunSpec) -> str:
    """The broker's origin: the one origin of every route in the spec. ``ValueError`` when the
    routes name none or more than one, rather than a guess."""
    origins = {origin_of(route.base_url) for route in spec.routes}
    if len(origins) != 1:
        raise ValueError("the run's routes are not all on one broker")
    return origins.pop()


def harness_proxy(broker_url: str) -> BrokerProxy:
    """This harness's proxy to ``broker_url``'s origin, listening on loopback from first use."""
    origin = origin_of(broker_url)
    with _lock:
        if origin not in _proxies:
            _proxies[origin] = BrokerProxy(origin)
        return _proxies[origin]
