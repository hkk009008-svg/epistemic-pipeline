"""The sync NDJSON stream must log the real error of a failed pipeline.

The worker thread stores the exception and the generator reports it after
the thread is done, outside any ``except`` block. ``logger.exception`` there
logged "NoneType: None" instead of the traceback.
"""
from __future__ import annotations

import json
import logging

from api import routes as routes_mod
from pipeline.models import PipelineRequest


class _Boom(RuntimeError):
    pass


def _failing_pipeline(req, emit=None):
    raise _Boom("pipeline exploded")


def test_sync_stream_logs_the_worker_exception(monkeypatch, caplog):
    monkeypatch.setattr(routes_mod, "run_pipeline", _failing_pipeline)

    with caplog.at_level(logging.ERROR, logger=routes_mod.logger.name):
        lines = list(routes_mod._stream_pipeline(PipelineRequest(prompt="log probe")))

    final = json.loads(lines[-1])
    assert final == {"type": "error", "detail": "Internal server error", "status_code": 500}

    records = [r for r in caplog.records if "sync streaming pipeline" in r.getMessage()]
    assert len(records) == 1
    exc_info = records[0].exc_info
    assert exc_info is not None and exc_info[0] is _Boom
    assert "pipeline exploded" in caplog.text
    assert "NoneType: None" not in caplog.text
