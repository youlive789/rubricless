from datetime import datetime

import pytest

from rubricless import LogRecord


@pytest.fixture
def make_record():
    def _make(i=0, input="결제 환불 요청", output="billing", signals=None, status=None, **kw):
        signals = signals or {}
        status = status or ("final" if signals else "none")
        return LogRecord(id=f"r{i}", input=input, output=output, policy_version="p0",
                         signals=signals, signal_status=status,
                         timestamp=datetime(2026, 1, 1), **kw)
    return _make
