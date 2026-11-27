"""Attempt accounting and replay limits shared by otherwise independent tools."""
from http.client import IncompleteRead
from io import BytesIO
from unittest.mock import Mock
from urllib.request import Request

import pytest

from tool._call_control import CallControl, current_call
from tool._http_retry import read_with_retry
from tool._network_errors import HttpCallCancelled


def test_new_post_adapter_defaults_to_no_replay_after_response():
    request = Request("https://example.org/query", data=b"sample request")
    opener = Mock(return_value=BytesIO())
    read = Mock(side_effect=IncompleteRead(b"", 10))
    with pytest.raises(IncompleteRead):
        read_with_retry(request, timeout=5, opener=opener, read=read)
    assert opener.call_count == 1


@pytest.mark.parametrize("stop", ["cancel", "deadline"])
def test_reconnect_only_counted_if_the_next_attempt_can_start(stop):
    request = Request("https://example.org/query")
    control = CallControl()
    token = current_call.set(control)
    def disconnect(*args, **kwargs):
        if stop == "cancel":
            control.cancelled.set()
        else:
            control.deadline = 0
        raise ConnectionResetError()

    opener = Mock(side_effect=disconnect)
    try:
        with pytest.raises(HttpCallCancelled if stop == "cancel" else TimeoutError):
            read_with_retry(request, timeout=5, opener=opener, read=lambda response: response.read(), delay=0)
    finally:
        current_call.reset(token)
    assert opener.call_count == 1 and not control.retry_diagnostics()
