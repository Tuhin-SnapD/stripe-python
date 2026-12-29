from typing import Any

import pytest

from stripe._http_client import HTTPClient, _aclosing_iter, _closing_iter


class TrackingStream:
    """A streaming body that records whether it was closed."""

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.closed = False

    def __iter__(self):
        for chunk in self.chunks:
            yield chunk

    def close(self):
        self.closed = True


class AsyncTrackingStream:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.closed = False

    def __aiter__(self):
        async def gen():
            for chunk in self.chunks:
                yield chunk

        return gen()

    async def aclose(self):
        self.closed = True


class StubClient(HTTPClient):
    """HTTPClient whose responses are scripted per attempt."""

    name = "stub"

    def __init__(self, responses):
        super().__init__()
        self._responses = list(responses)
        self.calls = 0

    def _next(self):
        response = self._responses[self.calls]
        self.calls += 1
        return response

    def request(self, method, url, headers, post_data=None, *, _usage=None):
        return self._next()

    def request_stream(self, method, url, headers, post_data=None) -> Any:
        return self._next()

    async def request_async(self, method, url, headers, post_data=None, *, _usage=None):
        return self._next()

    async def request_stream_async(self, method, url, headers, post_data=None):
        return self._next()

    def _sleep_time_seconds(self, num_retries: int) -> float:
        return 0

    async def sleep_async(self, sleep_time: float) -> None:
        return None


def test_discarded_stream_is_closed_before_retry():
    first = TrackingStream([b"retry"])
    second = TrackingStream([b"success"])
    client = StubClient([(first, 503, {}), (second, 200, {})])

    content, status, _ = client.request_stream_with_retries(
        "get", "https://api.stripe.com/v1/x", {}, max_network_retries=1
    )

    assert status == 200
    assert client.calls == 2
    assert first.closed, "the discarded 503 stream was not closed"
    assert list(content) == [b"success"]


def test_final_error_stream_is_returned_unread():
    first = TrackingStream([b"retry"])
    second = TrackingStream([b"still failing"])
    client = StubClient([(first, 503, {}), (second, 503, {})])

    content, status, _ = client.request_stream_with_retries(
        "get", "https://api.stripe.com/v1/x", {}, max_network_retries=1
    )

    assert status == 503
    assert first.closed
    assert not second.closed, "the returned stream must stay readable"
    assert list(content) == [b"still failing"]


def test_non_streaming_retry_is_unchanged():
    client = StubClient([({}, 503, {}), ({"ok": True}, 200, {})])

    body, status, _ = client._request_with_retries_internal(
        "get",
        "https://api.stripe.com/v1/x",
        {},
        None,
        is_streaming=False,
        max_network_retries=1,
    )

    assert status == 200
    assert body == {"ok": True}
    assert client.calls == 2


@pytest.mark.asyncio
async def test_discarded_stream_is_closed_before_retry_async():
    first = AsyncTrackingStream([b"retry"])
    second = AsyncTrackingStream([b"success"])
    client = StubClient([(first, 503, {}), (second, 200, {})])

    content, status, _ = await client.request_stream_with_retries_async(
        "get", "https://api.stripe.com/v1/x", {}, max_network_retries=1
    )

    assert status == 200
    assert client.calls == 2
    assert first.closed, "the discarded 503 stream was not closed"
    chunks = [chunk async for chunk in content]
    assert chunks == [b"success"]


def test_closing_iter_closes_when_iteration_stops_early():
    stream = TrackingStream([b"a", b"b"])

    iterator = _closing_iter(stream, stream.close)
    assert next(iterator) == b"a"
    iterator.close()

    assert stream.closed


@pytest.mark.asyncio
async def test_aclosing_iter_closes_when_iteration_stops_early():
    stream = AsyncTrackingStream([b"a", b"b"])

    iterator = _aclosing_iter(stream, stream.aclose)
    assert await iterator.__anext__() == b"a"
    await iterator.aclose()

    assert stream.closed
