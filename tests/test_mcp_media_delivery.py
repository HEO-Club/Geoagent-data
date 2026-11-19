"""Transport regressions: no network, no provider quotas consumed."""
import base64
import io
import json
import runpy
from pathlib import Path

import pytest
from PIL import Image

from tool.mcp.media import call_with_images
from tool.mcp.session import McpSession

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def street_session(tmp_path):
    fixture = runpy.run_path(str(ROOT / 'tests/test_streetview_query.py'))
    session = McpSession(workspace_dir=tmp_path / 'runtime')
    session.ctx.extras['streetview_query_provider'] = fixture['FakeStreetviewProvider']()
    return session


def capture(session):
    opened = session.call('streetview_query__open', {
        'purpose': 'offline capture regression', 'area': {'bbox': [113.66, 34.88, 113.68, 34.90]}})
    assert opened['ok'], opened
    return call_with_images(session, 'streetview_query__capture', {
        'purpose': 'offline capture regression', 'session': opened['session'],
        'heading': 90, 'pitch': 0, 'fov': 90})


def test_streetview_pixels_delivered_before_cleanup(street_session):
    payload, images = capture(street_session)
    assert payload['ok'], payload
    assert payload['artifacts']['model_image_count'] == 1
    assert len(images) == 1
    with Image.open(io.BytesIO(base64.b64decode(images[0].data))) as image:
        assert image.width > 0 and image.height > 0
    assert images[0].data not in json.dumps(payload)
    assert not list(street_session.workspace_dir.rglob('*.png'))
    assert '_streetview_image_consumer' not in street_session.ctx.extras
    with pytest.raises(FileNotFoundError):
        street_session.ctx.image_store.resolve(payload['result']['image_id'])


def test_encoding_failure_cleans_up_and_is_not_success(street_session, monkeypatch):
    monkeypatch.setattr('tool.mcp.media.local_image_content', lambda *args: [])
    payload, images = capture(street_session)
    assert payload['ok'] is False
    assert images == []
    assert not list(street_session.workspace_dir.rglob('*.png'))
    assert '_streetview_image_consumer' not in street_session.ctx.extras


def test_search_handles_survive_other_calls_and_do_not_collide(tmp_path):
    from tool.web_page_read._read import _url_from_result_id
    session = McpSession(workspace_dir=tmp_path)
    class Search:
        name = 'fake'
        def search(self, request):
            return {'web': {'results': [{'title': request.query, 'url': f'https://example.com/{request.query}'}]}}
    session.ctx.extras['web_search_engine'] = Search()
    first = session.call('web_search__keyword_search', {'purpose': 'offline search', 'query': 'first'})
    assert first['ok']
    first_id = first['result']['results'][0]['result_id']
    session.ctx.previous_tool_result = {'layers': []}
    assert _url_from_result_id(first_id, session.ctx) == 'https://example.com/first'
    second = session.call('web_search__keyword_search', {'purpose': 'offline search', 'query': 'second'})
    second_id = second['result']['results'][0]['result_id']
    assert first_id != second_id
    assert _url_from_result_id(first_id, session.ctx) == 'https://example.com/first'
    assert _url_from_result_id(second_id, session.ctx) == 'https://example.com/second'


@pytest.mark.parametrize('server', ['generic', 'presentation'])
def test_real_stdio_streetview_transports_image_and_removes_file(tmp_path, server):
    import asyncio
    import os
    import sys
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    workspace = tmp_path / 'stdio'
    async def check():
        parameters = StdioServerParameters(command=sys.executable,
            args=[str(ROOT / 'tests/fixtures/streetview_transport_server.py'), server, str(workspace)],
            env={**os.environ, 'ALLOW_REAL_TOOL_API': 'false', 'PYTHONUTF8': '1'})
        async with stdio_client(parameters) as (read, write):
            async with ClientSession(read, write) as client:
                await client.initialize()
                opened = await client.call_tool('streetview_query__open', {
                    'purpose': 'offline', 'area': {'bbox': [113.66, 34.88, 113.68, 34.90]}})
                payload = json.loads(opened.content[0].text)
                assert payload['ok'], payload
                captured = await client.call_tool('streetview_query__capture', {
                    'purpose': 'offline', 'session': payload['session'], 'heading': 90})
                assert captured.is_error is not True
                assert [block.type for block in captured.content] == ['text', 'image']
                assert json.loads(captured.content[0].text)['ok'] is True
                with Image.open(io.BytesIO(base64.b64decode(captured.content[1].data))) as image:
                    assert image.width > 0
                assert not list(workspace.rglob('*.png'))
    asyncio.run(check())


def test_streetview_transient_transport_retries_once(monkeypatch):
    from tool.streetview_query import _streetview as street
    attempts = []
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return b'image'
    def fetch(request, timeout):
        attempts.append(timeout)
        if len(attempts) == 1:
            raise TimeoutError('transient')
        return Response()
    monkeypatch.setattr(street.urllib.request, 'urlopen', fetch)
    assert street._http_bytes('https://example.com', headers={}, timeout_sec=30, error_prefix='test') == b'image'
    assert attempts == [15, 15]


def test_streetview_auth_error_is_not_retried(monkeypatch):
    import urllib.error
    from tool.streetview_query import _streetview as street
    attempts = []
    def fetch(*args, **kwargs):
        attempts.append(1)
        raise urllib.error.HTTPError('https://example.com', 403, 'Forbidden', {}, io.BytesIO(b'denied'))
    monkeypatch.setattr(street.urllib.request, 'urlopen', fetch)
    with pytest.raises(street.EngineUnavailableError, match='HTTP 403'):
        street._http_bytes('https://example.com', headers={}, timeout_sec=30, error_prefix='test')
    assert len(attempts) == 1


@pytest.mark.parametrize('kind', ['page', 'video'])
def test_page_screenshots_and_video_frames_deliver_only_owned_registered_pixels(tmp_path, kind):
    from tool.mcp.media import local_image_content
    session = McpSession(workspace_dir=tmp_path / 'runtime')
    for index in range(1, 4):
        image = session.workspace_dir / f'frame{index}.png'
        Image.new('RGB', (32, 24), (index * 20, 50, 100)).save(image)
        session.ctx.image_store.register(image, image_id=f'img_{index}')
    outside = tmp_path / 'outside.png'
    Image.new('RGB', (8, 8)).save(outside)
    session.ctx.image_store.register(outside, image_id='img_4')
    if kind == 'page':
        name = 'web_page_read__open_result'
        payload = {'ok': True, 'result': {}, 'artifacts': {'screenshot': 'img_1'}}
        expected = 1
    else:
        name = 'video_frame_extract__frame_retrieve'
        payload = {'ok': True, 'result': {'frames': [
            {'image_id': value} for value in ['img_4', str(outside), 'img_1', 'img_1', 'img_2', 'img_3']]}}
        expected = 2
    blocks = local_image_content(session, name, payload)
    assert len(blocks) == expected
    for block in blocks:
        with Image.open(io.BytesIO(base64.b64decode(block.data))) as image:
            assert image.size == (32, 24)
        assert block.data not in json.dumps(payload)
    assert local_image_content(session, name, {**payload, 'ok': False}) == []


@pytest.mark.parametrize('content_type', ['text/html; charset=utf-8', 'application/xhtml+xml'])
def test_video_fetch_rejects_playback_html_before_caching(tmp_path, monkeypatch, content_type):
    from tool.video_frame_extract import _extract as video
    from tool._http_safety import PublicPageHTTPHandler, PublicPageHTTPSHandler, PublicHttpRedirectHandler
    monkeypatch.setattr(video, '_allow_real_api', lambda: True)
    monkeypatch.setattr(video, 'require_public_page_url', lambda url: url)
    handlers = []
    class Response:
        headers = {'Content-Type': content_type}
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def geturl(self): return 'https://example.com/watch'
        def read(self, *args): raise AssertionError('HTML must not be read as video')
    class Opener:
        def open(self, *args, **kwargs): return Response()
    def build(*items):
        handlers.extend(items)
        return Opener()
    monkeypatch.setattr(video.urllib.request, 'build_opener', build)
    destination = tmp_path / 'download.mp4'
    with pytest.raises(video.ExtractInputError) as error:
        video.HttpVideoFetcher().fetch('https://example.com/watch', destination)
    assert error.value.error_code == 'unsupported_media'
    assert not destination.exists()
    assert any(isinstance(h, PublicPageHTTPHandler) for h in handlers)
    assert any(isinstance(h, PublicPageHTTPSHandler) for h in handlers)
    assert any(isinstance(h, PublicHttpRedirectHandler) for h in handlers)
