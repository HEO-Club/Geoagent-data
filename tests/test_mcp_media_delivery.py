"""Transport regressions: no network, no provider quotas consumed."""
import base64
import io
import json
import runpy
from pathlib import Path

import pytest
from PIL import Image

from tool._call_control import CallControl, current_call
from tool.contract import Observation
from tool.mcp.media import call_with_images
from tool.mcp.session import McpSession

ROOT = Path(__file__).resolve().parents[1]
SATELLITE_AREA = {'bbox': [113.5, 34.7, 113.8, 34.9]}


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


@pytest.mark.parametrize(('operation', 'failure'), [
    ('crop', 'unregistered'), ('zoom', 'damaged_file'), ('enhance', 'missing_id'),
])
def test_edit_publication_requires_a_decodable_image(tmp_path, operation, failure):
    original = tmp_path / 'original.png'
    Image.new('RGB', (12, 8), 'red').save(original)
    session = McpSession(workspace_dir=tmp_path, initial_images=[original])
    args = {'purpose': 'verify edited image', 'image': '$current_image', 'region': [2, 2, 10, 6]}
    first, first_images = call_with_images(session, 'image_edit__crop', args)
    assert first['ok'] and first['artifacts']['model_image_count'] == len(first_images) == 1
    delivered_id = first['result']['image_id']
    assert first['artifacts']['model_image_ids'] == [delivered_id]
    with Image.open(io.BytesIO(base64.b64decode(first_images[0].data))) as image:
        image.load()
        assert image.size == (8, 4) and image.getpixel((4, 2))[0] > 240
    current_images = session.ctx.current_images.copy()
    if failure == 'damaged_file':
        damaged = tmp_path / 'damaged.png'
        damaged.write_bytes(b'incomplete image')
        result = {'image_id': session.ctx.image_store.register(damaged)}
    elif failure == 'missing_id':
        result = {}
    else:
        result = {'image_id': 'img_9999'}
    session.dispatcher = lambda *a, **kw: Observation(ok=True, result=result)
    payload, images = call_with_images(session, f'image_edit__{operation}', args)

    assert not payload['ok'] and payload['error_code'] == 'image_delivery_failed'
    assert payload['diagnostics']['stage'] == 'image_delivery'
    assert not images and payload['result'] is None and payload['artifacts'] == {}
    assert session.ctx.current_image == delivered_id and session.ctx.current_images == current_images
    assert session.ctx.previous_tool_result == first['result'] and session.step_results == {1: first['result']}


@pytest.fixture
def map_session(tmp_path):
    session = McpSession(workspace_dir=tmp_path, dispatcher=lambda *a, **kw: Observation(
        ok=True, result={'layers': [{'representation': 'vector'}], 'applied': {'area': kw['inputs']['area']}},
    ))
    first, images = call_with_images(session, 'map_layer_query__load_layer', {'purpose': 'offline', 'area': 'Berlin'})
    assert first['ok'] and not images
    return session


def assert_previous_map_preserved(session):
    assert session.step_index == 2
    assert session.ctx.active_area == 'Berlin'
    assert session.ctx.extras['_previous_tool_step'] == 1
    assert session.step_results == {1: session.ctx.previous_tool_result}
    assert session.ctx.previous_tool_result == {'layers': [{'representation': 'vector'}], 'applied': {'area': 'Berlin'}}


@pytest.mark.parametrize('layers', [
    [{'name': 'roads', 'representation': 'image', 'image_id': 'img_9999'}],
    [{'name': 'roads', 'representation': 'image', 'image_id': []}],
    None,
])
def test_map_reports_failure_if_image_cannot_be_delivered(map_session, layers):
    map_session.dispatcher = lambda *a, **kw: Observation(ok=True, result={'layers': layers})
    payload, images = call_with_images(map_session, 'map_layer_query__load_layer', {'purpose': 'offline', 'area': 'Paris'})
    assert not payload['ok'] and payload['error_code'] == 'image_delivery_failed'
    assert payload['diagnostics']['stage'] == 'image_delivery'
    assert payload['result'] is None and payload['artifacts'] == {}
    assert images == []
    assert_previous_map_preserved(map_session)


@pytest.mark.parametrize('error_code', ['cancelled', 'timeout'])
def test_map_stop_during_delivery_discards_pixels_and_preserves_context(map_session, monkeypatch, error_code):
    from tool.mcp import media
    path = map_session.workspace_dir / 'roads.png'
    Image.new('RGB', (16, 16)).save(path)
    image_id = map_session.ctx.image_store.register(path)
    layers = [{'name': 'roads', 'representation': 'image', 'image_id': image_id}]
    map_session.dispatcher = lambda *a, **kw: Observation(ok=True, result={'layers': layers})
    encode = media.local_image_content
    control = CallControl()

    def stop_after_encoding(*args):
        images = encode(*args)
        assert len(images) == 1
        if error_code == 'timeout':
            control.deadline = 0
        else:
            control.cancelled.set()
        return images

    monkeypatch.setattr(media, 'local_image_content', stop_after_encoding)
    token = current_call.set(control)
    try:
        payload, images = call_with_images(map_session, 'map_layer_query__load_layer', {'purpose': 'offline', 'area': 'Paris'})
    finally:
        current_call.reset(token)
    assert payload['error_code'] == error_code
    assert payload['diagnostics']['stage'] == 'image_delivery'
    assert not images
    assert_previous_map_preserved(map_session)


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
    def fetch(request, timeout):
        attempts.append(timeout)
        if len(attempts) == 1:
            raise TimeoutError('transient')
        return io.BytesIO(b'image')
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


def test_crop_preview_composites_transparent_and_semitransparent_pixels(tmp_path):
    original = tmp_path / 'overlay.png'
    picture = Image.new('RGBA', (64, 32), (255, 0, 0, 0))
    picture.paste((0, 0, 255, 128), (32, 0, 64, 32))
    picture.save(original)
    session = McpSession(workspace_dir=tmp_path / 'runtime', initial_images=[original],
                         allowed_file_roots=[tmp_path])
    payload, images = call_with_images(session, 'image_edit__crop', {
        'purpose': 'check alpha delivery', 'image': 'input_0001', 'region': [0, 0, 64, 32], 'output_format': 'png',
    })
    assert payload['ok'] and len(images) == 1
    with Image.open(io.BytesIO(base64.b64decode(images[0].data))) as preview:
        assert preview.getpixel((12, 16)) == (128, 128, 128)
        assert preview.getpixel((52, 16)) == pytest.approx((64, 64, 192), abs=2)


def test_preview_resizes_color_keyed_png_without_exposing_key_color(tmp_path):
    from tool.mcp.media import local_image_content
    session = McpSession(workspace_dir=tmp_path / 'runtime')
    previews = []
    for i, key in enumerate([(255, 0, 0), (0, 0, 255)], start=1):
        image = Image.new('RGB', (3200, 16), 'white')
        for x in range(0, image.width, 2):
            image.paste(key, (x, 0, x + 1, image.height))
        path = session.workspace_dir / f'color-key-{i}.png'
        image.save(path, transparency=key)
        image_id = f'img_{i}'
        session.ctx.image_store.register(path, image_id=image_id)
        payload = {'ok': True, 'result': {'image_id': image_id}}
        [preview] = local_image_content(session, 'image_edit__crop', payload)
        previews.append(preview.data)
    assert previews[0] == previews[1]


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


@pytest.fixture
def satellite_session(tmp_path):
    fixture = runpy.run_path(str(ROOT / 'tests/test_satellite_imagery_compare.py'))
    session = McpSession(workspace_dir=tmp_path / 'runtime')
    session.ctx.extras['satellite_imagery_query_provider'] = fixture['FakeSatelliteProvider']()
    return session


@pytest.mark.parametrize('operation', ['retrieve', 'change_time'])
def test_satellite_query_delivers_pixels_without_revealing_alpha_mask(satellite_session, operation):
    preview = Image.new('RGBA', (32, 16), (0, 0, 255, 0))
    preview.paste((0, 255, 0, 255), (0, 0, 16, 16))
    data = io.BytesIO()
    preview.save(data, format='PNG')
    satellite_session.ctx.extras['satellite_imagery_query_provider'].png = data.getvalue()
    payload, images = call_with_images(satellite_session, f'satellite_imagery_query__{operation}', {
        'purpose': 'offline satellite query', 'area': SATELLITE_AREA, 'time_range': '2024',
    })
    assert payload['ok'], payload
    assert payload['result']['captured_at'] == '2024-06-12'
    assert payload['artifacts']['model_image_ids'] == [payload['result']['image_id']]
    assert payload['artifacts']['model_image_count'] == len(images) == 1
    with Image.open(io.BytesIO(base64.b64decode(images[0].data))) as image:
        assert image.getpixel((4, 8))[1] > 240
        assert image.getpixel((28, 8)) == (128, 128, 128)


def test_satellite_zero_valid_pixels_preserves_scene_but_delivers_no_image(satellite_session):
    preview = Image.new('RGBA', (12, 12), (20, 80, 30, 0))
    data = io.BytesIO()
    preview.save(data, format='PNG')
    satellite_session.ctx.extras['satellite_imagery_query_provider'].png = data.getvalue()
    payload, images = call_with_images(satellite_session, 'satellite_imagery_query__retrieve', {
        'purpose': 'check visible satellite evidence', 'area': SATELLITE_AREA, 'time_range': '2024',
    })
    result = payload['result']
    assert payload['ok'] and result['coverage'] and result['scene_id']
    assert result['preview_usable'] is False and result['preview_status'] == 'no_valid_pixels'
    assert images == [] and 'image_id' not in result


def test_satellite_compare_time_delivers_diff_then_matching_overlay(satellite_session):
    provider = satellite_session.ctx.extras['satellite_imagery_query_provider']
    additional = provider.scenes[0].copy()
    additional['id'] = 'S2_2022'
    additional['properties'] = {**additional['properties'], 'datetime': '2022-06-08T02:40:00Z'}
    provider.scenes.append(additional)
    payload, images = call_with_images(satellite_session, 'satellite_imagery_compare__compare_time', {
        'purpose': 'offline satellite comparison', 'area': SATELLITE_AREA, 'times': ['2018', '2022', '2024'],
    })
    assert payload['ok'], payload
    result = payload['result']
    assert [row['captured_at'] for row in result['sources']] == ['2018-06-08', '2022-06-08', '2024-06-12']
    assert len(result['pairs']) == 2
    pair = result['pairs'][0]
    assert [row['image_id'] for row in result['sources'][:2]] == [pair['image_a'], pair['image_b']]
    assert payload['artifacts']['model_image_count'] == len(images) == 2
    assert payload['artifacts']['model_image_ids'] == [pair['diff_image_id'], pair['overlay_image_id']]
    assert all(image.type == 'image' and image.data not in json.dumps(payload) for image in images)


def test_satellite_compare_candidates_delivers_ranked_previews(satellite_session):
    payload, images = call_with_images(satellite_session, 'satellite_imagery_compare__compare_candidates', {
        'purpose': 'offline satellite candidates', 'template': 'river',
        'candidates': [SATELLITE_AREA, {'bbox': [10.0, 50.0, 10.2, 50.2]}],
    })
    assert payload['ok'], payload
    assert payload['artifacts']['model_image_count'] == len(images) == 2
    assert payload['artifacts']['model_image_ids'] == [row['image_id'] for row in payload['result']['ranked']]


@pytest.mark.parametrize(('name', 'result'), [
    ('satellite_imagery_query__retrieve', {'coverage': False}),
    ('satellite_imagery_compare__compare_time', {'pairs': [{'reason': 'no_common_valid_pixels'}]}),
])
def test_satellite_success_without_a_generated_image_is_preserved(satellite_session, monkeypatch, name, result):
    body = {'ok': True, 'result': result, 'artifacts': {}}
    monkeypatch.setattr(McpSession, 'call', lambda *_: body)
    assert call_with_images(satellite_session, name, {}) == (body, [])


def test_satellite_reports_failure_if_an_expected_image_is_outside_workspace(satellite_session, tmp_path, monkeypatch):
    outside = tmp_path / 'outside.png'
    inside = satellite_session.workspace_dir / 'inside.png'
    for path in (outside, inside):
        Image.new('RGB', (8, 8)).save(path)
    store = satellite_session.ctx.image_store
    outside_id = store.register(outside)
    inside_id = store.register(inside)
    body = {'ok': True, 'result': {'pairs': [{'diff_image_id': outside_id, 'overlay_image_id': inside_id}]}}
    monkeypatch.setattr(McpSession, 'call', lambda *_: body)
    payload, images = call_with_images(satellite_session, 'satellite_imagery_compare__compare_time', {})
    assert payload['ok'] is False
    assert payload['error_code'] == 'image_delivery_failed'
    assert payload['diagnostics']['stage'] == 'image_delivery'
    assert images == []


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
