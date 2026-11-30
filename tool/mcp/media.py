"""Bounded model image delivery; ephemeral street views never persist in JSON."""
from __future__ import annotations

import base64
import io
import re
from struct import error as StructError

from tool._call_control import current_call
from tool.runtime.file_io import retry_file_busy
from tool.runtime.image_store import to_display_depth, to_opaque_rgb

_MAX_MODEL_IMAGES = 2
_SATELLITE_QUERIES = {
    'satellite_imagery_query__retrieve', 'satellite_imagery_query__change_time',
}
_SATELLITE_COMPARE_TIME = 'satellite_imagery_compare__compare_time'
_SATELLITE_COMPARE_CANDIDATES = 'satellite_imagery_compare__compare_candidates'
_SATELLITE_IMAGE_OPERATIONS = _SATELLITE_QUERIES | {
    _SATELLITE_COMPARE_TIME, _SATELLITE_COMPARE_CANDIDATES,
}


def _satellite_image_ids(name, result):
    if name in _SATELLITE_QUERIES:
        image_id = result.get('image_id')
        coverage = result.get('coverage')
        if coverage is False or (result.get('preview_status') == 'no_valid_pixels'
                                 and result.get('preview_usable') is False and image_id is None):
            return []
        return [image_id] if image_id or coverage is True else []
    if name == _SATELLITE_COMPARE_TIME:
        rows = result.get('pairs')
        fields = ('diff_image_id', 'overlay_image_id')
    else:
        rows = result.get('ranked')
        fields = ('image_id',)
    if not isinstance(rows, list):
        return []
    return list(dict.fromkeys(
        row[field] for row in rows if isinstance(row, dict)
        for field in fields if isinstance(row.get(field), str) and row[field]
    ))[:_MAX_MODEL_IMAGES]


def _map_image_ids(result) -> list[str] | None:
    layers = result.get('layers') if isinstance(result, dict) else None
    if not isinstance(layers, list) or not layers:
        return None
    ids = []
    for row in layers:
        if not isinstance(row, dict):
            return None
        image_id = row.get('image_id')
        if row.get('representation') == 'image' or image_id is not None:
            if not isinstance(image_id, str) or not image_id:
                return None
            if image_id not in ids:
                ids.append(image_id)
                if len(ids) == _MAX_MODEL_IMAGES:
                    break
    return ids


def local_image_content(session, name, payload):
    from PIL import Image
    from mcp.types import ImageContent
    satellite = name in _SATELLITE_IMAGE_OPERATIONS
    imagery = satellite or name.startswith('image_edit__') or name in {
        'map_layer_query__load_layer', 'streetview_query__capture',
        'web_page_read__open_result', 'video_frame_extract__frame_retrieve'}
    if not imagery or payload.get('ok') is not True:
        return []
    result = payload.get('result')
    if not isinstance(result, dict):
        return []
    ids = _satellite_image_ids(name, result) if satellite else [result.get('image_id')]
    if name == 'web_page_read__open_result':
        ids.append(payload.get('artifacts', {}).get('screenshot'))
    if name == 'video_frame_extract__frame_retrieve':
        ids.extend(row.get('image_id') for row in result.get('frames', []) if isinstance(row, dict))
    if name == 'map_layer_query__load_layer':
        ids = _map_image_ids(result) or []
    blocks = []
    for image_id in dict.fromkeys(i for i in ids if isinstance(i, str) and re.fullmatch(r'img_\d+', i)):
        try:
            image_path = session.ctx.image_store.resolve(image_id).resolve()
            image_path.relative_to(session.workspace_dir.resolve())
            with retry_file_busy(Image.open, image_path) as opened:
                # Resolve PNG color keys before a resize blends the keyed color with adjacent pixels.
                image = to_display_depth(opened)
                if 'transparency' in image.info:
                    image = image.convert('RGBA')
                image.thumbnail((1600, 1600))
                output = io.BytesIO()
                to_opaque_rgb(image).save(output, format='JPEG', quality=90)
            blocks.append(ImageContent(type='image', mime_type='image/jpeg', data=base64.b64encode(output.getvalue()).decode('ascii')))
        except (ValueError, OSError, SyntaxError, StructError, AttributeError, Image.DecompressionBombError):
            continue
        if len(blocks) == _MAX_MODEL_IMAGES:
            break
    return blocks


def _call_with_verified_images(session, name, arguments):
    """Pack required pictures before their handles become successful session results."""
    images = []

    def prepare_images(payload):
        diagnostics = payload.get('diagnostics', {})
        control = current_call.get()
        if control is not None:
            control.progress_diagnostics = {**control.progress_diagnostics, 'stage': 'image_delivery'}
        result = payload['result']
        if name == 'map_layer_query__load_layer':
            expected_ids = _map_image_ids(result)
            failure_message = '地图图层未能交付预期的地图图片'
        elif name == 'video_frame_extract__frame_retrieve':
            frames = result.get('frames') if isinstance(result, dict) else None
            expected_ids = None
            if isinstance(frames, list) and 0 < len(frames) <= _MAX_MODEL_IMAGES:
                ids = [row.get('image_id') if isinstance(row, dict) else None for row in frames]
                if all(isinstance(token, str) and token for token in ids) and len(set(ids)) == len(ids):
                    expected_ids = ids
            failure_message = '视频抽帧未能交付全部请求的帧图像'
        else:
            image_id = result.get('image_id') if isinstance(result, dict) else None
            expected_ids = [image_id] if isinstance(image_id, str) and image_id else None
            failure_message = '图片编辑未能交付可读取的派生图'
        if expected_ids:
            images.extend(local_image_content(session, name, payload))
        if expected_ids is None or len(images) != len(expected_ids):
            payload.update(ok=False, result=None, artifacts={}, session=None,
                           error=failure_message, error_code='image_delivery_failed',
                           diagnostics={**diagnostics, 'stage': 'image_delivery'})
        elif images:
            payload['artifacts'].update(model_image_count=len(images), model_image_ids=expected_ids)

    payload = session.call(name, arguments, before_publish=prepare_images)
    return payload, images if payload.get('ok') else []


def call_with_images(session, name, arguments):
    """Return JSON and actual pixels separately; never cache base64 in a result store."""
    if name == 'video_frame_extract__frame_retrieve':
        key = '_video_frame_delivery_limit'
        previous = session.ctx.extras.get(key)
        session.ctx.extras[key] = _MAX_MODEL_IMAGES
        try:
            return _call_with_verified_images(session, name, arguments)
        finally:
            if previous is None:
                session.ctx.extras.pop(key, None)
            else:
                session.ctx.extras[key] = previous
    if name == 'map_layer_query__load_layer' or name.startswith('image_edit__'):
        return _call_with_verified_images(session, name, arguments)
    captured = []
    key = '_streetview_image_consumer'
    previous = session.ctx.extras.get(key)
    def consume(image_id):
        blocks = local_image_content(session, name, {'ok': True, 'result': {'image_id': image_id}})
        if not blocks:
            raise ValueError('街景截图无法打包为模型图像；没有交付画面')
        captured.extend(blocks)
    if name == 'streetview_query__capture':
        session.ctx.extras[key] = consume
    try:
        payload = session.call(name, arguments)
    finally:
        if name == 'streetview_query__capture':
            if previous is None:
                session.ctx.extras.pop(key, None)
            else:
                session.ctx.extras[key] = previous
    images = (captured or local_image_content(session, name, payload)) if payload.get('ok') else []
    expected_ids = []
    delivery_error = None
    if payload.get('ok') and name == 'streetview_query__capture' and not images:
        delivery_error = '街景截图未交付实际图像'
    if payload.get('ok') and name in _SATELLITE_IMAGE_OPERATIONS and isinstance(payload.get('result'), dict):
        expected_ids = _satellite_image_ids(name, payload['result'])
        if len(images) != len(expected_ids):
            delivery_error = '卫星影像未能交付全部预期的可视图像'
    if delivery_error is not None:
        payload = {
            **payload, 'ok': False, 'error': delivery_error,
            'error_code': 'image_delivery_failed',
            'diagnostics': {**payload.get('diagnostics', {}), 'stage': 'image_delivery'},
        }
        images = []
    if images:
        payload.setdefault('artifacts', {})['model_image_count'] = len(images)
        if expected_ids:
            payload['artifacts']['model_image_ids'] = expected_ids
        if name == 'streetview_query__capture':
            payload['result'].setdefault('assumptions', []).append('街景画面仅通过本次MCP图像块传递，临时文件已清理，不可按派生image_id再次读取')
    return payload, images
