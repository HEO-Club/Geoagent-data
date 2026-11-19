"""Bounded model image delivery; ephemeral street views never persist in JSON."""
from __future__ import annotations

import base64
import io
import re


def local_image_content(session, name, payload):
    from PIL import Image
    from mcp.types import ImageContent
    imagery = name.startswith('image_edit__') or name in {
        'map_layer_query__load_layer', 'streetview_query__capture', 'satellite_imagery_query__retrieve',
        'web_page_read__open_result', 'video_frame_extract__frame_retrieve'}
    if not imagery or payload.get('ok') is not True:
        return []
    result = payload.get('result')
    if not isinstance(result, dict):
        return []
    output_id = result.get('image_id', '')
    ids = [output_id]
    if name == 'web_page_read__open_result':
        ids.append(payload.get('artifacts', {}).get('screenshot'))
    if name == 'video_frame_extract__frame_retrieve':
        ids.extend(row.get('image_id') for row in result.get('frames', []) if isinstance(row, dict))
    if name == 'map_layer_query__load_layer':
        ids.extend(row.get('image_id') for row in result.get('layers', []) if isinstance(row, dict))
    blocks = []
    for image_id in dict.fromkeys(i for i in ids if isinstance(i, str) and re.fullmatch(r'img_\d+', i)):
        try:
            image_path = session.ctx.image_store.resolve(image_id).resolve()
            image_path.relative_to(session.workspace_dir.resolve())
            with Image.open(image_path) as image:
                image.thumbnail((1600, 1600))
                output = io.BytesIO()
                image.convert('RGB').save(output, format='JPEG', quality=90)
            blocks.append(ImageContent(type='image', mime_type='image/jpeg', data=base64.b64encode(output.getvalue()).decode('ascii')))
        except (ValueError, OSError, AttributeError):
            continue
        if len(blocks) == 2:
            break
    return blocks


def call_with_images(session, name, arguments):
    """Return JSON and actual pixels separately; never cache base64 in a result store."""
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
    if name == 'streetview_query__capture' and payload.get('ok') and not images:
        payload = {**payload, 'ok': False, 'error': '街景截图未交付实际图像', 'error_code': 'image_delivery_failed'}
    if images:
        payload.setdefault('artifacts', {})['model_image_count'] = len(images)
        if name == 'streetview_query__capture':
            payload['result'].setdefault('assumptions', []).append('街景画面仅通过本次MCP图像块传递，临时文件已清理，不可按派生image_id再次读取')
    return payload, images
