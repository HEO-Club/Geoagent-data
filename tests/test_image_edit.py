"""image_edit 本地 Pillow 执行器测试；禁止真实付费 API。"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image
from PIL.ExifTags import Base

from tool import execute
from tool.contract import RuntimeContext
from tool.runtime import FilesystemImageStore


def _checkerboard(path: Path, width: int = 40, height: int = 24) -> Path:
    image = Image.new("RGB", (width, height))
    pixels = image.load()
    assert pixels is not None
    for x in range(width):
        for y in range(height):
            pixels[x, y] = (255, 255, 255) if (x + y) % 2 == 0 else (0, 0, 0)
    image.save(path)
    return path


def _gradient(path: Path, width: int = 40, height: int = 24) -> Path:
    image = Image.new("RGB", (width, height))
    pixels = image.load()
    assert pixels is not None
    for x in range(width):
        for y in range(height):
            pixels[x, y] = (x * 6, y * 10, 80)
    image.save(path)
    return path


def test_crop_pixel_box_and_padding(tmp_path: Path) -> None:
    source = _gradient(tmp_path / "src.png")
    observation = execute(
        "image_edit",
        "crop",
        purpose="裁出标志",
        inputs={"image": str(source), "region": [10, 4, 20, 14], "padding": 2},
        ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "out")}),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["width"] == 14
    assert observation.result["height"] == 14
    assert observation.result["applied"]["region"] == [8, 2, 22, 16]
    assert observation.result["applied"]["padding"] == 2
    assert observation.result["detail_invented"] is False
    cropped = Image.open(observation.artifacts["image_path"])
    assert cropped.size == (14, 14)


def test_crop_normalized_box(tmp_path: Path) -> None:
    source = _gradient(tmp_path / "src.png", width=100, height=80)
    observation = execute(
        "image_edit",
        "crop",
        purpose="归一化框",
        inputs={"image": str(source), "region": [0.1, 0.25, 0.5, 0.75]},
        ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "out")}),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["applied"]["region"] == [10, 20, 50, 60]
    assert observation.result["width"] == 40
    assert observation.result["height"] == 40


@pytest.mark.parametrize(("operation", "inputs", "expected_size"), [
    ("crop", {"region": [0, 12, 12, 24]}, (12, 12)),
    ("zoom", {"region": [0, 12, 12, 24], "scale": 2}, (24, 24)),
    ("enhance", {}, (12, 24)),
])
def test_edit_uses_displayed_orientation(tmp_path, operation, inputs, expected_size):
    # Orientation 6 displays the stored right half as the bottom half.
    image = Image.new("RGB", (24, 12), "red")
    image.paste("blue", (12, 0, 24, 12))
    exif = image.getexif()
    exif[Base.Orientation] = 6
    source = tmp_path / "rotated.jpg"
    image.save(source, exif=exif)

    obs = execute("image_edit", operation, purpose="检查显示方向",
                  inputs={"image": str(source), **inputs},
                  ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "out")}))

    assert obs.ok, obs.error
    assert (obs.result["width"], obs.result["height"]) == expected_size
    with Image.open(obs.artifacts["image_path"]) as derived:
        assert derived.size == expected_size
        assert derived.getexif().get(Base.Orientation, 1) == 1
        red, _, blue = derived.getpixel((derived.width // 2, 3 * derived.height // 4))
        assert blue > 220 and red < 30


def test_remote_image_link_returns_local_input_guidance():
    url = "HTTPS://pictures.example/private-photo.jpg?signature=test-signature"
    obs = execute("image_edit", "crop", purpose="检查图片来源",
                  inputs={"image": url, "region": [0, 0, 10, 10]})

    assert not obs.ok and obs.error_code == "unsupported_image_reference"
    assert "$current_image" in obs.error and "图片 ID" in obs.error
    assert "pictures.example" not in obs.error and "test-signature" not in obs.error


@pytest.mark.parametrize(("operation", "fmt"), [("crop", "jpeg"), ("zoom", "webp")])
def test_encoded_artifact_matches_requested_output_format(tmp_path, operation, fmt):
    source = _gradient(tmp_path / "source.png")
    ctx = RuntimeContext(extras={"artifact_dir": str(tmp_path / "out")})
    args = {"image": str(source), "region": [0, 0, 10, 10], "output_format": fmt}
    obs = execute("image_edit", operation, purpose="按指定格式保存", inputs=args, ctx=ctx)
    assert obs.ok and obs.result["applied"]["output_format"] == fmt
    with Image.open(obs.artifacts["image_path"]) as image:
        assert image.format == fmt.upper()
    args["output_format"] = "unsupported"
    invalid = execute("image_edit", operation, purpose="检查格式错误", inputs=args, ctx=ctx)
    assert not invalid.ok and invalid.error_code == "invalid_output_format"


@pytest.mark.parametrize("mode", ["RGBA", "RGB"])
def test_crop_jpeg_hides_source_values_under_transparency(tmp_path, mode):
    image = Image.new(mode, (32, 16), "white")
    if mode == "RGBA":
        image.paste((255, 0, 0, 0), (0, 0, 16, 16))
    else:
        image.paste((255, 0, 0), (0, 0, 16, 16))
        image.info["transparency"] = (255, 0, 0)
    source = tmp_path / "transparent.png"
    image.save(source)
    obs = execute("image_edit", "crop", purpose="核对 JPEG 颜色",
                  inputs={"image": str(source), "region": [0, 0, 32, 16], "output_format": "jpeg"},
                  ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "out")}))
    assert obs.ok, obs.error
    with Image.open(obs.artifacts["image_path"]) as derived:
        assert derived.getpixel((8, 8)) == pytest.approx((128, 128, 128), abs=2)
        assert derived.getpixel((24, 8)) == pytest.approx((255, 255, 255), abs=2)


def test_crop_cmyk_scan_as_default_png(tmp_path):
    source = tmp_path / "scan.jpg"
    Image.new("CMYK", (32, 16), (0, 255, 255, 0)).save(source)
    obs = execute("image_edit", "crop", purpose="裁剪扫描图",
                  inputs={"image": str(source), "region": [0, 0, 16, 16]},
                  ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "out")}))
    assert obs.ok, obs.error
    with Image.open(obs.artifacts["image_path"]) as derived:
        assert (derived.format, derived.mode, derived.size) == ("PNG", "RGB", (16, 16))
        assert derived.getpixel((8, 8)) == (255, 0, 0)


def test_dimming_high_depth_grayscale_uses_the_full_sample_range(tmp_path):
    path = tmp_path / "16bit.png"
    Image.new("I;16", (32, 16), 32896).save(path)
    result = execute("image_edit", "enhance", purpose="降低亮度",
                     inputs={"image": str(path), "adjustments": {"brightness": -0.5}},
                     ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "out")}))
    assert result.ok
    with Image.open(result.artifacts["image_path"]) as derived:
        assert derived.getpixel((8, 8)) == 64
    unchanged = execute("image_edit", "enhance", purpose="保留源位深",
                        inputs={"image": str(path), "adjustments": {"brightness": 0}},
                        ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "out")}))
    assert unchanged.ok
    with Image.open(unchanged.artifacts["image_path"]) as derived:
        assert derived.getpixel((8, 8)) == 32896


@pytest.mark.parametrize("output_format", ["png", "jpeg"])
def test_dimming_cmyk_photo_darkens_visible_rgb(tmp_path, output_format):
    source = tmp_path / "print.jpg"
    Image.new("CMYK", (32, 16), (0, 255, 255, 0)).save(source)
    obs = execute("image_edit", "enhance", purpose="降低扫描图亮度",
                  inputs={"image": str(source), "adjustments": {"brightness": -0.5},
                          "output_format": output_format},
                  ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "out")}))
    assert obs.ok, obs.error
    with Image.open(obs.artifacts["image_path"]) as derived:
        assert derived.convert("RGB").getpixel((8, 8)) == pytest.approx((127, 0, 0), abs=2)


def test_edit_reports_output_write_error(tmp_path, monkeypatch):
    source = _gradient(tmp_path / "src.png")

    def disk_full(*args, **kwargs):
        raise OSError("cannot write file /private-path")

    monkeypatch.setattr("tool.image_edit._transform.put_image", disk_full)
    obs = execute("image_edit", "enhance", purpose="检查交图", inputs={"image": str(source)})
    assert not obs.ok and obs.result is None
    assert obs.error_code == "image_delivery_failed" and obs.diagnostics["stage"] == "image_delivery"
    assert "/private-path" not in obs.error


def test_region_coordinate_space_removes_zero_one_ambiguity(tmp_path: Path) -> None:
    source = _gradient(tmp_path / "src.png", width=100, height=80)
    pixel = execute(
        "image_edit",
        "crop",
        purpose="明确像素框",
        inputs={
            "image": str(source),
            "region": {
                "x1": 0,
                "y1": 0,
                "x2": 1,
                "y2": 1,
                "coordinate_space": "pixels",
            },
        },
        ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "pixel")}),
    )
    normalized = execute(
        "image_edit",
        "crop",
        purpose="明确归一化框",
        inputs={
            "image": str(source),
            "region": {
                "x1": 0,
                "y1": 0,
                "x2": 1,
                "y2": 1,
                "coordinate_space": "normalized",
            },
        },
        ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "normalized")}),
    )
    assert pixel.ok is True and normalized.ok is True
    assert pixel.result is not None and normalized.result is not None
    assert (pixel.result["width"], pixel.result["height"]) == (1, 1)
    assert (normalized.result["width"], normalized.result["height"]) == (100, 80)


def test_zoom_and_output_pixel_limits(tmp_path: Path) -> None:
    source = _gradient(tmp_path / "src.png", width=20, height=20)
    excessive_scale = execute(
        "image_edit",
        "zoom",
        purpose="拒绝过大倍率",
        inputs={"image": str(source), "region": [0, 0, 10, 10], "scale": 17},
    )
    assert excessive_scale.ok is False
    assert excessive_scale.error_code == "invalid_scale"

    excessive_pixels = execute(
        "image_edit",
        "zoom",
        purpose="拒绝过大输出",
        inputs={"image": str(source), "region": [0, 0, 10, 10], "scale": 4},
        ctx=RuntimeContext(
            extras={
                "artifact_dir": str(tmp_path / "out"),
                "max_output_image_pixels": 100,
            }
        ),
    )
    assert excessive_pixels.ok is False
    assert excessive_pixels.error_code == "image_too_large"


def test_runtime_path_allowlist(tmp_path: Path) -> None:
    source = _gradient(tmp_path / "src.png")
    denied = execute(
        "image_edit",
        "crop",
        purpose="目录外文件",
        inputs={"image": str(source), "region": [0, 0, 4, 4]},
        ctx=RuntimeContext(
            allowed_file_roots=[],
            extras={"artifact_dir": str(tmp_path / "denied")},
        ),
    )
    assert denied.ok is False
    assert denied.error_code == "path_not_allowed"

    allowed = execute(
        "image_edit",
        "crop",
        purpose="目录内文件",
        inputs={"image": str(source), "region": [0, 0, 4, 4]},
        ctx=RuntimeContext(
            allowed_file_roots=[tmp_path],
            extras={"artifact_dir": str(tmp_path / "allowed")},
        ),
    )
    assert allowed.ok is True


def test_zoom_uses_lanczos_not_nearest(tmp_path: Path) -> None:
    source = _checkerboard(tmp_path / "src.png")
    observation = execute(
        "image_edit",
        "zoom",
        purpose="放大棋盘",
        inputs={"image": str(source), "region": [0, 0, 10, 10], "scale": 3},
        ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "out")}),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["width"] == 30
    assert observation.result["height"] == 30
    assert observation.result["applied"]["scale"] == 3.0
    assert observation.result["detail_invented"] is False

    cropped = Image.open(source).crop((0, 0, 10, 10))
    nearest = cropped.resize((30, 30), Image.Resampling.NEAREST)
    actual = Image.open(observation.artifacts["image_path"]).convert("RGB")
    assert actual.size == (30, 30)
    assert actual.tobytes() != nearest.tobytes()


def test_zoom_default_scale_is_two(tmp_path: Path) -> None:
    source = _gradient(tmp_path / "src.png")
    observation = execute(
        "image_edit",
        "zoom",
        purpose="默认倍数",
        inputs={"image": str(source), "region": [0, 0, 8, 6]},
        ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "out")}),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["applied"]["scale"] == 2.0
    assert observation.result["width"] == 16
    assert observation.result["height"] == 12


def test_enhance_brightness_is_reproducible(tmp_path: Path) -> None:
    source = _gradient(tmp_path / "src.png")
    ctx = RuntimeContext(extras={"artifact_dir": str(tmp_path / "out")})
    inputs = {
        "image": str(source),
        "adjustments": {"brightness": 0.2, "unknown_key": 1},
    }
    first = execute("image_edit", "enhance", purpose="提亮", inputs=inputs, ctx=ctx)
    second = execute("image_edit", "enhance", purpose="提亮", inputs=inputs, ctx=ctx)
    assert first.ok is True and second.ok is True
    assert first.result is not None
    assert first.result["applied"]["adjustments"]["brightness"] == 0.2
    assert first.result["applied"]["ignored"]["unknown_key"] == 1
    pixels_a = Image.open(first.artifacts["image_path"]).convert("RGB").tobytes()
    pixels_b = Image.open(second.artifacts["image_path"]).convert("RGB").tobytes()
    original = Image.open(source).convert("RGB").tobytes()
    assert pixels_a == pixels_b
    assert pixels_a != original


def test_enhance_region_returns_that_crop(tmp_path: Path) -> None:
    source = _gradient(tmp_path / "src.png")
    observation = execute(
        "image_edit",
        "enhance",
        purpose="局部提亮",
        inputs={
            "image": str(source),
            "region": {"x1": 4, "y1": 4, "x2": 12, "y2": 10},
            "adjustments": {"contrast": 0.3, "shadows": 0.2},
        },
        ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "out")}),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["width"] == 8
    assert observation.result["height"] == 6
    assert observation.result["applied"]["region"] == [4, 4, 12, 10]


def test_current_image_and_store_chain(tmp_path: Path) -> None:
    source = _checkerboard(tmp_path / "src.png")
    store = FilesystemImageStore(tmp_path / "store")
    ctx = RuntimeContext(current_image=str(source), image_store=store)
    cropped = execute(
        "image_edit",
        "crop",
        purpose="先裁",
        inputs={"image": "$current_image", "region": [0, 0, 10, 10]},
        ctx=ctx,
    )
    assert cropped.ok is True
    assert cropped.result is not None
    image_id = cropped.result["image_id"]
    assert image_id == "img_0001"
    zoomed = execute(
        "image_edit",
        "zoom",
        purpose="再放大",
        inputs={"image": image_id, "region": [0, 0, 10, 10], "scale": 2},
        ctx=ctx,
    )
    assert zoomed.ok is True
    assert zoomed.result is not None
    assert zoomed.result["source_image_id"] == image_id
    assert zoomed.result["image_id"] == "img_0002"
    assert zoomed.result["width"] == 20
    assert zoomed.result["height"] == 20
    assert Path(zoomed.artifacts["image_path"]).is_file()


def test_current_image_uses_the_only_registered_image(tmp_path: Path) -> None:
    source = _checkerboard(tmp_path / "src.png")
    store = FilesystemImageStore(tmp_path / "store")
    image_id = store.register(source, image_id="input_0001")
    ctx = RuntimeContext(current_images=[image_id], image_store=store)
    observation = execute(
        "image_edit",
        "crop",
        purpose="裁唯一当前图",
        inputs={"image": "$current_image", "region": [0, 0, 10, 8]},
        ctx=ctx,
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["width"] == 10


def test_crop_rejects_a_picture_description(tmp_path: Path) -> None:
    source = _checkerboard(tmp_path / "src.png")
    observation = execute(
        "image_edit",
        "crop",
        purpose="按文字描述裁剪",
        inputs={"image": str(source), "region": "画面左侧的招牌"},
        ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "out")}),
    )
    assert observation.ok is False
    assert observation.error_code == "unresolved_region"
    assert observation.error is not None
    assert "像素框" in observation.error


def test_named_region_without_mapping_is_unresolved(tmp_path: Path) -> None:
    source = _gradient(tmp_path / "src.png")
    observation = execute(
        "image_edit",
        "crop",
        purpose="命名区域",
        inputs={"image": str(source), "region": "bridge_tower_top"},
        ctx=RuntimeContext(extras={"artifact_dir": str(tmp_path / "out")}),
    )
    assert observation.ok is False
    assert observation.error_code == "unresolved_region"


def test_named_region_with_mapping(tmp_path: Path) -> None:
    source = _gradient(tmp_path / "src.png")
    observation = execute(
        "image_edit",
        "crop",
        purpose="映射区域",
        inputs={"image": str(source), "region": "bridge_tower_top"},
        ctx=RuntimeContext(
            extras={
                "artifact_dir": str(tmp_path / "out"),
                "named_regions": {"bridge_tower_top": [2, 2, 8, 6]},
            }
        ),
    )
    assert observation.ok is True
    assert observation.result is not None
    assert observation.result["applied"]["region"] == [2, 2, 8, 6]
    assert observation.result["width"] == 6
    assert observation.result["height"] == 4


def test_missing_image_and_region_are_structured_errors(tmp_path: Path) -> None:
    missing_image = execute(
        "image_edit",
        "crop",
        purpose="缺图",
        inputs={"region": [0, 0, 1, 1]},
    )
    assert missing_image.ok is False
    assert missing_image.error_code == "missing_input"

    source = _gradient(tmp_path / "src.png")
    missing_region = execute(
        "image_edit",
        "zoom",
        purpose="缺区域",
        inputs={"image": str(source)},
    )
    assert missing_region.ok is False
    assert missing_region.error_code == "missing_input"

    missing_file = execute(
        "image_edit",
        "enhance",
        purpose="文件不存在",
        inputs={"image": str(tmp_path / "nope.png")},
    )
    assert missing_file.ok is False
    assert missing_file.error_code == "image_not_found"


def test_invalid_scale_and_adjustments(tmp_path: Path) -> None:
    source = _gradient(tmp_path / "src.png")
    bad_scale = execute(
        "image_edit",
        "zoom",
        purpose="倍数非法",
        inputs={"image": str(source), "region": [0, 0, 4, 4], "scale": 0.5},
    )
    assert bad_scale.ok is False
    assert bad_scale.error_code == "invalid_scale"

    bad_adjustments = execute(
        "image_edit",
        "enhance",
        purpose="参数非法",
        inputs={"image": str(source), "adjustments": "bright"},
    )
    assert bad_adjustments.ok is False
    assert bad_adjustments.error_code == "invalid_adjustments"
