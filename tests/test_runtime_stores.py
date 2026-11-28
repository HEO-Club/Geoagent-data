"""持久化 ResultStore 与 ImageStore 的恢复测试。"""

from __future__ import annotations

import errno
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import Image

from tool.runtime import FilesystemImageStore, FilesystemResultStore
from tool.runtime.file_io import retry_file_busy


def test_filesystem_result_store_persists_and_reopens(tmp_path: Path) -> None:
    root = tmp_path / "results"
    first = FilesystemResultStore(root)
    result_id = first.put("osm", {"elements": [{"id": 1}]})
    assert result_id.startswith("osm_")
    assert first.get(result_id) == {"elements": [{"id": 1}]}

    reopened = FilesystemResultStore(root)
    assert reopened.get(result_id) == {"elements": [{"id": 1}]}
    assert reopened.list_ids() == [result_id]
    record = reopened.get_record(result_id)
    assert record["schema_version"] == "tool_result_v1"
    assert record["namespace"] == "osm"
    assert len(record["payload_sha256"]) == 64

    fallback_id = reopened.put("中文 namespace", {"ok": True})
    assert fallback_id.startswith("namespace_")
    assert reopened.get(fallback_id) == {"ok": True}


def test_filesystem_result_store_rejects_traversal_and_corruption(tmp_path: Path) -> None:
    store = FilesystemResultStore(tmp_path / "results")
    with pytest.raises(KeyError):
        store.get("../outside")

    corrupt_id = "osm_0123456789abcdef"
    (store.root / f"{corrupt_id}.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match="损坏"):
        store.get(corrupt_id)

    with pytest.raises(ValueError, match="凭证"):
        store.put("unsafe", {"api_key": "secret-value"})
    assert not any(path.name.startswith("unsafe_") for path in store.root.glob("*.json"))


def test_filesystem_result_store_detects_payload_tampering(tmp_path: Path) -> None:
    store = FilesystemResultStore(tmp_path / "results")
    result_id = store.put("osm", {"count": 1})
    path = store.root / f"{result_id}.json"
    envelope = json.loads(path.read_text(encoding="utf-8"))
    envelope["payload"]["count"] = 999
    path.write_text(json.dumps(envelope), encoding="utf-8")
    with pytest.raises(ValueError, match="哈希不匹配"):
        store.get(result_id)


def test_filesystem_result_store_concurrent_ids_are_unique(tmp_path: Path) -> None:
    store = FilesystemResultStore(tmp_path / "results")
    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(lambda index: store.put("geo", {"index": index}), range(32)))
    assert len(ids) == len(set(ids)) == 32
    assert len(store.list_ids()) == 32


def test_result_read_recovers_from_temporary_lock(tmp_path, monkeypatch):
    store = FilesystemResultStore(tmp_path)
    ref = store.put("sample", {"value": 42})
    read_text = Path.read_text
    calls = []
    def busy_once(path, *args, **kwargs):
        calls.append(path)
        if len(calls) == 1:
            raise OSError(errno.EAGAIN, "simulated busy input")
        return read_text(path, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", busy_once)
    assert store.get(ref) == {"value": 42}
    assert calls == [tmp_path / f"{ref}.json"] * 2


def test_filesystem_image_store_restores_derived_ids(tmp_path: Path) -> None:
    root = tmp_path / "images"
    image = Image.new("RGB", (4, 4), (1, 2, 3))
    first = FilesystemImageStore(root)
    first_id = first.put(image, source_id="source", suffix="png")
    assert first_id == "img_0001"

    reopened = FilesystemImageStore(root)
    assert reopened.resolve(first_id).is_file()
    second_id = reopened.put(image, source_id=first_id, suffix="png")
    assert second_id == "img_0002"


@pytest.mark.parametrize("kind,expected", [("win32", 2), ("win33", 2), ("busy", 2),
                                          ("again", 2), ("permission", 1), ("missing", 1)])
def test_only_file_contention_is_retried_at_most_once(monkeypatch, kind, expected):
    from tool.runtime import file_io
    monkeypatch.setattr(file_io, "_RETRY_DELAY_SEC", 0)
    error = OSError({"busy": errno.EBUSY, "again": errno.EAGAIN, "missing": errno.ENOENT}.get(kind, errno.EACCES),
                    "test file operation")
    if kind.startswith("win"):
        error.winerror = int(kind[3:])
    calls = []
    def failed():
        calls.append(1)
        raise error
    with pytest.raises(OSError) as raised:
        retry_file_busy(failed)
    assert raised.value is error and len(calls) == expected


def test_image_publish_retries_rename_with_only_one_image_encoding(tmp_path, monkeypatch):
    image = Image.new("RGB", (8, 6), color="blue")
    store = FilesystemImageStore(tmp_path)
    replace = os.replace
    save = image.save
    renames, writes = [], []
    def busy_once(src, dest):
        renames.append((src, dest))
        if len(renames) == 1:
            raise OSError(errno.EBUSY, "simulated busy destination")
        return replace(src, dest)
    def counted_save(*args, **kwargs):
        writes.append(1)
        return save(*args, **kwargs)
    monkeypatch.setattr(os, "replace", busy_once)
    monkeypatch.setattr(image, "save", counted_save)
    ref = store.put(image, source_id="fixture", suffix="png")
    assert len(renames) == 2 and renames[0] == renames[1] and writes == [1]
    assert list(tmp_path.iterdir()) == [store.resolve(ref)]
    with Image.open(store.resolve(ref)) as pixels:
        assert pixels.getpixel((0, 0)) == (0, 0, 255)


@pytest.mark.parametrize("stop", ["cancel", "deadline"])
def test_cancelled_file_retry_does_not_attempt_again(stop):
    from tool._call_control import CallControl, current_call
    control = CallControl()
    calls = []
    def failed():
        calls.append(1)
        if stop == "cancel":
            control.cancelled.set()
        else:
            control.deadline = 0
        raise OSError(errno.EBUSY, "simulated contention")
    token = current_call.set(control)
    try:
        with pytest.raises(InterruptedError if stop == "cancel" else TimeoutError):
            retry_file_busy(failed)
    finally:
        current_call.reset(token)
    assert calls == [1]


def test_filesystem_image_store_delete_removes_file(tmp_path: Path) -> None:
    root = tmp_path / "images"
    image = Image.new("RGB", (4, 4), (1, 2, 3))
    store = FilesystemImageStore(root)
    image_id = store.put(image, source_id="source", suffix="jpeg")
    path = store.resolve(image_id)
    assert path.is_file()
    store.delete(image_id)
    assert path.is_file() is False
    try:
        store.resolve(image_id)
    except FileNotFoundError:
        return
    raise AssertionError("deleted image id should not resolve")
