# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Streaming NeMo tarred reading keeps byte offsets per shard, not decoded manifest rows."""
import io
import json
import tarfile

import numpy as np
import pytest
import soundfile as sf
from cytoolz import groupby
from lhotse.lazy import LazyJsonlIterator

from nemo.collections.common.data.lhotse import nemo_adapters
from nemo.collections.common.data.lhotse.nemo_adapters import LazyNeMoTarredIterator, _ManifestOffsetIndex
from nemo.collections.common.data.lhotse.nemo_tar_routing import nemo_tar_audio_member_name


def _wav(seconds: float, value: float) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, np.full(int(seconds * 16000), value, dtype=np.float32), 16000, format="WAV")
    return buffer.getvalue()


def _write_shard(directory, shard_id: int, members: list[str], rows: list[dict]) -> None:
    with tarfile.open(directory / f"audio_{shard_id}.tar", "w") as archive:
        for index, name in enumerate(members):
            data = _wav(1.0, 0.01 * (index + 1))
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    with open(directory / f"manifest_{shard_id}.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(dict(row, shard_id=shard_id), ensure_ascii=False) + "\n")


def _rows(prefix: str) -> list[dict]:
    """Rows deliberately out of tar order, with two offset rows for one member, a skipped row and a fat payload."""
    return [
        dict(audio_filepath=f"{prefix}c.wav", duration=1.0, text=f"{prefix} c", payload="x" * 3000),
        dict(audio_filepath=f"{prefix}b-sub1.wav", offset=0.5, duration=0.5, text=f"{prefix} b second"),
        dict(audio_filepath=f"{prefix}a.wav", duration=1.0, text=f"{prefix} a ŝ"),
        dict(audio_filepath=f"{prefix}b-sub0.wav", offset=0.0, duration=0.5, text=f"{prefix} b first"),
        dict(audio_filepath=f"{prefix}d.wav", duration=1.0, text=f"{prefix} d", _skipme=True),
    ]


@pytest.fixture
def sharded(tmp_path):
    for shard_id in (0, 1):
        prefix = f"s{shard_id}_"
        _write_shard(tmp_path, shard_id, [f"{prefix}{m}.wav" for m in "abcd"], _rows(prefix))
    return str(tmp_path / "manifest__OP_0..1_CL_.jsonl"), str(tmp_path / "audio__OP_0..1_CL_.tar")


@pytest.fixture
def single(tmp_path):
    _write_shard(tmp_path, 0, [f"s0_{m}.wav" for m in "abcd"], _rows("s0_"))
    return str(tmp_path / "manifest_0.jsonl"), str(tmp_path / "audio_0.tar")


def _summary(cuts) -> list[tuple]:
    return [
        (
            c.id,
            c.supervisions[0].text,
            round(c.start, 3),
            round(c.duration, 3),
            json.dumps(c.custom, sort_keys=True, default=str),
            c.load_audio().shape,
        )
        for c in cuts
    ]


def _grouped_reference(monkeypatch, iterator) -> list[tuple]:
    """The pre-index behaviour: every shard's decoded rows grouped in memory."""

    def grouped(self, sid, manifest_path):
        return groupby(lambda d: nemo_tar_audio_member_name(d["audio_filepath"]), LazyJsonlIterator(manifest_path))

    with monkeypatch.context() as patch:
        patch.setattr(LazyNeMoTarredIterator, "_shard_manifest", grouped)
        return _summary(iterator)


@pytest.mark.unit
@pytest.mark.parametrize("layout", ["sharded", "single"])
def test_offset_index_streaming_matches_grouped_rows(layout, request, monkeypatch):
    manifest_path, tar_path = request.getfixturevalue(layout)
    iterator = LazyNeMoTarredIterator(manifest_path, tar_path, shuffle_shards=True, shard_seed=7)
    expected = _grouped_reference(monkeypatch, iterator)
    iterator.epoch = 0
    opened = []
    original = _ManifestOffsetIndex.__init__

    def spy(self, *args, **kwargs):
        original(self, *args, **kwargs)
        opened.append(self)

    monkeypatch.setattr(_ManifestOffsetIndex, "__init__", spy)
    actual = _summary(iterator)
    assert actual == expected
    assert len(actual) == 4 * (2 if layout == "sharded" else 1)
    texts = [c[1] for c in actual]
    for prefix in {text[:3] for text in texts}:
        assert texts.index(f"{prefix} b first") < texts.index(f"{prefix} b second")
    assert len(opened) == (2 if layout == "sharded" else 1)
    assert all(index._file is None for index in opened)  # every shard's handle was closed


@pytest.mark.unit
def test_single_manifest_single_tar_is_not_grouped_at_construction(single, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("the manifest was grouped in memory")

    monkeypatch.setattr(nemo_adapters, "groupby", fail)
    manifest_path, tar_path = single
    iterator = LazyNeMoTarredIterator(manifest_path, tar_path, shard_seed=0)
    assert set(iterator.shard_id_to_manifest) == {0}
    assert isinstance(iterator.shard_id_to_manifest[0], LazyJsonlIterator)
    assert len(list(iterator)) == 4
    assert len(iterator) == 5


@pytest.mark.unit
def test_offset_index_resolves_hash_collisions_and_missing_names(single, monkeypatch):
    monkeypatch.setattr(nemo_adapters, "_member_hash", lambda name: 0)
    manifest_path, _ = single
    index = _ManifestOffsetIndex(manifest_path, lambda d: nemo_tar_audio_member_name(d["audio_filepath"]))
    try:
        assert [row["text"] for row in index["s0_b.wav"]] == ["s0_ b second", "s0_ b first"]  # file order
        assert index["s0_a.wav"][0]["text"] == "s0_ a ŝ"
        assert "s0_missing.wav" not in index
        with pytest.raises(KeyError):
            index["s0_missing.wav"]
        assert list(index) == ["s0_c.wav", "s0_b.wav", "s0_a.wav", "s0_d.wav"]
        assert len(index) == 1  # all names share one hash here
        assert index._hashes.nbytes + index._offsets.nbytes == 16 * 5
    finally:
        index.close()


@pytest.mark.unit
def test_offset_index_len_and_items_match_groupby(sharded):
    manifest_path = sharded[0].replace("manifest__OP_0..1_CL_", "manifest_1")
    key = lambda d: nemo_tar_audio_member_name(d["audio_filepath"])
    reference = groupby(key, LazyJsonlIterator(manifest_path))
    index = _ManifestOffsetIndex(manifest_path, key)
    try:
        assert len(index) == len(reference) == 4
        assert dict(index.items()) == reference
    finally:
        index.close()


@pytest.mark.unit
def test_missing_manifest_entry_is_skipped_or_raises(tmp_path):
    rows = [dict(audio_filepath="s0_a.wav", duration=1.0, text="a")]
    _write_shard(tmp_path, 0, ["s0_a.wav", "s0_extra.wav"], rows)
    manifest_path, tar_path = str(tmp_path / "manifest_0.jsonl"), str(tmp_path / "audio_0.tar")
    lenient = LazyNeMoTarredIterator(manifest_path, tar_path, shard_seed=0, skip_missing_manifest_entries=True)
    assert [c.supervisions[0].text for c in lenient] == ["a"]
    strict = LazyNeMoTarredIterator(manifest_path, tar_path, shard_seed=0)
    with pytest.raises(RuntimeError, match="Cannot locate JSON entry"):
        list(strict)
