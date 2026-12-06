"""Unit tests for native Snappy Parquet reading, Tekken ByteLevel BPE encoding, and 64-ary BFD packing."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_from_disk
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from trl.data_utils import _pack_bfd

from halo.data.pipeline.native_bpe_pack import load_native_lib, pack_bfd_slabs_fast, pack_bfd_table_fast
from halo.data.pipeline.parquet_snappy import parquet_columns_hint, read_local_parquet_table_fast
from halo.data.pipeline.tekken_bpe import (
    TEKKEN_REGEX,
    encode_tekken_column_to_arrow,
    encode_tekken_column_to_slabs,
)
from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import _save_splits_arrow_ipc

_CORPUS = [
    "Hello, World! 1234567890",
    "Ünïcodé café résumé naïve \u2014 “quotes” and emoji 🚀🔥✨",
    "def compute(x_val: int) -> list[int]:\n\treturn [x_val * 2]\r\n\r\n   trailing   ",
    "<s[INST] overlapping <[INST] special tokens </s> and plain text " * 6,
    "   \n\n\t  ",
    "𐍈 Gothic, 𝐇 bold math, Arabic ١٢٣, CJK 漢字テスト, combining e\u0301!",
    " the and of in to is for with that this on from as are by at or an be have " * 25,
    "supercalifragilisticexpialidocious_identifier_token_check " * 8,
]


def _build_tekken_tokenizer_dir(tmp_path, *, ignore_merges: bool):
    out_dir = tmp_path / f"tekken-{ignore_merges}"
    tok = Tokenizer(models.BPE(ignore_merges=ignore_merges))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(TEKKEN_REGEX), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    specials = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "<pad>", *[f"<SP_{i}>" for i in range(40)]]
    trainer = trainers.BpeTrainer(
        vocab_size=460,
        special_tokens=specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(_CORPUS * 8, trainer)
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
    )
    hf_tok.save_pretrained(out_dir)
    return out_dir, tok


@pytest.mark.parametrize("use_dictionary", [True, False])
@pytest.mark.parametrize("compression", ["snappy", "NONE"])
def test_native_parquet_reader_matches_pyarrow(tmp_path, use_dictionary, compression):
    assert load_native_lib() is not None
    rows = [_CORPUS[i % len(_CORPUS)] for i in range(600)]
    ids = [f"id-{i}" if i % 17 else "" for i in range(600)]
    expected = pa.table({"id": pa.array(ids, type=pa.string()), "text": pa.array(rows, type=pa.string())})
    pq_path = tmp_path / f"sample-{use_dictionary}-{compression}.parquet"
    pq.write_table(expected, pq_path, compression=compression, use_dictionary=use_dictionary, data_page_size=1024)

    actual = read_local_parquet_table_fast(str(pq_path), num_threads=4)
    assert actual.column_names == expected.column_names
    assert actual.to_pydict() == expected.to_pydict()

    with parquet_columns_hint(("text",)):
        pruned = read_local_parquet_table_fast(str(pq_path), num_threads=4)
    assert pruned.column_names == ["text"]
    assert pruned.to_pydict() == {"text": rows}


@pytest.mark.parametrize("ignore_merges", [False, True])
@pytest.mark.parametrize("truncate_max_length", [None, 12])
def test_tekken_encoder_matches_rust_tokenizers_bit_for_bit(tmp_path, ignore_merges, truncate_max_length):
    tok_dir, rust_tok = _build_tekken_tokenizer_dir(tmp_path, ignore_merges=ignore_merges)
    eos_id = rust_tok.token_to_id("</s>")
    raw_docs = ["", *(_CORPUS * 12), None, "", *(_CORPUS[::-1] * 12)]
    col = pa.chunked_array([pa.array(raw_docs, type=pa.string())]).slice(1, len(raw_docs) - 1)

    encoded = encode_tekken_column_to_arrow(
        col,
        str(tok_dir / "tokenizer.json"),
        append_eos=True,
        eos_id=eos_id,
        truncate_max_length=truncate_max_length,
        include_attention_mask=True,
        num_threads=4,
    )
    assert encoded is not None
    table, kept = encoded

    expected_ids = []
    for doc in col.to_pylist():
        if not isinstance(doc, str) or not doc:
            continue
        ids = rust_tok.encode(doc, add_special_tokens=False).ids
        if truncate_max_length is not None and len(ids) > truncate_max_length - 1:
            ids = ids[: truncate_max_length - 1]
        ids = [*ids, eos_id]
        expected_ids.append(ids)

    assert kept == len(expected_ids)
    assert table.column("input_ids").to_pylist() == expected_ids
    assert table.column("attention_mask").to_pylist() == [[1] * len(r) for r in expected_ids]


@pytest.mark.parametrize("overflow_split", [False, True])
def test_fused_slabs_to_bfd_matches_trl_bit_for_bit(tmp_path, overflow_split):
    tok_dir, rust_tok = _build_tekken_tokenizer_dir(tmp_path, ignore_merges=True)
    eos_id = rust_tok.token_to_id("</s>")
    col = pa.chunked_array([pa.array(["", *(_CORPUS * 40)], type=pa.string())])

    arrow_res = encode_tekken_column_to_arrow(
        col,
        str(tok_dir / "tokenizer.json"),
        append_eos=True,
        eos_id=eos_id,
        truncate_max_length=None,
        include_attention_mask=False,
        num_threads=4,
    )
    slab_res = encode_tekken_column_to_slabs(
        col,
        str(tok_dir / "tokenizer.json"),
        append_eos=True,
        eos_id=eos_id,
        truncate_max_length=None,
        num_threads=4,
    )
    assert arrow_res is not None and slab_res is not None
    arrow_tbl, kept_a = arrow_res
    slabs, kept_s = slab_res
    assert kept_a == kept_s

    packed_slabs = pack_bfd_slabs_fast(slabs, 64, batch_rows=100, overflow_split=overflow_split, num_threads=4)
    assert packed_slabs is not None
    mode = "split" if overflow_split else "truncate"
    ref_parts = [
        _pack_bfd(arrow_tbl.slice(start, 100), 64, on_seq_length_overflow=mode)
        for start in range(0, arrow_tbl.num_rows, 100)
    ]
    ref = pa.concat_tables(ref_parts)
    assert packed_slabs.to_pydict() == ref.to_pydict()


@pytest.mark.parametrize("dtype", [pa.int32(), pa.int64()])
@pytest.mark.parametrize("overflow_split", [False, True])
def test_bfd_packer_matches_trl_on_one_and_two_columns(dtype, overflow_split):
    rng = np.random.default_rng(123)
    seq_length = 48
    lengths = rng.choice([0, 1, 7, 15, 24, 33, 48, 49, 110], size=2300)
    ids = [rng.integers(1, 500, size=int(n)).tolist() for n in lengths]
    labels = [[-100 if j < len(r) // 2 else r[j] for j in range(len(r))] for r in ids]
    list_type = pa.list_(dtype)
    table = pa.table({"input_ids": pa.array(ids, type=list_type), "labels": pa.array(labels, type=list_type)})

    packed = pack_bfd_table_fast(table, seq_length, batch_rows=1000, overflow_split=overflow_split, num_threads=4)
    assert packed is not None
    mode = "split" if overflow_split else "truncate"
    ref_parts = [
        _pack_bfd(table.slice(start, 1000), seq_length, on_seq_length_overflow=mode)
        for start in range(0, table.num_rows, 1000)
    ]
    ref = pa.concat_tables(ref_parts)
    assert packed.column_names == ref.column_names
    assert packed.schema.field("input_ids").type == ref.schema.field("input_ids").type
    assert packed.schema.field("labels").type == ref.schema.field("labels").type
    assert packed.to_pydict() == ref.to_pydict()


def test_lazy_local_tokenizer_defers_pretrained_load(tmp_path, monkeypatch):
    tok_dir, _ = _build_tekken_tokenizer_dir(tmp_path, ignore_merges=True)
    calls = []
    real_from_pretrained = AutoTokenizer.from_pretrained

    def _counting_from_pretrained(*args, **kwargs):
        calls.append(args)
        return real_from_pretrained(*args, **kwargs)

    monkeypatch.setattr(prepare_dataset_tool.AutoTokenizer, "from_pretrained", _counting_from_pretrained)
    cfg = PreprocessingConfig(model_name_or_path=str(tok_dir), mode="text")
    tok = prepare_dataset_tool.load_tokenizer(cfg)

    assert calls == []
    assert tok.eos_token == "</s>"
    assert tok.pad_token == "<pad>"
    assert len(tok) > 400
    assert calls == []

    encoded = tok("Hello, World!", add_special_tokens=False)["input_ids"]
    assert len(calls) == 1
    assert len(encoded) > 0


def test_direct_arrow_ipc_save_roundtrips_with_load_from_disk(tmp_path):
    tbl = pa.table(
        {
            "input_ids": pa.array([[1, 2, 3], [4, 5]], type=pa.list_(pa.int32())),
            "seq_lengths": pa.array([[3], [2]], type=pa.list_(pa.int32())),
        }
    )
    ds = Dataset(tbl, fingerprint="deadbeef01234567")
    out_dir = tmp_path / "ipc_out"
    out_dir.mkdir()
    assert _save_splits_arrow_ipc({"train": ds}, str(out_dir)) is True
    loaded = load_from_disk(str(out_dir))
    assert list(loaded.keys()) == ["train"]
    assert loaded["train"].column_names == ["input_ids", "seq_lengths"]
    assert loaded["train"][:] == {"input_ids": [[1, 2, 3], [4, 5]], "seq_lengths": [[3], [2]]}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
