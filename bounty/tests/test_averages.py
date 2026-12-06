"""The average of merged checkpoints, on small weight files written here."""

import json

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from bounty.averages import average_checkpoints, main  # noqa: E402

SHARD = "model-00001-of-00001.safetensors"
# One more than float32 can hold exactly, so a shared tensor that went through the sum would come back changed.
BEYOND_FLOAT32 = 2**40 + 1


def save_checkpoint(directory, shards, config="{}"):
    directory.mkdir(parents=True)
    for name, tensors in shards.items():
        safetensors_torch.save_file(tensors, directory / name, metadata={"format": "pt"})
    (directory / "config.json").write_text(config, encoding="utf-8")
    return directory


def save_runs(root, *weights, config="{}"):
    """One checkpoint for each entry of `weights`, each with the one shard and the tensor `weight`."""
    return [
        save_checkpoint(root / f"run-{index}", {SHARD: {"weight": weight}}, config)
        for index, weight in enumerate(weights)
    ]


def test_each_weight_is_the_mean_summed_in_float32_and_stored_in_its_own_dtype(tmp_path):
    half = [
        torch.tensor(values, dtype=torch.bfloat16) for values in ([1.0, 2.0, 4.0], [2.0, 2.0, 5.0], [3.0, 5.0, 6.0])
    ]
    full = [torch.tensor([value], dtype=torch.float32) for value in (0.1, 0.2, 0.4)]
    sources = [
        save_checkpoint(tmp_path / f"run-{index}", {SHARD: {"half": half[index], "full": full[index]}})
        for index in range(3)
    ]
    summary = average_checkpoints(sources, tmp_path / "out")
    averaged = safetensors_torch.load_file(tmp_path / "out" / SHARD)
    assert averaged["half"].dtype == torch.bfloat16 and averaged["half"].tolist() == [2.0, 3.0, 5.0]
    assert averaged["full"].dtype == torch.float32
    assert torch.equal(averaged["full"], ((full[0] + full[1]) + full[2]) / 3)
    assert summary == {"shards": [SHARD], "tensors": 2, "tensors_that_differ": 2}


def test_a_tensor_every_source_shares_is_kept_as_it_is(tmp_path):
    shared = torch.tensor([BEYOND_FLOAT32, 7])
    sources = [
        save_checkpoint(
            tmp_path / f"run-{index}", {SHARD: {"positions": shared, "weight": torch.tensor([float(index)])}}
        )
        for index in range(2)
    ]
    summary = average_checkpoints(sources, tmp_path / "out")
    averaged = safetensors_torch.load_file(tmp_path / "out" / SHARD)
    assert averaged["positions"].dtype == torch.int64 and averaged["positions"].tolist() == [BEYOND_FLOAT32, 7]
    assert averaged["weight"].tolist() == [0.5]
    assert summary["tensors"] == 2 and summary["tensors_that_differ"] == 1


def test_every_shard_is_averaged_and_the_other_files_come_from_the_first_source(tmp_path):
    second_shard = "model-00002-of-00002.safetensors"
    sources = [
        save_checkpoint(
            tmp_path / name,
            {SHARD: {"a": torch.tensor([value])}, second_shard: {"b": torch.tensor([value * 10])}},
            config=f'{{"from": "{name}"}}',
        )
        for name, value in (("first", 1.0), ("second", 3.0))
    ]
    summary = average_checkpoints(sources, tmp_path / "out")
    assert summary["shards"] == [SHARD, second_shard] and summary["tensors"] == 2
    assert safetensors_torch.load_file(tmp_path / "out" / SHARD)["a"].tolist() == [2.0]
    assert safetensors_torch.load_file(tmp_path / "out" / second_shard)["b"].tolist() == [20.0]
    assert (tmp_path / "out" / "config.json").read_text(encoding="utf-8") == '{"from": "first"}'
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["config.json", SHARD, second_shard]


def test_the_same_sources_in_the_same_order_give_the_same_bytes(tmp_path):
    generator = torch.Generator().manual_seed(0)
    weights = [torch.randn(64, generator=generator).to(torch.bfloat16) for _ in range(4)]
    sources = save_runs(tmp_path, *weights)
    average_checkpoints(sources, tmp_path / "once")
    average_checkpoints(sources, tmp_path / "twice")
    assert (tmp_path / "once" / SHARD).read_bytes() == (tmp_path / "twice" / SHARD).read_bytes()


def test_the_command_writes_the_average_and_prints_what_it_counted(tmp_path, capsys):
    sources = save_runs(tmp_path, torch.tensor([1.0]), torch.tensor([3.0]), torch.tensor([8.0]))
    assert main(["--runs", *(str(source) for source in sources), "--out", str(tmp_path / "out")]) == 0
    assert safetensors_torch.load_file(tmp_path / "out" / SHARD)["weight"].tolist() == [4.0]
    assert json.loads(capsys.readouterr().out) == {
        "runs": [str(source) for source in sources],
        "shards": [SHARD],
        "tensors": 1,
        "tensors_that_differ": 1,
    }


def test_a_single_checkpoint_or_an_output_that_exists_is_refused(tmp_path):
    sources = save_runs(tmp_path, torch.tensor([1.0]), torch.tensor([3.0]))
    with pytest.raises(ValueError, match="at least two"):
        average_checkpoints(sources[:1], tmp_path / "out")
    (tmp_path / "taken").mkdir()
    with pytest.raises(FileExistsError):
        average_checkpoints(sources, tmp_path / "taken")


def test_sources_that_hold_other_shards_or_tensors_are_refused(tmp_path):
    first = save_checkpoint(tmp_path / "first", {SHARD: {"weight": torch.tensor([1.0, 2.0])}})
    renamed_shard = save_checkpoint(tmp_path / "shard", {"other.safetensors": {"weight": torch.tensor([1.0, 2.0])}})
    with pytest.raises(ValueError, match="other weight shards"):
        average_checkpoints([first, renamed_shard], tmp_path / "out-shard")
    renamed_tensor = save_checkpoint(tmp_path / "name", {SHARD: {"bias": torch.tensor([1.0, 2.0])}})
    with pytest.raises(ValueError, match="other tensors"):
        average_checkpoints([first, renamed_tensor], tmp_path / "out-name")
    # A row of two would broadcast against two values and average to something no source holds.
    reshaped = save_checkpoint(tmp_path / "shape", {SHARD: {"weight": torch.tensor([[1.0, 2.0]])}})
    with pytest.raises(ValueError, match="other tensors"):
        average_checkpoints([first, reshaped], tmp_path / "out-shape")
    with pytest.raises(FileNotFoundError, match="no weight shard"):
        average_checkpoints([tmp_path, first], tmp_path / "out-empty")


def test_a_tensor_that_differs_and_is_no_float_is_refused(tmp_path):
    sources = save_runs(tmp_path, torch.tensor([1, 2]), torch.tensor([1, 3]))
    with pytest.raises(ValueError, match="int64"):
        average_checkpoints(sources, tmp_path / "out")
