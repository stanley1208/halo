"""The plain average of the merged checkpoints that several runs of one recipe wrote, as a checkpoint of its own.
`python -m bounty.averages --runs <merged checkpoint>... --out <directory>` writes it."""

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

SHARD_SUFFIX = ".safetensors"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m bounty.averages", description=__doc__)
    parser.add_argument(
        "--runs", nargs="+", type=Path, required=True, help="merged checkpoints of the runs, summed in this order"
    )
    parser.add_argument("--out", type=Path, required=True, help="directory for the average; it must not exist")
    return parser


def average_checkpoints(sources: Sequence[Path], out: Path) -> dict:
    """Writes to `out` a checkpoint whose weights are the mean over the checkpoint directories `sources`. Each
    tensor is summed in float32 in the order of `sources` and stored in its own dtype, so the same sources in
    the same order give the same files. A tensor that every source holds bit for bit alike is kept as it is,
    and every file that is no weight shard comes from the first source. Raises when there are fewer than two
    sources, when `out` exists, when a source holds other shards or tensors than the first, or when a tensor
    that differs between the sources is not floating point. Returns the shard names, the number of tensors and
    how many of them differ between the sources."""
    if len(sources) < 2:
        raise ValueError("an average needs at least two checkpoints")
    shards = sorted(path.name for path in sources[0].glob(f"*{SHARD_SUFFIX}"))
    if not shards:
        raise FileNotFoundError(f"no weight shard in {sources[0]}")
    for source in sources[1:]:
        if sorted(path.name for path in source.glob(f"*{SHARD_SUFFIX}")) != shards:
            raise ValueError(f"{source} holds other weight shards than {sources[0]}")
    out.mkdir(parents=True)
    for path in sources[0].iterdir():
        if path.is_file() and path.suffix != SHARD_SUFFIX:
            shutil.copy2(path, out / path.name)
    total, changed = 0, 0
    for shard in shards:
        first = load_file(sources[0] / shard)
        shapes = {name: tensor.shape for name, tensor in first.items()}
        sums = {name: tensor.to(torch.float32).clone() for name, tensor in first.items()}
        differs = dict.fromkeys(first, False)
        for source in sources[1:]:
            other = load_file(source / shard)
            # A tensor of another shape could broadcast into the sum without an error.
            if {name: tensor.shape for name, tensor in other.items()} != shapes:
                raise ValueError(f"{source / shard} holds other tensors than {sources[0] / shard}")
            for name, tensor in other.items():
                differs[name] = differs[name] or not torch.equal(tensor, first[name])
                sums[name] += tensor.to(torch.float32)
        averaged = {}
        for name, tensor in first.items():
            if differs[name] and not tensor.is_floating_point():
                raise ValueError(f"{name} in {shard} differs between the checkpoints and is {tensor.dtype}")
            averaged[name] = (sums[name] / len(sources)).to(tensor.dtype) if differs[name] else tensor
        save_file(averaged, out / shard, metadata={"format": "pt"})
        total += len(first)
        changed += sum(differs.values())
    return {"shards": shards, "tensors": total, "tensors_that_differ": changed}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    counted = average_checkpoints(args.runs, args.out)
    sys.stdout.write(json.dumps({"runs": [str(run) for run in args.runs], **counted}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
