"""What every Modal job of this project shares: the public Halo image with this package added, the Volume the
jobs write to, and how a job is started so that it outlives the machine that started it."""

import json
import sys

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VOLUME_ROOT = "/mnt/halo"
RUNS_ROOT = f"{VOLUME_ROOT}/bounty"
HALO_ROOT = "/workspace"

volume = modal.Volume.from_name("bounty-runs", create_if_missing=True, version=2)
# Nothing is installed on top of the public image.
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": f"{HALO_ROOT}:/root",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{VOLUME_ROOT}/hf",
            "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets",
            "HALO_DATA_ROOT": VOLUME_ROOT,
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_python_source("bounty")
)


def start_job(app: modal.App, function_name: str, job: dict | None, wait: bool) -> int:
    """Deploys `app` as this checkout has it and starts one of its functions, with `job` as its argument when it
    takes one. The deployment is what lets the call outlive this process. Prints the call ID, then the summary
    when `wait` is set."""
    with modal.enable_output():
        app.deploy()
    function = modal.Function.from_name(app.name, function_name)
    call = function.spawn() if job is None else function.spawn(job)
    sys.stderr.write(f"started {function_name} as call {call.object_id}\n")
    if wait:
        sys.stdout.write(json.dumps(call.get(), indent=2) + "\n")
    return 0


def print_result(call_id: str) -> int:
    """Prints the summary of a job started earlier, waiting for it if it still runs."""
    sys.stdout.write(json.dumps(modal.FunctionCall.from_id(call_id).get(), indent=2) + "\n")
    return 0
