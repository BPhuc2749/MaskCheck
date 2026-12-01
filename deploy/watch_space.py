"""Wait for a Space build with compact state changes; never changes hardware."""
import argparse
import json
import time
from huggingface_hub import HfApi

parser = argparse.ArgumentParser()
parser.add_argument("--repo", default="BPhuc/maskcheck")
parser.add_argument("--timeout", type=int, default=900)
args = parser.parse_args()
api = HfApi()
deadline = time.monotonic() + args.timeout
previous = None
while time.monotonic() < deadline:
    runtime = api.get_space_runtime(args.repo)
    stage = str(runtime.stage)
    if stage != previous:
        print(json.dumps({"stage": stage, "hardware": runtime.hardware,
                          "requested_hardware": runtime.requested_hardware}, default=str), flush=True)
        previous = stage
    if stage == "RUNNING":
        break
    if stage in {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"}:
        logs = ''.join(api.fetch_space_logs(args.repo, build=stage == "BUILD_ERROR", follow=False))
        print(logs[-6000:], flush=True)
        raise SystemExit(1)
    time.sleep(15)
else:
    raise SystemExit("Space is still starting; check its current runtime before retrying.")
