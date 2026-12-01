"""Publish only the reviewed bundle to a public Gradio ZeroGPU Space."""
import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, SpaceHardware

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "deploy" / ".space-build"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="BPhuc/maskcheck")
    parser.add_argument("--update", action="store_true")
    args = parser.parse_args()
    api = HfApi()  # Uses the local HF credential store, never a checked-in token.
    identity = api.whoami()
    if args.repo.split("/", 1)[0] != identity["name"]:
        raise ValueError("The target must belong to the authenticated personal account.")
    manifest = json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8"))
    import hashlib
    for name, expected in manifest.items():
        if hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest() != expected["sha256"]:
            raise ValueError(f"Bundle changed after review: {name}")
    if args.update:
        info = api.space_info(args.repo)
        if info.sdk != "gradio":
            raise ValueError("Refusing to change a Space that does not use Gradio.")
        runtime = api.get_space_runtime(args.repo)
        if (runtime.hardware not in {None, SpaceHardware.ZERO_A10G}
                or runtime.requested_hardware != SpaceHardware.ZERO_A10G):
            raise ValueError("Refusing to publish on non-ZeroGPU hardware.")
    else:
        # Explicitly request the free ZeroGPU flavor. Never fallback to paid hardware.
        api.create_repo(args.repo, repo_type="space", private=False, space_sdk="gradio",
                        space_hardware=SpaceHardware.ZERO_A10G,
                        space_variables=[{"key": "MASKCHECK_HOSTED_GPU", "value": "1"},
                                         {"key": "GRADIO_ANALYTICS_ENABLED", "value": "False"}])
    result = api.upload_folder(repo_id=args.repo, repo_type="space", folder_path=BUNDLE,
                               allow_patterns=[*manifest, "manifest.json"],
                               commit_message="Deploy MaskCheck Gradio demo on free ZeroGPU")
    print(json.dumps({"space_url": f"https://huggingface.co/spaces/{args.repo}",
                      "commit": result.oid, "sdk": "gradio", "hardware": "zero-a10g"}))


if __name__ == "__main__":
    main()
