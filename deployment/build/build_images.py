"""Build ChurnGuard Docker images from the submitted source files."""

from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile

BUILD_DIR = Path(__file__).resolve().parent
ROOT = BUILD_DIR.parents[1]
MANIFEST = BUILD_DIR / "build_manifest.json"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):

    if not path.resolve().is_relative_to(ROOT):
        raise ValueError("Resource outside project directory")

    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(path)

    if sha256(path) != expected:
        raise ValueError(f"Integrity mismatch: {path.relative_to(ROOT)}")


def prepare_context(service, config, context):

    context.mkdir(parents=True, exist_ok=True)

    dockerfile = BUILD_DIR / config["dockerfile"]
    requirements = ROOT / config["requirements"]

    verify(dockerfile, config["dockerfile_sha256"])
    verify(requirements, config["requirements_sha256"])

    shutil.copyfile(dockerfile, context / "Dockerfile")
    shutil.copyfile(requirements, context / "requirements.txt")

    app = context / "app"
    app.mkdir()

    for entry in config["resources"]:

        relative = Path(entry["path"])

        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid resource path: {relative}")

        if any(
            part.startswith(".env")
            or part in {".git", ".venv", "__pycache__"}
            for part in relative.parts
        ):
            raise ValueError(f"Excluded resource: {relative}")

        source = ROOT / relative
        destination = app / relative

        verify(source, entry["sha256"])

        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

        if sha256(destination) != entry["sha256"]:
            raise ValueError(f"Copy verification failed: {relative}")

    print(f"{service.upper()} resources: {len(config['resources'])}")
    print(f"{service.upper()} Dockerfile: VERIFIED")
    print(f"{service.upper()} requirements: VERIFIED")
    print(f"{service.upper()} build context: READY")


def main():

    parser = argparse.ArgumentParser(
        description="Verify or build ChurnGuard Docker images."
    )

    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Validate resources without building Docker images."
    )

    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    version = manifest["version"]

    if set(manifest["services"]) != {"backend", "frontend"}:
        raise ValueError("Unexpected service configuration")

    print("=" * 65)
    print(f"CHURNGUARD DOCKER BUILD VERIFICATION v{version}")
    print("=" * 65)

    with tempfile.TemporaryDirectory(prefix="churnguard-build-") as temp:

        temporary_root = Path(temp)

        for service in ["backend", "frontend"]:

            print()

            prepare_context(
                service,
                manifest["services"][service],
                temporary_root / service
            )

        if args.verify_only:
            print("\nVerification-only mode")
            print("Docker images built: NO")
        else:

            for service in ["backend", "frontend"]:

                image = f"churnguard-{service}:{version}"

                print(f"\nBuilding {image}")

                subprocess.run(
                    [
                        "docker", "build",
                        "--tag", image,
                        str(temporary_root / service)
                    ],
                    check=True
                )

                print(f"Image built: {image}")

    print("\nTemporary build directories removed.")
    print("BUILD CONTEXT VERIFICATION: PASS")


if __name__ == "__main__":
    main()
