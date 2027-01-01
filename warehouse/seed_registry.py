"""Publish the notebook's pinned skills and prompts to a local MLflow server."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.genai.skills import pull, register_skill

SKILLS = (
    ("shrink-investigation", 1, "investigation-v1"),
    ("shrink-investigation", 2, "investigation-v1-1"),
    ("stock-count-probe", 1, "probe-v1"),
)
PROMPTS = (
    ("warehouse-shrink-case", "Investigate the inventory discrepancy for {{sku}}."),
    ("warehouse-stock-count", "Look up stock for {{sku}}."),
)


def main():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    client = mlflow.MlflowClient()
    skill_root = Path(__file__).resolve().parent / "skills"
    for name, version, folder in SKILLS:
        uri = f"skills:/{name}/{version}"
        source = skill_root / folder
        try:
            client.get_skill_version(name=name, version=version)
        except MlflowException as error:
            if error.error_code != "RESOURCE_DOES_NOT_EXIST":
                raise
            registered = register_skill(source=str(source))
            if registered.version != version:
                raise RuntimeError(f"Expected {uri}; got version {registered.version}")
        with TemporaryDirectory() as directory:
            downloaded = Path(pull(uri, destination=directory))
            if (downloaded / "SKILL.md").read_text() != (source / "SKILL.md").read_text():
                raise RuntimeError(f"{uri} differs from this checkout. Use a fresh MLflow store.")
        print(uri)

    for name, template in PROMPTS:
        uri = f"prompts:/{name}/1"
        prompt = mlflow.genai.load_prompt(uri, allow_missing=True)
        if prompt is None:
            prompt = mlflow.genai.register_prompt(name=name, template=template)
        if prompt.version != 1 or prompt.template != template:
            raise RuntimeError(f"{uri} differs from this checkout. Use a fresh MLflow store.")
        print(uri)


if __name__ == "__main__":
    main()
