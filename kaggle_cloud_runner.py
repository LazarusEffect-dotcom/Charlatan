"""
Kaggle Cloud Runner for Affective Neural Studio
Automates Kaggle authentication, kernel dispatch, status monitoring,
and checkpoint synchronization via the Kaggle CLI & API.
"""

import os
import re
import sys
import json
import tempfile
import time
import shutil
import subprocess
from typing import Dict, Any, Optional

import torch

from affective_ann_core import AffectiveANNModel, load_checkpoint

KAGGLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_deployment")
METADATA_PATH = os.path.join(KAGGLE_DIR, "kernel-metadata.json")
NOTEBOOK_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_affective_trainer.ipynb")
NOTEBOOK_TARGET = os.path.join(KAGGLE_DIR, "kaggle_affective_trainer.ipynb")

_KAGGLE_USERNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_KAGGLE_KERNEL_ID_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}/[A-Za-z0-9][A-Za-z0-9_-]{0,127}$"
)


def validate_kaggle_username(username: str) -> str:
    """Validate Kaggle username to prevent CLI flag injection or path traversal."""
    cleaned = str(username or "").strip()
    if not _KAGGLE_USERNAME_RE.match(cleaned):
        raise ValueError(
            f"Invalid Kaggle username {username!r}; must match ^[A-Za-z0-9][A-Za-z0-9_-]{{0,63}}$."
        )
    return cleaned


def validate_kaggle_kernel_id(kernel_id: str) -> str:
    """Validate Kaggle kernel ID (`owner/slug`) to prevent CLI flag injection."""
    cleaned = str(kernel_id or "").strip()
    if not _KAGGLE_KERNEL_ID_RE.match(cleaned):
        raise ValueError(
            f"Invalid Kaggle kernel_id {kernel_id!r}; must match owner/slug with safe characters."
        )
    return cleaned


class KaggleCloudRunner:
    _instance: Optional['KaggleCloudRunner'] = None

    @classmethod
    def get_instance(cls) -> 'KaggleCloudRunner':
        if cls._instance is None:
            cls._instance = KaggleCloudRunner()
        return cls._instance

    def __init__(self):
        self._ensure_deployment_dir()

    def _ensure_deployment_dir(self):
        os.makedirs(KAGGLE_DIR, exist_ok=True)
        if os.path.exists(NOTEBOOK_SOURCE):
            shutil.copy2(NOTEBOOK_SOURCE, NOTEBOOK_TARGET)

    def is_authenticated(self) -> bool:
        """Checks if valid Kaggle credentials are configured."""
        try:
            res = subprocess.run(
                ["kaggle", "kernels", "list", "--mine", "--page-size", "1"],
                capture_output=True,
                text=True,
                timeout=12
            )
            return res.returncode == 0
        except Exception:
            return False

    def get_kaggle_username(self) -> Optional[str]:
        """Resolves logged-in Kaggle username from credentials or config."""
        try:
            # Check ~/.kaggle/access_token or kaggle.json
            home = os.path.expanduser("~")
            kjson = os.path.join(home, ".kaggle", "kaggle.json")
            if os.path.exists(kjson):
                with open(kjson, "r") as f:
                    d = json.load(f)
                    if "username" in d:
                        return d["username"]

            # Try running kaggle CLI to detect username
            res = subprocess.run(
                ["kaggle", "kernels", "list", "--mine", "--page-size", "1"],
                capture_output=True,
                text=True,
                timeout=12
            )
            if res.returncode == 0:
                lines = res.stdout.splitlines()
                for line in lines:
                    parts = line.split()
                    if len(parts) > 0 and "/" in parts[0]:
                        return parts[0].split("/")[0]
        except Exception:
            pass
        return None

    def trigger_login(self) -> Dict[str, Any]:
        """Launches the standard Kaggle OAuth browser login flow."""
        try:
            subprocess.Popen(["kaggle", "auth", "login"])
            return {
                "status": "ok",
                "message": "Kaggle authorization opened in browser. Please authorize Kaggle CLI in your browser."
            }
        except Exception as e:
            return {"status": "error", "message": f"Could not launch kaggle auth login: {str(e)}"}

    def prepare_metadata(self, username: Optional[str] = None, slug: str = "affective-ann-cloud-trainer") -> str:
        """Prepares kernel-metadata.json required by Kaggle CLI."""
        raw_uname = username if username is not None and str(username).strip() else (self.get_kaggle_username() or "my-kaggle-user")
        uname = validate_kaggle_username(raw_uname)
        kernel_id = validate_kaggle_kernel_id(f"{uname}/{slug}")
        meta = {
            "id": kernel_id,
            "title": "Affective ANN Cloud Trainer",
            "code_file": "kaggle_affective_trainer.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": "true",
            "enable_gpu": "true",
            "enable_tpu": "false",
            "enable_internet": "true",
            "dataset_sources": [
                "praveengovi/emotions-dataset-for-nlp"
            ],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": []
        }
        with open(METADATA_PATH, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        return meta["id"]

    def push_kernel(self, username: Optional[str] = None) -> Dict[str, Any]:
        """Pushes the notebook and metadata to Kaggle to trigger GPU cloud execution."""
        self._ensure_deployment_dir()
        kernel_id = self.prepare_metadata(username)

        try:
            res = subprocess.run(
                ["kaggle", "kernels", "push", "-p", KAGGLE_DIR],
                capture_output=True,
                text=True,
                timeout=45
            )
            output = res.stdout + res.stderr
            if res.returncode == 0:
                return {
                    "status": "ok",
                    "kernel_id": kernel_id,
                    "message": f"Successfully pushed kernel to Kaggle! Cloud GPU training dispatched: {kernel_id}",
                    "details": output
                }
            else:
                return {
                    "status": "error",
                    "kernel_id": kernel_id,
                    "message": "Kaggle push failed. Please ensure you are logged into Kaggle (run 'kaggle auth login').",
                    "details": output
                }
        except Exception as e:
            return {"status": "error", "message": f"Execution error: {str(e)}"}

    def get_status(self, kernel_id: Optional[str] = None) -> Dict[str, Any]:
        """Checks execution status of Kaggle kernel (queued, running, complete, error)."""
        if kernel_id is not None and str(kernel_id).strip():
            target_id = validate_kaggle_kernel_id(kernel_id)
        else:
            uname = self.get_kaggle_username()
            raw_id = f"{uname}/affective-ann-cloud-trainer" if uname else "my-kaggle-user/affective-ann-cloud-trainer"
            target_id = validate_kaggle_kernel_id(raw_id)

        try:
            res = subprocess.run(
                ["kaggle", "kernels", "status", target_id],
                capture_output=True,
                text=True,
                timeout=20
            )
            output = (res.stdout + res.stderr).strip()
            return {
                "status": "ok" if res.returncode == 0 else "error",
                "kernel_id": target_id,
                "kernel_status": output
            }
        except Exception as e:
            return {"status": "error", "message": f"Status check failed: {str(e)}"}

    def pull_checkpoint(
        self,
        kernel_id: Optional[str] = None,
        dest_dir: Optional[str] = None,
        checkpoint_filename: str = "trained_dynamic_affective_ann.pt",
    ) -> Dict[str, Any]:
        """Downloads, validates (weights_only=True), and atomically publishes a named Kaggle .pt checkpoint."""
        clean_filename = str(checkpoint_filename or "").strip()
        if (
            not clean_filename
            or "/" in clean_filename
            or "\\" in clean_filename
            or os.path.basename(clean_filename) != clean_filename
            or clean_filename in (".", "..")
            or not clean_filename.endswith(".pt")
        ):
            raise ValueError(
                f"Invalid checkpoint_filename {checkpoint_filename!r}: must be a plain .pt filename without path separators."
            )

        if kernel_id is not None and str(kernel_id).strip():
            target_id = validate_kaggle_kernel_id(kernel_id)
        else:
            uname = self.get_kaggle_username()
            raw_id = f"{uname}/affective-ann-cloud-trainer" if uname else "my-kaggle-user/affective-ann-cloud-trainer"
            target_id = validate_kaggle_kernel_id(raw_id)

        resolved_dest_dir = dest_dir if dest_dir is not None else os.path.dirname(os.path.abspath(__file__))

        try:
            os.makedirs(KAGGLE_DIR, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="kaggle_pull_", dir=KAGGLE_DIR) as temp_out:
                res = subprocess.run(
                    ["kaggle", "kernels", "output", target_id, "-p", temp_out],
                    capture_output=True,
                    text=True,
                    timeout=45
                )
                if res.returncode == 0:
                    src_f = os.path.join(temp_out, clean_filename)
                    if not os.path.isfile(src_f):
                        found_pts = sorted(f for f in os.listdir(temp_out) if f.endswith(".pt"))
                        extra_hint = (
                            f" Ignored other .pt files: {found_pts}."
                            if found_pts
                            else ""
                        )
                        return {
                            "status": "warning",
                            "message": (
                                f"Kaggle output pulled, but expected checkpoint '{clean_filename}' "
                                f"was not found yet.{extra_hint} (Kernel might still be training)."
                            ),
                        }
                    os.makedirs(resolved_dest_dir, exist_ok=True)
                    dst_f = os.path.join(resolved_dest_dir, "trained_dynamic_affective_ann.pt")
                    fd, tmp_dst = tempfile.mkstemp(prefix=".kaggle_ckpt_", suffix=".tmp", dir=resolved_dest_dir)
                    os.close(fd)
                    try:
                        shutil.copy2(src_f, tmp_dst)
                        candidate = AffectiveANNModel(vocab_size=8192, embed_dim=128, hidden_dim=128)
                        _, migration = load_checkpoint(
                            candidate,
                            tmp_dst,
                            device=torch.device("cpu"),
                            weights_only=True,
                        )
                        if int(migration.get("transferred_parameters", 0)) <= 0:
                            raise ValueError(
                                "Checkpoint contains zero compatible AffectiveANNModel parameters; "
                                "refusing to overwrite active weights."
                            )
                        os.replace(tmp_dst, dst_f)
                    except Exception:
                        if os.path.exists(tmp_dst):
                            try:
                                os.remove(tmp_dst)
                            except OSError:
                                pass
                        raise
                    return {
                        "status": "ok",
                        "message": f"Successfully pulled '{clean_filename}' from Kaggle output and saved to '{dst_f}'!",
                        "file_path": dst_f,
                        "migration": migration,
                    }
                return {
                    "status": "error",
                    "message": f"Could not pull Kaggle output: {res.stderr or res.stdout}"
                }
        except Exception as e:
            return {"status": "error", "message": f"Pull error: {str(e)}"}


if __name__ == "__main__":
    runner = KaggleCloudRunner.get_instance()
    print("Kaggle Auth Status:", runner.is_authenticated())
    if len(sys.argv) > 1:
        cmd = sys.argv[1]
        if cmd == "login":
            print(runner.trigger_login())
        elif cmd == "push":
            print(runner.push_kernel())
        elif cmd == "status":
            print(runner.get_status())
        elif cmd == "pull":
            print(runner.pull_checkpoint())
