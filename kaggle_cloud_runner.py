"""
Kaggle Cloud Runner for Affective Neural Studio
Automates Kaggle authentication, kernel dispatch, status monitoring,
and checkpoint synchronization via the Kaggle CLI & API.
"""

import os
import sys
import json
import time
import shutil
import subprocess
from typing import Dict, Any, Optional

KAGGLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_deployment")
METADATA_PATH = os.path.join(KAGGLE_DIR, "kernel-metadata.json")
NOTEBOOK_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_affective_trainer.ipynb")
NOTEBOOK_TARGET = os.path.join(KAGGLE_DIR, "kaggle_affective_trainer.ipynb")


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
            subprocess.Popen(
                ["kaggle", "auth", "login"],
                shell=True
            )
            return {
                "status": "ok",
                "message": "Kaggle authorization opened in browser. Please authorize Antigravity/Kaggle CLI in your browser."
            }
        except Exception as e:
            return {"status": "error", "message": f"Could not launch kaggle auth login: {str(e)}"}

    def prepare_metadata(self, username: Optional[str] = None, slug: str = "affective-ann-cloud-trainer") -> str:
        """Prepares kernel-metadata.json required by Kaggle CLI."""
        uname = username or self.get_kaggle_username() or "my-kaggle-user"
        meta = {
            "id": f"{uname}/{slug}",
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
        target_id = kernel_id
        if not target_id:
            uname = self.get_kaggle_username()
            if uname:
                target_id = f"{uname}/affective-ann-cloud-trainer"
            else:
                target_id = "my-kaggle-user/affective-ann-cloud-trainer"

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

    def pull_checkpoint(self, kernel_id: Optional[str] = None, dest_dir: str = ".") -> Dict[str, Any]:
        """Downloads the trained .pt checkpoint from Kaggle output and saves to local workspace."""
        target_id = kernel_id
        if not target_id:
            uname = self.get_kaggle_username()
            target_id = f"{uname}/affective-ann-cloud-trainer" if uname else "my-kaggle-user/affective-ann-cloud-trainer"

        try:
            temp_out = os.path.join(KAGGLE_DIR, "output")
            os.makedirs(temp_out, exist_ok=True)
            res = subprocess.run(
                ["kaggle", "kernels", "output", target_id, "-p", temp_out],
                capture_output=True,
                text=True,
                timeout=45
            )
            if res.returncode == 0:
                # Find trained .pt file
                for fname in os.listdir(temp_out):
                    if fname.endswith(".pt"):
                        src_f = os.path.join(temp_out, fname)
                        dst_f = os.path.join(dest_dir, "trained_dynamic_affective_ann.pt")
                        shutil.copy2(src_f, dst_f)
                        return {
                            "status": "ok",
                            "message": f"Successfully pulled '{fname}' from Kaggle output and saved to '{dst_f}'!",
                            "file_path": dst_f
                        }
                return {
                    "status": "warning",
                    "message": "Kaggle output pulled, but no .pt file found yet. (Kernel might still be training).",
                    "output_dir": temp_out
                }
            else:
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
