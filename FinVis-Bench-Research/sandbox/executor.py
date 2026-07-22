"""
Sandbox Execution Framework for FinVis-Bench.
Safely runs generated Python visualization scripts in an isolated process.
"""

import subprocess
import sys
import os
from typing import Dict, Any
from src.config import DEFAULT_SANDBOX_TIMEOUT
from src.utils import sanitize_matplotlib_script


class CodeSandbox:
    def __init__(self, timeout_seconds: int = DEFAULT_SANDBOX_TIMEOUT):
        self.timeout = timeout_seconds

    def execute_script(self, script_contents: str, output_img_path: str = "chart.png") -> Dict[str, Any]:
        """
        Executes a Python string block safely in an isolated subprocess.
        Forces non-interactive matplotlib backend and prevents GUI locks.
        """
        temp_filename = f"_sandbox_exec_{os.getpid()}.py"

        output_dir = os.path.dirname(output_img_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        if os.path.exists(output_img_path):
            try:
                os.remove(output_img_path)
            except OSError:
                pass

        # Enforce Agg backend and disable blocking show calls
        clean_contents = sanitize_matplotlib_script(script_contents)

        with open(temp_filename, "w", encoding="utf-8") as f:
            f.write(clean_contents)

        env = {
            **os.environ,
            "MPLBACKEND": "Agg",
            "QT_QPA_PLATFORM": "offscreen",
            "PYTHONUNBUFFERED": "1"
        }

        try:
            result = subprocess.run(
                [sys.executable, temp_filename],
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=env
            )

            success = (result.returncode == 0) and os.path.exists(output_img_path)

            return {
                "success": success,
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "artifact_generated": os.path.exists(output_img_path)
            }

        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "returncode": -1,
                "stdout": "",
                "stderr": f"Execution timed out after {self.timeout} seconds.",
                "artifact_generated": False
            }
        finally:
            if os.path.exists(temp_filename):
                try:
                    os.remove(temp_filename)
                except OSError:
                    pass