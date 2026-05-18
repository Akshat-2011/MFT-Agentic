import subprocess
import tempfile
import os
import platform
from pathlib import Path

def run_backtest(code: str, timeout: int = 60) -> dict:
    with tempfile.TemporaryDirectory() as tmpdir:
        script_path = Path(tmpdir) / "backtest.py"
        result_path = Path(tmpdir) / "results.json"

        full_code = code + f"""
import json
with open(r'{result_path}', 'w') as f:
    json.dump(results, f)
"""
        script_path.write_text(full_code, encoding="utf-8")

        # Windows-specific: create new process group so we can kill the tree on timeout
        kwargs = {
            "cwd": tmpdir,
            "env": {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        }
        if platform.system() == "Windows":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

        try:
            proc = subprocess.Popen(
                ["python", str(script_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                **kwargs,
            )
            stdout, stderr = proc.communicate(timeout=timeout)

            if proc.returncode != 0:
                return {
                    "success": False,
                    "error": stderr[-2000:],
                    "stdout": stdout[-1000:],
                }

            if result_path.exists():
                import json
                results = json.loads(result_path.read_text())
                return {"success": True, "results": results, "error": "", "stdout": stdout[-2000:]}
            else:
                return {
                    "success": False,
                    "error": "Script completed but no results.json was written.",
                    "stdout": stdout[-1000:],
                }

        except subprocess.TimeoutExpired:
            # On Windows, kill the entire process group to prevent orphaned Python processes
            if platform.system() == "Windows" and proc is not None:
                try:
                    proc.kill()
                except Exception:
                    pass
            return {
                "success": False,
                "error": f"Backtest timed out after {timeout}s — possible infinite loop in generated code",
                "stdout": "",
            }
