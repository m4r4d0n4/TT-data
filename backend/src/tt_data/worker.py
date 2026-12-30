"""Heavy work in processes of its own, which can be stopped at any time."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
from contextlib import suppress
from pathlib import Path

WORKERS = Path(__file__).resolve().parents[2] / "workers"


class Stopped(RuntimeError):
    """The result is no longer wanted."""


class Postponed(RuntimeError):
    """Something more urgent came up. Going on later repeats little."""


def planner(folder, config):
    job = folder.with_name("scenes.job")
    job.write_text(json.dumps(config), encoding="utf-8")
    return [sys.executable, "-m", "tt_data.pipeline.scenes", str(job)]


def teller(folder, config):
    job = folder / "story.job"
    job.write_text(json.dumps(config), encoding="utf-8")
    return [sys.executable, "-m", "tt_data.pipeline.story", str(job)]


def bodies(home, folder, rallies):
    python = home / "venv" / "bin" / "python"
    script = WORKERS / "bodies.py"
    return [str(python), str(script), str(home), str(folder), ",".join(map(str, rallies))]


def rackets(bodies_home, home, folder, rallies):
    """Put the rackets where the video shows them, in the environment of the bodies."""
    python = bodies_home / "venv" / "bin" / "python"
    script = WORKERS / "rackets.py"
    return [str(python), str(script), str(home), str(folder), ",".join(map(str, rallies))]


def run(command, check, urgent, progress, every=1.0, message="Preparando el 3D"):
    """Run a command that prints its progress, from 0 to 1, one number per line.

    ``check`` raises if it has to be abandoned; ``urgent`` tells if it has to wait.
    """
    # One thread each: the rest of the machine is for the application.
    env = os.environ | dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    with tempfile.TemporaryFile("w+", encoding="utf-8") as errors:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
            env=env,
            start_new_session=(os.name == "posix"),
        )

        def listen():
            for line in process.stdout:
                try:
                    progress(float(line), message)
                except ValueError:
                    continue

        listener = threading.Thread(target=listen, daemon=True)
        listener.start()
        try:
            while True:
                try:
                    code = process.wait(every)
                    break
                except subprocess.TimeoutExpired:
                    check()
                    if urgent():
                        raise Postponed from None
        finally:
            if os.name == "posix":
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
            elif process.poll() is None:
                process.kill()
            if process.poll() is None:
                process.wait()
            listener.join(5)
            process.stdout.close()
        if code:
            errors.seek(0)
            last = errors.read().strip().splitlines()[-1:]
            raise RuntimeError(last[0] if last else f"El proceso terminó con el código {code}")
