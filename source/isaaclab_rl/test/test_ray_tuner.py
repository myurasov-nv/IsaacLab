# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Ray Tune trials find the trainer's experiment and report its final TensorBoard scalars."""

from __future__ import annotations

import importlib.util
import shlex
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from isaaclab.paths import ISAACLAB_ROOT

pytestmark = pytest.mark.unit

RAY_DIR = ISAACLAB_ROOT / "scripts" / "reinforcement_learning" / "ray"


def _load_ray_script(monkeypatch: pytest.MonkeyPatch, name: str) -> ModuleType:
    """Load a Ray script under the bare name its sibling scripts import, isolated from other tests."""
    spec = importlib.util.spec_from_file_location(name, RAY_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def test_trial_finds_experiment_in_trainer_console_log(monkeypatch: pytest.MonkeyPatch):
    """A trial reads the experiment name and log directory that the trainer logs to the console."""
    pytest.importorskip("ray", exc_type=ImportError)
    util = _load_ray_script(monkeypatch, "util")
    # Outside a Ray task, Ray would start a local cluster to report the node ID.
    monkeypatch.setattr(util.ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: "node"))
    trainer = (
        "import logging\n"
        "from isaaclab.app.logging_utils import configure_console_logging\n"
        "configure_console_logging()\n"
        "logger = logging.getLogger('isaaclab_rl')\n"
        "logger.info('Logging experiment in directory: /logs/rsl_rl/cartpole')\n"
        "logger.info('Exact experiment name requested from command line: 2026-01-01_00-00-00')\n"
    )

    experiment = util.execute_job(shlex.join([sys.executable, "-c", trainer]), extract_experiment=True)
    experiment["proc"].wait()

    assert experiment["experiment_name"] == "2026-01-01_00-00-00"
    assert experiment["logdir"] == "/logs/rsl_rl/cartpole"


@pytest.mark.parametrize(
    ("experiment_name", "summaries"), [("{run}", ""), ("{run_dir}", "summaries")], ids=["run_name", "rl_games_run_path"]
)
def test_trial_reports_metrics_from_the_trainer_run_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, experiment_name: str, summaries: str
):
    """A trial reads the run's scalars whether the trainer logs the run's name or, like RL-Games, its full path."""
    pytest.importorskip("ray.tune", exc_type=ImportError)
    pytest.importorskip("optuna")
    _load_ray_script(monkeypatch, "util")
    tuner = _load_ray_script(monkeypatch, "tuner")
    monkeypatch.setattr(tuner.util.ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: "node"))
    monkeypatch.setattr(tuner, "BASE_DIR", str(tmp_path))
    root, run = tmp_path / "logs" / "cartpole", "2026-01-01_00-00-00"
    name = experiment_name.format(run=run, run_dir=root / run)
    # RL-Games writes its scalars to a summaries folder in the run directory
    trainer = (
        "from tensorboard.compat.proto.event_pb2 import Event\n"
        "from tensorboard.compat.proto.summary_pb2 import Summary\n"
        "from tensorboard.summary.writer.event_file_writer import EventFileWriter\n"
        f"writer = EventFileWriter({str(root / run / summaries)!r})\n"
        "writer.add_event(Event(step=1, summary=Summary(value=[Summary.Value(tag='reward', simple_value=42.0)])))\n"
        "writer.close()\n"
        f"print('[INFO]: Logging experiment in directory: {root}')\n"
        f"print('Exact experiment name requested from command line: {name}')\n"
    )
    worker = object.__new__(tuner.IsaacLabTuneTrainable)
    worker.data = worker.proc = worker.experiment = None
    worker.invoke_cmd = shlex.join([sys.executable, "-c", trainer])

    assert worker.step()["reward"] == 42.0


def test_completed_trial_reports_metrics_written_between_polls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A trainer that exits between polls still contributes its last reward to Tune."""
    pytest.importorskip("ray.tune", exc_type=ImportError)
    pytest.importorskip("optuna")
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.summary.writer.event_file_writer import EventFileWriter

    _load_ray_script(monkeypatch, "util")
    tuner = _load_ray_script(monkeypatch, "tuner")

    writer = EventFileWriter(str(tmp_path))

    def write_score(step: int, score: float):
        writer.add_event(Event(step=step, summary=Summary(value=[Summary.Value(tag="score", simple_value=score)])))
        writer.flush()

    # Model a trainer that finishes during the polling sleep, after its previous report.
    process = SimpleNamespace(returncode=None)

    def finish_training(_delay: float):
        write_score(1, 42.0)
        writer.close()
        process.returncode = 0

    monkeypatch.setattr(tuner.util, "experiment_running", lambda proc: proc.returncode is None)
    monkeypatch.setattr(tuner, "sleep", finish_training)
    worker = object.__new__(tuner.IsaacLabTuneTrainable)
    worker.experiment = {}
    worker.proc = process
    worker.data = {"score": 1.0, "done": False}
    worker.tensorboard_logdir = str(tmp_path)

    try:
        write_score(0, 1.0)
        assert worker.step() == {"score": 42.0, "done": True}
    finally:
        writer.close()
