"""Keep both checkpoint formats and the shell wrapper on the same serving path."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from dots_scribe import cli, serve_cli

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "checkpoint", ["dots-studio/dots.scribe", "dots-studio/dots.scribe-fp8"]
)
def test_serving_defaults(checkpoint, monkeypatch, capsys):
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    monkeypatch.delenv("VLLM_MAX_AUDIO_DECODE_DURATION_S", raising=False)
    monkeypatch.delenv("VLLM_MAX_AUDIO_CLIP_FILESIZE_MB", raising=False)
    assert serve_cli.main(["--model-name-or-path", checkpoint, "--dry-run"]) == 0
    env, command = capsys.readouterr().out.split("CMD:\n")
    assert "VLLM_PLUGINS=dots_scribe_tm2s" in env
    assert "VLLM_MAX_AUDIO_DECODE_DURATION_S=1200" in env.split()
    assert "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=50" in env.split()
    assert "DOTS_AUDIO_TIME_MARKER_INTERVAL_S=2.0" in env
    assert "DOTS_AUDIO_TIME_MARKER_FORMAT=seconds" in env
    assert "DOTS_AUDIO_PAD_HOP=0" in env

    client = cli.build_parser().parse_args(["--audio", "sample.wav"])
    assert (client.backend, client.temperature, client.top_p) == ("vllm", 0.0, 1.0)
    argv = shlex.split(command)
    assert argv[3:5] == ["serve", checkpoint]
    host = argv[argv.index("--host") + 1]
    port = argv[argv.index("--port") + 1]
    assert f"http://{host}:{port}" == client.server == "http://127.0.0.1:8000"
    assert argv[argv.index("--served-model-name") + 1] == client.model == "dots-scribe"
    assert argv[argv.index("--dtype") + 1] == "bfloat16"
    assert argv[argv.index("--tensor-parallel-size") + 1] == "1"
    assert argv[argv.index("--max-model-len") + 1] == "40960"
    assert float(argv[argv.index("--gpu-memory-utilization") + 1]) == 0.9
    assert argv[argv.index("--max-num-seqs") + 1] == "16"
    assert argv[argv.index("--mm-processor-cache-gb") + 1] == "0"
    assert "--no-enable-prefix-caching" in argv
    assert json.loads(argv[argv.index("--limit-mm-per-prompt") + 1]) == {"audio": 1}
    assert json.loads(argv[argv.index("--compilation-config") + 1]) == {
        "pass_config": {"fuse_allreduce_rms": False}
    }
    assert "--enforce-eager" not in argv
    assert "--quantization" not in argv
    assert "--trust-remote-code" not in argv


def test_serving_preserves_explicit_audio_limits(monkeypatch, capsys):
    monkeypatch.setenv("VLLM_MAX_AUDIO_DECODE_DURATION_S", "600")
    monkeypatch.setenv("VLLM_MAX_AUDIO_CLIP_FILESIZE_MB", "25")
    assert serve_cli.main(["--model-name-or-path", "local", "--dry-run"]) == 0
    env = capsys.readouterr().out.split("CMD:")[0].split()
    assert "VLLM_MAX_AUDIO_DECODE_DURATION_S=600" in env
    assert "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=25" in env


def test_shell_launcher_matches_cli():
    # Use a path with spaces to exercise shell quoting and the dry-run output.
    env = {
        "PATH": os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]]),
        "PYTHONPATH": os.pathsep.join(sys.path),
        "MODEL_PATH": "/models/dots scribe",
        "VLLM_PLUGINS": "other",
    }

    def dry_run(*args):
        output = subprocess.check_output([*args, "--dry-run"], env=env, text=True)
        settings, command = output.split("CMD:\n")
        return settings, shlex.split(command)[1:]

    shell = ["bash", str(ROOT / "scripts/serve_vllm.sh")]
    direct = [
        sys.executable,
        "-m",
        "dots_scribe.serve_cli",
        "--model-name-or-path",
        env["MODEL_PATH"],
    ]
    assert dry_run(*shell) == dry_run(*direct)
    env.update(PORT="9123", TP_SIZE="2", TRUST_REMOTE_CODE="1")
    assert dry_run(*shell) == dry_run(
        *direct, "--port", "9123", "--tensor-parallel-size", "2", "--trust-remote-code"
    )
