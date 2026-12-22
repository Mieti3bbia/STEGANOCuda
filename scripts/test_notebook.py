"""Exercise the interactive Colab cells with Pillow and a real local CPU CLI.

Run from the repository root with python scripts/test_notebook.py path/to/steganocuda.
Only the browser's file picker is replaced. The CLI, image decoding, JSON
presentation, parameter checks and temporary directory lifecycle are real.
"""

import io
import json
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def interactive_cells(notebook, cli):
    book = json.loads(notebook.read_text(encoding="utf-8"))
    code = {c["id"]: "".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"}
    env = {}
    exec(code["settings"], env)
    assert env["WORKFLOW"] == "image"
    env.update(CHECKOUT=ROOT, build_cuda=False, image_cli=cli, revision_matches=lambda: True)
    for name in ("image-options", "image-io", "image-view"):
        exec(code[name], env)
    # Executing all cells in image mode must not even initialize M09 or download a ZIP.
    with redirect_stdout(io.StringIO()) as screen:
        exec(code["image-form"].replace('INPUT_SOURCE = "upload"', 'INPUT_SOURCE = "example"'), env)
        for name in list(code)[list(code).index("provenance"):]:
            exec(code[name], env)
    assert "Q = 10.8" in screen.getvalue() and "6 groups" in screen.getvalue()
    assert not {"run_dir", "archive", "summary", "response", "proc"}.intersection(env)
    # Conversely the experiment branch must not ask for a personal file.
    exec(code["image-form"], dict(env, WORKFLOW="experiments", analyze_image=None))
    return env


def invoke(env, **choices):
    env.update(SHOW_JSON=True, **choices)
    with redirect_stdout(io.StringIO()) as screen:
        assert env["analyze_image"]() is None
    output = screen.getvalue()
    record = json.loads(output[output.index("{"):])
    assert record["schema"] == "steganocuda.single.v1"
    assert set(record) == {"schema", "analysis", "effective"}
    return record


def check_images(env, folder):
    # Include a non-ASCII path, a narrow image, transparency and 16-bit grayscale.
    for fmt, mode, sample, intensity in (
        ("PNG", "RGBA", (255, 0, 0, 0), 76), ("JPEG", "L", 104, 104),
        ("BMP", "RGB", (0, 255, 0), 150), ("TIFF", "I;16", 2570, 10),
    ):
        path = folder / f"city – dusk.{fmt}"
        Image.new(mode, (3, 5), sample).save(path, format=fmt)
        original = path.read_bytes()
        record = invoke(env, INPUT_SOURCE="path", IMAGE_PATH=str(path),
                        BACKEND="cpu-threaded", CPU_SCHEDULE="dynamic", CPU_CHUNK_SIZE=4)
        data = record["analysis"]
        assert data["histogram"][intensity] == 15 and data["rs"]["groups"] == 0
        assert data["rs"]["estimated_rate_bpp"] is None
        assert record["effective"]["schedule"] == "dynamic"
        assert path.read_bytes() == original

    # Orientation 6 rotates the 3x5 JPEG to 5x3, giving one group per row.
    photo = Image.new("L", (3, 5), 7)
    exif = photo.getexif()
    exif[274] = 6
    photo.save(folder / "rotation.jpg", exif=exif)
    result = invoke(env, IMAGE_PATH=str(folder / "rotation.jpg"), BACKEND="cpu")
    assert result["analysis"]["rs"]["groups"] == 3


def check_picker(env):
    uploads = []
    colab = ModuleType("google.colab")
    colab.files = ModuleType("google.colab.files")

    def upload_file(filename):
        uploads.append(Path(filename))
        uploads[-1].write_bytes(payload)

    colab.files.upload_file = upload_file
    with patch.dict(sys.modules, {"google.colab": colab}):
        payload = (ROOT / "tests/fixtures/tiny.pgm").read_bytes()
        result = invoke(env, INPUT_SOURCE="upload", BACKEND="cpu")
        assert result["analysis"]["histogram"][10] == 1
        assert not uploads[-1].parent.exists()
        payload = b"invalid image"
        try:
            invoke(env)
        except ValueError as error:
            assert "Unreadable image" in str(error)
        else:
            raise AssertionError("Invalid input accepted")
        assert len(uploads) == 2 and not uploads[-1].parent.exists()


def check_launch_options(env):
    env.update(BACKEND="cuda-optimized", build_cuda=True)
    for schedule, histogram in (("stride", "partial"), ("stride", "warp"), ("stride", "global"),
                                ("per-tile", "block"), ("contiguous", "block"),
                                ("cyclic", "block"), ("dynamic", "block")):
        env.update(GPU_SCHEDULE=schedule, BLOCKS=0 if schedule == "per-tile" else 3)
        env.update(HISTOGRAM=histogram, RS_REDUCTION="shared" if schedule == "stride" else "shuffle")
        args = env["image_arguments"]()
        assert args[args.index("--aggregation-strategy") + 1] == histogram
        assert args[args.index("--reduction-strategy") + 1] == env["RS_REDUCTION"]
        assert ("--tiles-per-claim" in args) == (schedule == "dynamic")
        assert ("--block-dim" in args) == (schedule != "stride")
        # Even a CPU-only executable parses the options before refusing the device.
        command = [env["image_cli"], "analyze", "--input", ROOT / "tests/fixtures/analysis.pgm",
                   "--format", "json-inline", *args]
        run = subprocess.run(command, text=True, capture_output=True)
        if run.returncode:
            assert "unavailable in this CPU-only build" in run.stderr, run.stderr
        else:
            assert json.loads(run.stdout)["effective"]["kernels"][0]["status"] == "completed"
    env.update(BACKEND="cuda-naive", GEOMETRY="2d")
    assert env["image_arguments"]()[-2:] == ["--block-dim", "32,8"]
    assert "--aggregation-strategy" not in env["image_arguments"]()
    env.update(BACKEND="cuda-optimized", BLOCKS=0)
    try:
        env["image_arguments"]()
    except ValueError as error:
        assert "BLOCKS" in str(error)
    else:
        raise AssertionError("Dynamic scheduling accepted an automatic grid")


if __name__ == "__main__":
    for variant in ("Colab", "Standalone"):
        path = ROOT / "notebooks" / f"SteganoCUDA_{variant}.ipynb"
        state = interactive_cells(path, Path(sys.argv[1]).resolve())
        with tempfile.TemporaryDirectory() as directory:
            check_images(state, Path(directory))
        check_picker(state)
        check_launch_options(state)
        print(path.name, "OK")
