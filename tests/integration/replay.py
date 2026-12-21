"""Exercise the documented M09 entry points with the compiled CLI and real CPU samples."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import evidence

CLI = Path(sys.argv[1]).resolve()


def call(*args, expected=0):
    proc = subprocess.run([CLI, *args], cwd=ROOT, text=True, capture_output=True)
    if proc.returncode != expected:
        raise AssertionError((args, proc.returncode, proc.stdout, proc.stderr))
    return proc.stdout


def rejects(function, *args):
    try:
        function(*args)
    except ValueError:
        return
    raise AssertionError("invalid evidence accepted")


def replay(work):
    cfg = work / "experiment.json"
    pgm = work / "input.pgm"
    pgm.write_bytes((ROOT / "tests/fixtures/analysis.pgm").read_bytes())
    original = work / "first run"
    config = {"schema": "steganocuda.benchmark.v1", "defaults": {"warmup": 2, "input": str(pgm)},
              "cases": [{"id": "serial"},
                        {"id": "threads", "options": {"backend": "cpu-threaded", "schedule": "dynamic"},
                         "sweep": {"schedule": ["static", "dynamic"]}},
                        {"id": "conflict", "options": {"cpu-threads": 2}},
                        {"id": "tail"}]}
    raw = json.dumps(config, indent=2).replace("\n", "\r\n").encode()
    cfg.write_bytes(raw)
    call("benchmark", "--config", cfg, "--output", original, "--warmup", "1", "--max-cases", "4")
    cfg.unlink()  # No dependency on the initial config location.
    path = original / "report.json"
    report = json.loads(path.read_bytes())
    assert (original / "config.json").read_bytes() == raw
    assert report["totals"] == {"passed": 3, "unsupported": 1}
    assert report["omitted"] == {"count": 1, "reason": "max-cases"}
    serial, static, dynamic, _ = report["cases"]
    direct = json.loads(call("analyze", "--input", pgm, "--format", "json"))
    assert direct == serial["result"]
    assert serial["requested"] == dict(algorithm="analyze", backend="cpu", input=str(pgm),
                                       warmup="1", repetitions="10")
    assert static["sources"]["schedule"] == "sweep" and static["sources"]["warmup"] == "cli"
    assert static["summary"]["schedule"] == "static" and dynamic["summary"]["schedule"] == "dynamic"
    assert static["summary"]["cpu_threads"] == 2 and static["summary"]["chunk_size"] == 4096
    args = ("benchmark", "--replay", path, "--output")
    repeat = work / "repeat"
    call(*args, repeat)
    before, after = [evidence.inspect_campaign(lambda n: (work / n).read_bytes(), d.name, {"source": "local"})
                     for d in (original, repeat)]
    assert after["replay_of"] == {k: before[k] for k in ("run_id", "report_sha256")}
    assert before["run_id"] != after["run_id"] and before["samples"] == after["samples"] == 30
    assert before["exceptions"] == after["exceptions"] and before["omitted"] == after["omitted"]
    call(*args, repeat, expected=2)
    for extra in (("--config", cfg), ("--warmup", "2"), ("--max-cases", "5")):
        call(*args, work / "invalid", *extra, expected=2)
    (original / "config.json").write_bytes(raw + b" ")
    call(*args, work / "invalid", expected=2)
    (original / "config.json").write_bytes(raw)
    broken = json.loads(path.read_bytes())
    broken["cases"][0]["requested"]["warmup"] = "2"
    evidence.write_json(original / "bad.json", broken)
    call("benchmark", "--replay", original / "bad.json", "--output", work / "invalid", expected=2)
    broken = json.loads(path.read_bytes())
    del broken["cases"][0]["measurement"]
    evidence.write_json(original / "bad.json", broken)
    call("benchmark", "--replay", original / "bad.json", "--output", work / "invalid", expected=2)
    assert not (work / "invalid").exists()

    # Change one pixel, retaining dimensions, path and header.
    pgm.write_bytes(pgm.read_bytes()[:-1] + bytes([pgm.read_bytes()[-1] ^ 1]))
    call(*args, work / "changed", expected=3)
    changed = json.loads((work / "changed/report.json").read_bytes())
    assert changed["totals"]["mismatch"] == 3 and not changed["figures"]
    assert all(r["summary"] is None for r in changed["cases"])
    samples = repeat / "samples.csv"
    samples.write_bytes(samples.read_bytes().splitlines(keepends=True)[0])
    rejects(evidence.inspect_campaign, lambda n: (work / n).read_bytes(), repeat.name, {"source": "local"})


def diagnostics(work):
    inputs = evidence.read_inputs()
    assert "scripts/evidence.py" in inputs and "tests/integration/replay.py" in inputs
    assert all(f.split("/")[0] not in {"build", "results", "documents", ".git"} for f in inputs)
    assert evidence.pack_sources(inputs) == evidence.pack_sources(dict(reversed(list(inputs.items()))))
    xml = "<testsuite>" + "".join(f'<testcase name="{name}" status="run"/>' for name in evidence.CUDA_TESTS)
    xml = xml.replace('name="cuda.multi_gpu" status="run"/>',
                      'name="cuda.multi_gpu" status="notrun"><skipped/></testcase>') + "</testsuite>"
    assert evidence.test_results(xml, "cuda") == {"passed": 5, "skipped": ["cuda.multi_gpu"]}
    rejects(evidence.test_results, xml.replace("cuda.batch", "cuda.agreement"), "cuda")
    rejects(evidence.test_results, xml.replace("<skipped/>", "<failure/>"), "cuda")
    folder = work / "partial"
    folder.mkdir()
    (folder / "build-cpu.log").write_text("interrupted")
    partial = evidence.package(folder, {"run_id": folder.name, "missing": ["tests-cpu.xml"]}, set())
    with zipfile.ZipFile(partial) as archive:
        assert archive.read("build-cpu.log") == b"interrupted"
        assert not json.loads(archive.read("export.json"))["complete"]
    rejects(evidence.verify, partial)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=CLI.parent) as temp:
        replay(Path(temp))
        diagnostics(Path(temp))
