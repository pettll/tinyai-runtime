import json
import re
import time
from tinyai.metrics import (
    RuntimeInfo,
    Timer,
    Timing,
    cpu_count,
    git_commit,
    peak_rss_bytes,
    runtime_info,
    total_ram_bytes,
)

def test_timer_records_non_negative_elapsed():
    with Timer() as timer:
        pass
    assert timer.elapsed_seconds >= 0

def test_timer_records_elapsed_time():
    with Timer() as timer:
        time.sleep(0.01)
    assert timer.elapsed_seconds >= 0.01

def test_timing_milliseconds_equals_elapsed_seconds_times_1000():
    timing = Timing(elapsed_seconds=1.5)
    assert timing.milliseconds == 1500.0

    timing = Timing(elapsed_seconds=0.001)
    assert timing.milliseconds == 1.0

def test_peak_rss_is_plausible_and_never_decreases():
    first = peak_rss_bytes()
    # A Python interpreter always holds more than one megabyte and less than a terabyte.
    assert 1_000_000 < first < 1_000_000_000_000
    ballast = [0] * 2_000_000
    second = peak_rss_bytes()
    assert second >= first
    del ballast

def test_runtime_info_reports_the_benchmark_protocol_fields():
    info = runtime_info()
    assert isinstance(info, RuntimeInfo)
    assert info.platform and info.machine
    assert info.cpu_count == cpu_count() >= 1
    assert re.match(r"^\d+\.\d+", info.python_version)
    assert info.tinyai_version
    assert info.cpu_model is None or isinstance(info.cpu_model, str)
    assert info.numpy_version is None or isinstance(info.numpy_version, str)
    assert info.total_ram_bytes is None or info.total_ram_bytes > 0

def test_runtime_info_is_json_serialisable():
    payload = json.dumps(runtime_info().as_dict())
    assert "python_version" in json.loads(payload)

def test_git_commit_is_a_hash_or_none():
    commit = git_commit()
    assert commit is None or re.fullmatch(r"[0-9a-f]{40}", commit)
    assert git_commit(repo_path="/") is None

def test_total_ram_bytes_is_positive_or_unknown():
    total = total_ram_bytes()
    assert total is None or total > 100_000_000
