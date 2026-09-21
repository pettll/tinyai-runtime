import time
from tinyai.metrics import Timer, Timing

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
