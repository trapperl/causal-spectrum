"""Only a quick launch is valid. All other terminal states stop the check."""
from contextlib import redirect_stderr
import io
import signal
import unittest
from unittest.mock import Mock, patch

from . import job
from .fit import Unsupported


class JobTests(unittest.TestCase):
    def test_no_full_resume_or_extended_clock(self):
        base = ["job", "--pin", "a"*40, "--out", "runs/181-shared"]
        with patch.object(job.guard, "preflight") as preflight, redirect_stderr(io.StringIO()):
            for options in (["--seconds", "30"], ["--quick"], ["--quick", "--seconds", "0"],
                            ["--quick", "--seconds", "1801"], ["--quick", "--seconds", "9",
                             "--continue"], ["--quick", "--owner-approved", "--seconds", "30"]):
                with patch("sys.argv", base+options), self.assertRaises(SystemExit):
                    job.main()
            preflight.assert_not_called()

    def test_time_cap_includes_startup_and_earlier_runs(self):
        for seconds, prior, expected in ((1200, 750, 1190.), (1200, 21500, 90.)):
            record = Mock(start=100., m=dict(prior_s=prior), finished=False)
            with patch.object(job, "_run") as run, patch.object(job.signal, "signal"), \
                    patch.object(job.signal, "setitimer") as timer, \
                    patch.object(job.time, "monotonic", return_value=110.):
                self.assertEqual(job.launch(record, seconds), 0)
                run.assert_called_once_with(record)
                self.assertEqual(timer.call_args_list[0].args, (signal.ITIMER_REAL, expected))
                self.assertEqual(timer.call_args.args, (signal.ITIMER_REAL, 0))
                record.save.assert_called_once_with("checked")
                record.close.assert_called_once()

    def test_stops_keep_local_result_and_suppress_private_text(self):
        for exc, state in ((TimeoutError(), "time_stop"), (RuntimeError("private"), "failed"),
                           (Unsupported(dict(empty_rows=1)), "inconclusive")):
            record = Mock(start=100., m=dict(prior_s=750., final=dict(completed=True)),
                          finished=False)
            with patch.object(job, "_run", side_effect=exc), patch.object(job.signal, "signal"), \
                    patch.object(job.signal, "setitimer"), \
                    patch.object(job.time, "monotonic", return_value=110.):
                self.assertNotEqual(job.launch(record, 1200), 0)
                self.assertTrue(record.m["final"]["completed"])
                self.assertNotIn("private", str(record.m))
                record.save.assert_called_once_with(state)
                record.close.assert_called_once()

    def test_early_timeout(self):
        record = Mock(start=100., m=dict(prior_s=750.), finished=False)
        with patch.object(job, "_run") as run, patch.object(job.signal, "signal"), \
                patch.object(job.signal, "setitimer"), \
                patch.object(job.time, "monotonic", return_value=110.):
            self.assertEqual(job.launch(record, 5), 1)
            run.assert_not_called()
            record.save.assert_called_once_with("time_stop")
