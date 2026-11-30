"""session.py 규칙 테스트 (이전 프로토타입 tests/eye_session.test.mjs에서 옮김).

실행: python -m unittest discover -s tests
시각은 밀리초로 적고 초로 바꿔 넣는다. 관측 간격 100ms 기준이라 max_gap_s=0.21을 쓴다.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from session import EyeSession  # noqa: E402


def new():
    return EyeSession(max_gap_s=0.21)


def up(s, state, ms):
    return s.update(state, ms / 1000)


def exercise(s, start, duration, interval=75):
    """start-1ms에 뜸, duration 동안 감음, 마지막 시각에 다시 뜸."""
    up(s, "open", start - 1)
    for dt in range(0, duration, interval):
        up(s, "closed", start + dt)
    return up(s, "open", start + duration)


class TestEyeSession(unittest.TestCase):
    def test_reopening_after_durations(self):
        for ms in (300, 1000, 1800, 1999, 2000, 2200, 3000, 5000):
            with self.subTest(ms=ms):
                r = exercise(new(), 100, ms)
                self.assertEqual(r["count"], int(ms >= 2000))
                self.assertEqual(r["event"], "success" if ms >= 2000 else "short")

    def test_wait_for_reopening_and_count_once(self):
        s = new()
        up(s, "open", 0)
        for t in range(100, 2301, 100):
            r = up(s, "closed", t)
        self.assertAlmostEqual(r["elapsed"], 2.2)
        self.assertEqual(r["count"], 0)
        self.assertEqual(up(s, "open", 2400)["count"], 1)
        self.assertIsNone(up(s, "open", 2500)["event"])

    def test_loss_gap_or_initial_closed_cannot_succeed(self):
        for reason in ("loss", "gap", "initial"):
            with self.subTest(reason=reason):
                s = new()
                if reason != "initial":
                    up(s, "open", 1)
                for t in range(100, 2001, 100):
                    up(s, "closed", t)
                if reason == "loss":
                    self.assertEqual(up(s, "unknown", 2050)["event"], "lost")
                for t in range(2400 if reason == "gap" else 2100, 5001, 100):
                    up(s, "closed", t)
                self.assertEqual(up(s, "open", 5100)["count"], 0)

    def test_five_successes_complete_once_and_failures_keep_progress(self):
        s = new()
        for i in range(5):
            base = i * 9000 + 100
            r = exercise(s, base, 2000)
            self.assertEqual(r["count"], i + 1)
            self.assertEqual(r["completed"], i == 4)
            self.assertEqual(r["event"], "complete" if i == 4 else "success")
            self.assertEqual(exercise(s, base + 3000, 300)["count"], i + 1)
        self.assertIsNone(exercise(s, 50000, 5000)["event"])

    def test_fractional_timestamps_at_two_seconds(self):
        s = new()
        up(s, "open", 0)
        for i in range(101, 2000101, 100000):
            s.update("closed", i / 1e6)
        self.assertEqual(s.update("open", 2000101 / 1e6)["event"], "success")

    def test_sustained_wink_never_starts_timer(self):
        s = new()
        up(s, "open", 0)
        for t in range(100, 3201, 100):
            r = up(s, "mixed", t)
            self.assertEqual(r["elapsed"], 0)
            self.assertEqual(r["count"], 0)
        self.assertEqual(up(s, "closed", 3300)["elapsed"], 0)
        for t in range(3400, 5001, 100):
            up(s, "closed", t)
        self.assertEqual(up(s, "open", 5100)["event"], "short")

    def test_first_reopening_stops_clock_and_both_must_reopen(self):
        for duration in (1800, 2000, 2200):
            with self.subTest(duration=duration):
                s = new()
                up(s, "open", 0)
                for t in range(100, 100 + duration, 100):
                    up(s, "closed", t)
                for t in range(100 + duration, 1000 + duration, 100):
                    self.assertEqual(up(s, "mixed", t)["count"], 0)
                self.assertEqual(up(s, "open", 1000 + duration)["count"], int(duration >= 2000))
                self.assertIsNone(up(s, "open", 1100 + duration)["event"])

    def test_two_short_holds_separated_by_wink_do_not_add_up(self):
        s = new()
        up(s, "open", 0)
        for t in range(100, 1201, 100):
            up(s, "closed", t)
        up(s, "mixed", 1300)
        for t in range(1400, 2501, 100):
            up(s, "closed", t)
        self.assertEqual(up(s, "open", 2600)["count"], 0)

    def test_lone_closed_prediction_during_wink_shows_no_timer(self):
        s = new()
        up(s, "open", 0)
        up(s, "mixed", 100)
        self.assertEqual(up(s, "closed", 200)["state"], "mixed")
        self.assertEqual(up(s, "mixed", 300)["elapsed"], 0)
        self.assertIsNone(up(s, "open", 400)["event"])
        up(s, "closed", 500)
        confirmed = up(s, "closed", 600)
        self.assertEqual(confirmed["state"], "closed")
        self.assertAlmostEqual(confirmed["elapsed"], 0.1)

    def test_losing_face_or_gap_while_waiting_for_both_eyes_cancels(self):
        for loss in ("unknown", "gap"):
            with self.subTest(loss=loss):
                s = new()
                up(s, "open", 0)
                for t in range(100, 2201, 100):
                    up(s, "closed", t)
                up(s, "mixed", 2300)
                if loss == "unknown":
                    up(s, "unknown", 2390)
                self.assertEqual(up(s, "open", 2450 if loss == "unknown" else 2600)["count"], 0)

    def test_last_hold_reports_duration(self):
        r = exercise(new(), 100, 2400, interval=100)
        self.assertAlmostEqual(r["last_hold"], 2.4)

    def test_default_gap_allows_slow_models(self):
        """기본 max_gap_s=0.5: 초당 3~4프레임인 무거운 모델도 시도가 취소되지 않는다."""
        s = EyeSession()
        s.update("open", 0.0)
        t = 0.3
        while t < 2.6:
            s.update("closed", t)
            t += 0.3
        self.assertEqual(s.update("open", 2.7)["count"], 1)


if __name__ == "__main__":
    unittest.main()
