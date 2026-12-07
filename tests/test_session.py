"""session.py 규칙 테스트 (이전 프로토타입 tests/eye_session.test.mjs에서 옮기고, 오판 봐주기 규칙을 더함).

실행: python -m unittest discover -s tests
시각은 밀리초로 적고 초로 바꿔 넣는다. 관측 간격 100ms 기준이라 max_gap_s=0.21을 쓴다.
감는 도중의 '뜸'은 0.3초(grace) 동안 이어져야 확정되므로, 뜨는 동작은 reopen()으로 0.4초간 넣는다.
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


def reopen(s, start, duration=400, step=100):
    """start 부터 duration 동안 두 눈 뜸을 넣고, 이벤트가 처음 나온 상태(없으면 마지막)를 돌려준다."""
    found = r = None
    for dt in range(0, duration + 1, step):
        r = up(s, "open", start + dt)
        if r["event"] and found is None:
            found = r
    return found or r


def exercise(s, start, duration, interval=75):
    """start-1ms 에 뜸, duration 동안 감음, start+duration 부터 다시 뜸."""
    up(s, "open", start - 1)
    for dt in range(0, duration, interval):
        up(s, "closed", start + dt)
    return reopen(s, start + duration)


class TestEyeSession(unittest.TestCase):
    # ---------- 기본 규칙 ----------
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
        self.assertEqual(reopen(s, 2400)["count"], 1)
        self.assertIsNone(up(s, "open", 2900)["event"])

    def test_loss_gap_or_initial_closed_cannot_succeed(self):
        for reason in ("loss", "gap", "initial"):
            with self.subTest(reason=reason):
                s = new()
                if reason != "initial":
                    up(s, "open", 1)
                for t in range(100, 2001, 100):
                    up(s, "closed", t)
                resume = 2100
                if reason == "loss":  # 0.3초 넘게 얼굴 없음 = 화면 밖
                    events = [up(s, "unknown", t)["event"] for t in range(2050, 2451, 100)]
                    self.assertIn("lost", events)
                    resume = 2500
                if reason == "gap":
                    resume = 2400
                for t in range(resume, 5001, 100):
                    up(s, "closed", t)
                self.assertEqual(reopen(s, 5100)["count"], 0)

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
        events = [s.update("open", (2000101 + k * 100000) / 1e6)["event"] for k in range(5)]
        self.assertIn("success", events)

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
        self.assertEqual(reopen(s, 5100)["event"], "short")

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

    def test_two_short_holds_separated_by_real_wink_do_not_add_up(self):
        """0.3초 넘는 진짜 윙크로 나뉜 짧은 감음 두 번은 더하지 않는다."""
        s = new()
        up(s, "open", 0)
        for t in range(100, 1201, 100):
            up(s, "closed", t)
        for t in range(1300, 1701, 100):
            up(s, "mixed", t)
        for t in range(1800, 2901, 100):
            up(s, "closed", t)
        self.assertEqual(reopen(s, 3000)["count"], 0)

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
                    for t in range(2390, 2791, 100):
                        up(s, "unknown", t)
                    self.assertEqual(reopen(s, 2850)["count"], 0)
                else:
                    self.assertEqual(reopen(s, 2600)["count"], 0)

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
        events = [s.update("open", 2.7)["event"], s.update("open", 3.0)["event"]]
        self.assertIn("success", events)
        self.assertEqual(s.count, 1)

    # ---------- 한쪽 눈 ----------
    def test_one_eye_open_after_two_seconds_waits_for_both(self):
        """2초 이상 감은 뒤 한쪽 눈만 뜨면 '성공 대기', 두 눈을 다 떠야 1회."""
        s = new()
        up(s, "open", 0)
        for t in range(100, 2401, 100):
            up(s, "closed", t)
        for t in range(2500, 2801, 100):
            r = up(s, "mixed", t)
        self.assertTrue(r["awaiting_open"])
        self.assertEqual(r["count"], 0)
        self.assertEqual(r["elapsed"], 0)
        r = up(s, "open", 2900)
        self.assertEqual((r["count"], r["event"]), (1, "success"))
        self.assertFalse(r["awaiting_open"])

    def test_one_eye_open_before_two_seconds_is_not_awaiting(self):
        s = new()
        up(s, "open", 0)
        for t in range(100, 1501, 100):
            up(s, "closed", t)
        for t in range(1600, 1901, 100):
            r = up(s, "mixed", t)
        self.assertFalse(r["awaiting_open"])
        self.assertEqual(up(s, "open", 2000)["event"], "short")

    # ---------- 짧은 오판 봐주기 (0.3초 미만) ----------
    def test_brief_one_eye_misread_during_hold_is_ignored(self):
        """감는 도중 0.1초 동안 한쪽 눈이 뜬 것으로 오판돼도 타이머는 이어진다."""
        s = new()
        up(s, "open", 0)
        for t in range(100, 1201, 100):
            up(s, "closed", t)
        up(s, "mixed", 1300)
        for t in range(1400, 2501, 100):
            r = up(s, "closed", t)
        self.assertAlmostEqual(r["elapsed"], 2.4)
        self.assertEqual(reopen(s, 2600)["event"], "success")

    def test_brief_face_loss_during_hold_is_ignored(self):
        """어두운 곳에서 0.1초 동안 얼굴을 못 찾아도 시도는 취소되지 않는다."""
        s = new()
        up(s, "open", 0)
        for t in range(100, 1201, 100):
            up(s, "closed", t)
        self.assertIsNone(up(s, "unknown", 1300)["event"])
        for t in range(1400, 2501, 100):
            up(s, "closed", t)
        self.assertEqual(reopen(s, 2600)["event"], "success")

    def test_single_false_open_frame_neither_counts_early_nor_twice(self):
        """감고 있는데 한 프레임만 두 눈 뜸으로 오판 → 그때 세지 않고, 끝나고 1회만 센다."""
        s = new()
        up(s, "open", 0)
        events = []
        for t in range(100, 3001, 100):
            events.append(up(s, "open" if t == 2500 else "closed", t)["event"])
        self.assertEqual([e for e in events if e], [])
        r = reopen(s, 3100)
        self.assertEqual((r["event"], r["count"]), ("success", 1))
        self.assertAlmostEqual(r["last_hold"], 3.0)

    def test_elapsed_freezes_while_checking_a_misread(self):
        """오판 확인 중(0.3초 미만)에는 감은 시간이 늘지 않는다."""
        s = new()
        up(s, "open", 0)
        for t in range(100, 1901, 100):
            up(s, "closed", t)
        r1 = up(s, "open", 2000)
        r2 = up(s, "open", 2100)
        self.assertAlmostEqual(r1["elapsed"], 1.9)
        self.assertAlmostEqual(r2["elapsed"], 1.9)


if __name__ == "__main__":
    unittest.main()
