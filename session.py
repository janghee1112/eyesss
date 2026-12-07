"""'눈을 2초 이상 감았다 뜨기' 횟수를 세는 규칙.

이전 macOS 프로토타입의 session.js 규칙을 파이썬으로 옮겼다. 모델이 프레임마다
양쪽 눈 상태를 내면, 이 클래스가 시간 순서로 받아 성공 횟수를 센다.

state 값
    "open"    양쪽 눈 모두 뜸
    "closed"  양쪽 눈 모두 감음
    "mixed"   한쪽 눈만 감음 (윙크)
    "unknown" 얼굴·눈을 찾지 못함

규칙
    1. 눈을 뜬 상태를 한 번 본 뒤에만 시작한다(처음부터 감고 있던 시간은 세지 않음).
    2. 양쪽 눈 감음이 연속 두 번 관측되면 확정하고, 첫 관측 시각부터 시간을 잰다.
    3. 한쪽 눈이라도 다시 뜨면 감은 시간을 끝낸다. 짧은 구간 두 개를 더하지 않는다.
       단, 감는 도중 grace_s(0.3초)보다 짧게 나온 '뜸·한쪽 뜸·얼굴 없음'은 오판으로 보고 무시한다.
       0.3초 넘게 이어지면 진짜로 본 것으로 판정하고, 감은 시간은 처음 뜬 순간까지만 센다.
    4. 양쪽 눈을 모두 뜬 것이 확인되면, 가장 길게 감은 구간이 2초 이상일 때 1회 성공.
    5. 얼굴을 0.3초 넘게 놓치거나(화면 밖) 관측이 max_gap_s 넘게 끊기면 진행 중인 시도를 취소한다.
    6. 5회를 채우면 더 이상 세지 않는다.
"""

HOLD_S = 2.0
TARGET = 5
MAX_GAP_S = 0.5
GRACE_S = 0.3  # 감는 도중 이보다 짧은 '뜸·한쪽 뜸·얼굴 없음'은 오판으로 보고 무시한다
STATES = ("open", "closed", "mixed", "unknown")


class EyeSession:
    def __init__(self, hold_s=HOLD_S, target=TARGET, max_gap_s=MAX_GAP_S, grace_s=GRACE_S):
        self.hold_s = hold_s
        self.target = target
        self.max_gap_s = max_gap_s
        self.grace_s = grace_s
        self.count = 0
        self.armed = False          # 눈 뜬 상태를 본 뒤에만 True
        self.pending_closed = None  # 첫 양눈 감음 관측 시각 (확정 대기)
        self.closed_at = None       # 확정된 감음 시작 시각
        self.uncertain_since = None  # 감는 도중 '감음이 아닌' 관측이 처음 나온 시각 (오판 확인 중)
        self.longest = None         # 이번 시도에서 가장 길게 감은 시간
        self.last_hold = None       # 마지막으로 판정한 시도의 감은 시간
        self.last = None            # 마지막 관측 시각
        self.state = "unknown"

    def _long_enough(self, seconds):
        # 부동소수 오차로 1.9999999초가 되는 것을 막기 위해 마이크로초로 비교
        return round(seconds * 1e6) >= round(self.hold_s * 1e6)

    def snapshot(self, event=None):
        # 오판 확인 중에는 시간을 멈춰 둔다 (진짜로 떴다면 처음 뜬 순간이 끝이므로)
        until = self.uncertain_since if self.uncertain_since is not None else self.last
        elapsed = 0.0 if self.closed_at is None else until - self.closed_at
        return {
            "state": self.state,
            "elapsed": elapsed,
            "count": self.count,
            "completed": self.count >= self.target,
            "needs_open": not self.armed and self.state == "closed",
            # 이미 2초 이상 감았고 한쪽 눈만 뜬 상태: 나머지 눈까지 뜨면 1회 성공
            "awaiting_open": self.longest is not None and self._long_enough(self.longest),
            "event": event,
            "last_hold": self.last_hold,
        }

    def _end_hold(self, t):
        held = t - self.closed_at
        self.longest = max(self.longest or 0.0, held)
        self.closed_at = None

    def _cancel(self):
        """얼굴을 놓침 → 진행 중인 시도를 버리고, 눈 뜬 모습을 다시 봐야 시작한다."""
        event = "lost" if self.closed_at is not None or self.longest is not None else None
        self.armed = False
        self.pending_closed = None
        self.closed_at = None
        self.uncertain_since = None
        self.longest = None
        return event

    def reset(self):
        self.__init__(self.hold_s, self.target, self.max_gap_s, self.grace_s)

    def update(self, state, t):
        """state: STATES 중 하나, t: 관측 시각(초). 이벤트가 담긴 상태 사전을 돌려준다.

        event: None | "success" | "complete" | "short"(2초 미만) | "lost"(취소)
        """
        if state not in STATES:
            raise ValueError(f"알 수 없는 상태: {state}")
        if self.count >= self.target:
            return self.snapshot()
        if self.last is not None and t < self.last:
            return self.snapshot()  # 순서가 뒤바뀐 프레임은 무시
        if self.last is not None and t == self.last and state != "unknown":
            return self.snapshot()

        event = None
        gap = self.last is not None and t - self.last > self.max_gap_s
        self.last = t
        if gap:  # 관측이 오래 끊김 → 취소
            event = self._cancel()

        # 짧은 오판 봐주기: 지킬 시도가 있을 때(감는 중, 또는 2초 채우고 대기 중 얼굴 없음)
        protecting = self.closed_at is not None or self.longest is not None
        if protecting and state != "closed" and (self.closed_at is not None or state == "unknown"):
            if self.uncertain_since is None:
                self.uncertain_since = t
            if t - self.uncertain_since < self.grace_s - 1e-9:  # 1e-9: 부동소수 오차(0.2999…) 보정
                return self.snapshot(event)  # 아직 오판일 수 있음 → 판정 보류
            since, self.uncertain_since = self.uncertain_since, None
            if state == "unknown":
                event = self._cancel()  # 0.3초 넘게 얼굴 없음 = 화면 밖 → 다시 해야 함
            elif self.closed_at is not None:
                self._end_hold(since)  # 진짜로 떴다 → 처음 뜬 순간에 감은 구간 종료
        else:
            self.uncertain_since = None  # 다시 감음이 보였다 → 오판이었으므로 이어서 잰다
            if state == "unknown":
                event = self._cancel() or event

        if state == "closed" and self.armed and self.closed_at is None:
            if self.pending_closed is None:
                self.pending_closed = t
                return self.snapshot(event)
            self.closed_at = self.pending_closed  # 연속 두 번 확인 → 첫 관측부터 잰다
        self.pending_closed = None
        self.state = state

        if state != "closed" and self.closed_at is not None:
            self._end_hold(t)  # 한쪽이라도 뜨면 감은 구간 종료

        if state == "open":
            if self.longest is not None:
                self.last_hold = self.longest
                if self._long_enough(self.longest):
                    self.count += 1
                    event = "complete" if self.count >= self.target else "success"
                else:
                    event = "short"
            self.longest = None
            self.armed = True
        return self.snapshot(event)
