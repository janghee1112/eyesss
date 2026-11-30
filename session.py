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
    4. 양쪽 눈을 모두 뜬 순간, 가장 길게 감은 구간이 2초 이상이면 1회 성공.
    5. 얼굴을 놓치거나 관측이 max_gap_s 넘게 끊기면 진행 중인 시도를 취소한다.
    6. 5회를 채우면 더 이상 세지 않는다.
"""

HOLD_S = 2.0
TARGET = 5
MAX_GAP_S = 0.5
STATES = ("open", "closed", "mixed", "unknown")


class EyeSession:
    def __init__(self, hold_s=HOLD_S, target=TARGET, max_gap_s=MAX_GAP_S):
        self.hold_s = hold_s
        self.target = target
        self.max_gap_s = max_gap_s
        self.count = 0
        self.armed = False          # 눈 뜬 상태를 본 뒤에만 True
        self.pending_closed = None  # 첫 양눈 감음 관측 시각 (확정 대기)
        self.closed_at = None       # 확정된 감음 시작 시각
        self.longest = None         # 이번 시도에서 가장 길게 감은 시간
        self.last_hold = None       # 마지막으로 판정한 시도의 감은 시간
        self.last = None            # 마지막 관측 시각
        self.state = "unknown"

    def snapshot(self, event=None):
        elapsed = 0.0 if self.closed_at is None else self.last - self.closed_at
        return {
            "state": self.state,
            "elapsed": elapsed,
            "count": self.count,
            "completed": self.count >= self.target,
            "needs_open": not self.armed and self.state == "closed",
            "event": event,
            "last_hold": self.last_hold,
        }

    def _end_hold(self, t):
        held = t - self.closed_at
        self.longest = max(self.longest or 0.0, held)
        self.closed_at = None

    def reset(self):
        self.__init__(self.hold_s, self.target, self.max_gap_s)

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
        if gap or state == "unknown":
            if self.closed_at is not None or self.longest is not None:
                event = "lost"
            self.armed = False
            self.pending_closed = None
            self.closed_at = None
            self.longest = None
        self.last = t

        if state == "closed" and self.armed and self.closed_at is None:
            if self.pending_closed is None:
                self.pending_closed = t
                return self.snapshot()
            self.closed_at = self.pending_closed  # 연속 두 번 확인 → 첫 관측부터 잰다
        self.pending_closed = None
        self.state = state

        if state != "closed" and self.closed_at is not None:
            self._end_hold(t)  # 한쪽이라도 뜨면 감은 구간 종료

        if state == "open":
            if self.longest is not None:
                self.last_hold = self.longest
                # 부동소수 오차로 1.9999999초가 되는 것을 막기 위해 마이크로초로 비교
                if round(self.longest * 1e6) >= round(self.hold_s * 1e6):
                    self.count += 1
                    event = "complete" if self.count >= self.target else "success"
                else:
                    event = "short"
            self.longest = None
            self.armed = True
        return self.snapshot(event)
