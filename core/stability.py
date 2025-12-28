# stability.py
from collections import deque, Counter
from dataclasses import dataclass

@dataclass
class StabilityStats:
    stable_count: int
    confidence: float  # 0..1

class CountStabilizer:
    def __init__(self, window: int = 15):
        self.window = max(5, int(window))
        self.buf = deque(maxlen=self.window)

    def update(self, count: int) -> StabilityStats:
        self.buf.append(int(count))

        if not self.buf:
            return StabilityStats(0, 0.0)

        c = Counter(self.buf)
        stable_count, freq = c.most_common(1)[0]
        confidence = freq / len(self.buf)
        return StabilityStats(stable_count=stable_count, confidence=float(confidence))