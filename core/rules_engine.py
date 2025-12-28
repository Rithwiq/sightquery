# rules_engine.py
from dataclasses import dataclass
import time

@dataclass
class Rule:
    id: int
    color: str
    condition: str  # "appears" | "disappears" | "count_gt" | "count_eq0"
    threshold: int | None
    region: str | None
    created_ts: float

@dataclass
class RuleEvent:
    ts: float
    rule_id: int
    message: str
    severity: str  # "info" | "warn"

class RulesEngine:
    def __init__(self, cooldown_s: float = 2.0):
        self.rules: list[Rule] = []
        self.next_id = 1
        self.cooldown_s = cooldown_s
        self._last_fire: dict[int, float] = {}
        self._prev_present: dict[tuple, bool] = {}

    def clear(self):
        self.rules.clear()
        self._last_fire.clear()
        self._prev_present.clear()

    def add_rule(self, color: str, condition: str, threshold: int | None = None, region: str | None = None) -> Rule:
        r = Rule(
            id=self.next_id,
            color=color,
            condition=condition,
            threshold=threshold,
            region=region,
            created_ts=time.time(),
        )
        self.next_id += 1
        self.rules.append(r)
        return r

    def evaluate(self, color: str, region: str | None, present: bool, count: int) -> list[RuleEvent]:
        now = time.time()
        events: list[RuleEvent] = []

        for r in self.rules:
            if r.color != color:
                continue
            if r.region != region:
                continue

            # Cooldown
            last = self._last_fire.get(r.id, 0.0)
            if (now - last) < self.cooldown_s:
                continue

            key = (r.color, r.region, r.id)
            prev = self._prev_present.get(key, False)

            fired = False
            msg = ""
            sev = "info"

            if r.condition == "appears":
                if present and not prev:
                    fired = True
                    msg = f"Rule {r.id}: {r.color} appeared" + (f" in {r.region}" if r.region else "")
                    sev = "warn"
            elif r.condition == "disappears":
                if (not present) and prev:
                    fired = True
                    msg = f"Rule {r.id}: {r.color} disappeared" + (f" in {r.region}" if r.region else "")
                    sev = "warn"
            elif r.condition == "count_gt":
                th = int(r.threshold or 0)
                if count > th:
                    fired = True
                    msg = f"Rule {r.id}: {r.color} count > {th} (now {count})" + (f" in {r.region}" if r.region else "")
                    sev = "warn"
            elif r.condition == "count_eq0":
                if count == 0:
                    fired = True
                    msg = f"Rule {r.id}: no {r.color} visible" + (f" in {r.region}" if r.region else "")
                    sev = "warn"

            self._prev_present[key] = present

            if fired:
                self._last_fire[r.id] = now
                events.append(RuleEvent(ts=now, rule_id=r.id, message=msg, severity=sev))

        return events