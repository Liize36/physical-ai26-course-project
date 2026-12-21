"""Success statistics of state-machine attempt logs (``generate.py --attempt_log``).

The dataset keeps the successful episodes only. The attempt log has one JSON
line per attempt, successful or not, with its start conditions (object
positions, light, wording, collection-profile scenario) and where the state
machine stopped. This module turns one or more logs into success rates, so a
pilot run shows whether a profile's regions are workable before hours of
recording, and the design report can quote the numbers.

Standard library only: it runs in the simulator environment right after a
session (``scripts/toy_blocks/collect.sh`` calls it) and in the general one.

    python scripts/toy_blocks/attempt_stats.py outputs/collection/<name>/attempts_*.jsonl
    python scripts/toy_blocks/attempt_stats.py <logs...> --json outputs/collection/<name>/stats.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Session:
    header: dict
    attempts: list[dict] = field(default_factory=list)
    end: dict | None = None
    source: str = ""

    @property
    def num_envs(self) -> int:
        return int(self.header.get("num_envs") or 1)


def load_sessions(paths: list[str | Path]) -> list[Session]:
    """Sessions of the given attempt logs, in file order (a log may hold several appended sessions)."""
    sessions: list[Session] = []
    for path in paths:
        path = Path(path)
        current: Session | None = None
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    print(f"warning: {path}:{number}: not JSON, skipped (a session killed while writing?)", file=sys.stderr)
                    continue
                kind = record.get("type")
                if kind == "session":
                    current = Session(header=record, source=str(path))
                    sessions.append(current)
                elif kind == "attempt":
                    if current is None:
                        current = Session(header={}, source=str(path))
                        sessions.append(current)
                    current.attempts.append(record)
                elif kind == "end" and current is not None:
                    current.end = record
    return sessions


def _rate(successes: int, attempts: int) -> float | None:
    return successes / attempts if attempts else None


def _group(attempts: list[dict], key) -> dict[str, dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for attempt in attempts:
        groups[str(key(attempt))].append(attempt)
    return {
        name: {"attempts": len(items), "successes": sum(a.get("success", False) for a in items), "rate": _rate(sum(a.get("success", False) for a in items), len(items))}
        for name, items in sorted(groups.items())
    }


def summarize_retries(attempts: list[dict]) -> dict | None:
    """Grasp retries (profile option ``retry_prob``): how often the deliberate miss missed, and how often the
    attempt then succeeded, overall, per block and per kind of miss. None when the log has no retries."""
    planned = [a for a in attempts if a.get("retry_block")]
    if not planned:
        return None
    logged = [a for a in attempts if "retry_block" in a]
    missed = [a for a in planned if a.get("retry_missed")]

    def table(key) -> dict[str, dict]:
        groups: dict[str, list[dict]] = defaultdict(list)
        for attempt in planned:
            groups[str(key(attempt))].append(attempt)
        out = {}
        for name, items in sorted(groups.items()):
            hit = [a for a in items if a.get("retry_missed")]
            ok = sum(bool(a.get("success")) for a in hit)
            out[name] = {"planned": len(items), "missed": len(hit), "recorded": ok, "retry_success_rate": _rate(ok, len(hit))}
        return out

    without = [a for a in logged if not a.get("retry_block")]
    recorded_with = sum(bool(a.get("success")) for a in missed)
    recorded_without = sum(bool(a.get("success")) for a in without)
    return {
        "rounds_share_with_retry": _rate(len(planned), len(logged)),
        "planned": len(planned),
        "missed": len(missed),
        "miss_rate": _rate(len(missed), len(planned)),
        "retry_success_rate": _rate(recorded_with, len(missed)),
        "share_of_recorded_with_retry": _rate(recorded_with, recorded_with + recorded_without),
        "by_block": table(lambda a: a.get("retry_block")),
        "by_miss": table(lambda a: a.get("retry_miss") or "(none)"),
    }


def summarize(sessions: list[Session]) -> dict:
    """Success rates overall, per scenario, per wording, and where the failed attempts stopped."""
    attempts = [a for s in sessions for a in s.attempts]
    successes = sum(bool(a.get("success")) for a in attempts)

    # Wall time: every round of a session has one duration, shared by its num_envs attempts.
    wall_seconds = 0.0
    rounds = 0
    for session in sessions:
        seen = set()
        for attempt in session.attempts:
            key = int(attempt.get("attempt", 0)) - int(attempt.get("env_id", 0))
            if key not in seen:
                seen.add(key)
                wall_seconds += float(attempt.get("seconds") or 0.0)
        rounds += len(seen)

    failed = [a for a in attempts if not a.get("success")]
    stopped = Counter(str(a.get("stopped_at") or "unknown") for a in failed)
    reasons = Counter(str(a.get("abort_reason") or "ran_to_end") for a in failed)
    steps = [int(a["steps"]) for a in attempts if a.get("success") and a.get("steps")]

    return {
        "sessions": len(sessions),
        "attempts": len(attempts),
        "successes": successes,
        "success_rate": _rate(successes, len(attempts)),
        "rounds": rounds,
        "wall_hours": wall_seconds / 3600.0,
        "successes_per_hour": successes / (wall_seconds / 3600.0) if wall_seconds > 0 else None,
        "mean_steps_successful": sum(steps) / len(steps) if steps else None,
        "by_scenario": _group(attempts, lambda a: a.get("scenario") or "(no profile)"),
        "by_reference_form": _group(attempts, lambda a: a.get("reference_form") or "(unknown)"),
        "failures_by_reason": dict(reasons.most_common()),
        "failures_stopped_at": dict(stopped.most_common()),
        "unseparated_layouts": sum(int((s.end or {}).get("unseparated_layouts") or 0) for s in sessions),
        "interrupted_sessions": sum(bool((s.end or {}).get("interrupted")) for s in sessions),
        "sessions_without_end": sum(s.end is None for s in sessions),
        "seeds": [s.header.get("seed") for s in sessions],
        "profiles": sorted({(s.header.get("collection_profile") or {}).get("profile", "(none)") for s in sessions}),
        "retries": summarize_retries(attempts),
    }


def _pct(value: float | None) -> str:
    return "  n/a" if value is None else f"{value:6.1%}"


def format_summary(summary: dict) -> str:
    lines = [
        f"Sessions {summary['sessions']}  (profiles {', '.join(summary['profiles'])}; seeds {summary['seeds']})",
        f"Attempts {summary['attempts']}, successes {summary['successes']}, success rate {_pct(summary['success_rate']).strip()}",
    ]
    if summary["successes_per_hour"] is not None:
        lines.append(
            f"Wall time {summary['wall_hours']:.2f} h over {summary['rounds']} rounds -> {summary['successes_per_hour']:.1f} successful episodes per hour"
        )
    if summary["mean_steps_successful"] is not None:
        lines.append(f"Mean length of a successful episode: {summary['mean_steps_successful']:.0f} steps ({summary['mean_steps_successful'] / 60:.1f} s at 60 Hz)")
    lines.append("By scenario:")
    for name, row in summary["by_scenario"].items():
        lines.append(f"  {name:<16} {row['successes']:>5}/{row['attempts']:<5} {_pct(row['rate'])}")
    lines.append("By task wording:")
    for name, row in summary["by_reference_form"].items():
        lines.append(f"  {name:<16} {row['successes']:>5}/{row['attempts']:<5} {_pct(row['rate'])}")
    if summary["failures_by_reason"]:
        lines.append("Failed attempts, by reason: " + ", ".join(f"{k} {v}" for k, v in summary["failures_by_reason"].items()))
        lines.append("Failed attempts, where the state machine was (block:phase): " + ", ".join(f"{k} {v}" for k, v in list(summary["failures_stopped_at"].items())[:8]))
    retries = summary.get("retries")
    if retries:
        lines.append(
            f"Grasp retries: planned in {retries['planned']} attempts ({_pct(retries['rounds_share_with_retry']).strip()} of the attempts); "
            f"the deliberate miss missed in {retries['missed']} ({_pct(retries['miss_rate']).strip()}); "
            f"{_pct(retries['retry_success_rate']).strip()} of those succeeded after the retry"
        )
        lines.append(f"  Share of the recorded episodes that show a retry: {_pct(retries['share_of_recorded_with_retry']).strip()}")
        for title, key in (("  By block", "by_block"), ("  By kind of miss", "by_miss")):
            lines.append(title + " (planned / missed / recorded):")
            for name, row in retries[key].items():
                lines.append(f"    {name:<14} {row['planned']:>5} / {row['missed']:<5} / {row['recorded']:<5} {_pct(row['retry_success_rate'])}")
    if summary["unseparated_layouts"]:
        lines.append(f"WARNING: {summary['unseparated_layouts']} layout(s) could not keep the blocks apart; widen the profile's regions")
    if summary["sessions_without_end"]:
        lines.append(f"WARNING: {summary['sessions_without_end']} session(s) have no end record (killed, not stopped with Ctrl+C?)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("logs", nargs="+", type=Path, help="Attempt logs (.jsonl) written by generate.py --attempt_log.")
    parser.add_argument("--json", type=Path, help="Also write the summary as JSON.")
    args = parser.parse_args(argv)
    missing = [str(p) for p in args.logs if not p.is_file()]
    if missing:
        parser.error(f"not found: {', '.join(missing)}")
    summary = summarize(load_sessions(args.logs))
    print(format_summary(summary))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
