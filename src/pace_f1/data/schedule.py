"""Event-schedule inspection.

Never assume FP2/FP3 exist: the schedule is the single source of truth for
which sessions an event actually has (README §3).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import fastf1
import pandas as pd

from pace_f1.settings import SESSION_NAME_TO_ID


@dataclass(frozen=True)
class SessionRef:
    year: int
    round: int
    event_name: str
    event_format: str
    session_id: str  # canonical: FP1/FP2/FP3/Q/SQ/SS/S/R
    session_name: str
    date_utc: datetime | None

    @property
    def key(self) -> str:
        return f"{self.year}_{self.round:02d}_{self.session_id}"


def get_schedule(year: int) -> pd.DataFrame:
    """Return the official event schedule for a year, excluding testing."""
    schedule = fastf1.get_event_schedule(year, include_testing=False)
    return schedule


def iter_sessions(
    years: list[int],
    sessions: list[str] | None = None,
    past_only: bool = True,
) -> list[SessionRef]:
    """Enumerate real sessions from event schedules.

    sessions: optional filter of canonical session ids.
    past_only: only sessions whose scheduled UTC start is in the past.
    """
    now = datetime.now(UTC)
    refs: list[SessionRef] = []
    for year in years:
        schedule = get_schedule(year)
        for _, event in schedule.iterrows():
            for i in range(1, 6):
                name = event.get(f"Session{i}")
                if not isinstance(name, str) or not name:
                    continue
                session_id = SESSION_NAME_TO_ID.get(name)
                if session_id is None:
                    continue
                if sessions and session_id not in sessions:
                    continue
                date = event.get(f"Session{i}DateUtc")
                date_utc = None
                if isinstance(date, pd.Timestamp) and not pd.isna(date):
                    date_utc = date.to_pydatetime().replace(tzinfo=UTC)
                if past_only and (date_utc is None or date_utc > now):
                    continue
                refs.append(
                    SessionRef(
                        year=year,
                        round=int(event["RoundNumber"]),
                        event_name=str(event["EventName"]),
                        event_format=str(event["EventFormat"]),
                        session_id=session_id,
                        session_name=name,
                        date_utc=date_utc,
                    )
                )
    return refs
