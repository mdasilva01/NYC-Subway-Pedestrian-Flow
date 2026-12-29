"""
Scheduled NYC public school closures, January 2023 to December 2026.

September 2025 on: schools.nyc.gov calendars for 2025-26 and 2026-27. Before
that the official pages are gone; the dates were checked against student fares
at 7 am, which fall to under a third of normal on every one of them. Only
closures known in advance are listed: snow days (2024-02-13) are left out, as
are days when only some grades are off. Election Day counts, remote or not.
"""
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

SUMMER = [("2023-06-28", "2023-09-06"), ("2024-06-27", "2024-09-04"),
          ("2025-06-27", "2025-09-03"), ("2026-06-27", "2026-09-09")]
CLOSED = [
    ("2023-01-02",), ("2023-01-16",), ("2023-02-20", "2023-02-24"), ("2023-04-06", "2023-04-14"), ("2023-04-21",),
    ("2023-05-29",), ("2023-06-08", "2023-06-09"), ("2023-06-19",),
    ("2023-09-25",), ("2023-10-09",), ("2023-11-07",), ("2023-11-23", "2023-11-24"), ("2023-12-25", "2024-01-01"),
    ("2024-01-15",), ("2024-02-19", "2024-02-23"), ("2024-03-29", "2024-04-01"), ("2024-04-10",),
    ("2024-04-22", "2024-04-30"), ("2024-05-27",), ("2024-06-06",), ("2024-06-17",), ("2024-06-19",),
    ("2024-10-03", "2024-10-04"), ("2024-10-14",), ("2024-11-01",), ("2024-11-05",), ("2024-11-11",),
    ("2024-11-28", "2024-11-29"), ("2024-12-23", "2025-01-01"),
    ("2025-01-20",), ("2025-01-29",), ("2025-02-17", "2025-02-21"), ("2025-03-31",), ("2025-04-14", "2025-04-18"),
    ("2025-05-26",), ("2025-06-05",), ("2025-06-19",),
    ("2025-09-23", "2025-09-24"), ("2025-10-02",), ("2025-10-13",), ("2025-10-20",), ("2025-11-04",), ("2025-11-11",),
    ("2025-11-27", "2025-11-28"), ("2025-12-24", "2026-01-02"),
    ("2026-01-19",), ("2026-02-16", "2026-02-20"), ("2026-03-20",), ("2026-04-02", "2026-04-10"), ("2026-05-25",),
    ("2026-05-27",), ("2026-06-04",), ("2026-06-19",),
    ("2026-09-21",), ("2026-10-12",), ("2026-11-03",), ("2026-11-11",), ("2026-11-26", "2026-11-27"),
    ("2026-12-24", "2027-01-01"),
]
SCHOOL, CLOSED_DAY, SUMMER_DAY, HOLIDAY, SATURDAY, SUNDAY = range(6)


def day_types(days):
    """One of the six kinds above for each day in a DatetimeIndex of midnights."""
    span = lambda ranges: {d for r in ranges for d in pd.date_range(r[0], r[-1])}
    summer, closed = span(SUMMER), span(CLOSED)
    federal = set(USFederalHolidayCalendar().holidays("2022-12-01", "2027-02-01"))
    kind = lambda d: (SATURDAY if d.dayofweek == 5 else SUNDAY if d.dayofweek == 6 else HOLIDAY if d in federal
                      else SUMMER_DAY if d in summer else CLOSED_DAY if d in closed else SCHOOL)
    return [kind(d) for d in days]
