"""
Report slug/date helpers (ported from Meridian frontend utils.ts).
For consistent report URLs (e.g. briefs by date).
"""

from datetime import datetime, timezone

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
# Abbreviated month names (e.g. Feb, Dec) for parse_slug_to_date
MONTH_ABBREV_TO_FULL = {m[:3]: m for m in MONTH_NAMES}


def format_report_date(dt: datetime) -> dict:
    """Return { month, day, year } in UTC."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return {
        "month": MONTH_NAMES[dt.month - 1],
        "day": dt.day,
        "year": dt.year,
    }


def generate_report_slug(dt: datetime) -> str:
    """e.g. february-26-2025."""
    d = format_report_date(dt)
    return f"{d['month'].lower()}-{d['day']}-{d['year']}"


def ensure_date(date_input: datetime | str | None) -> datetime:
    """Convert to datetime; default to now UTC."""
    if date_input is None:
        return datetime.now(timezone.utc)
    if isinstance(date_input, datetime):
        return date_input
    return datetime.fromisoformat(date_input.replace("Z", "+00:00"))


def parse_slug_to_date(slug: str) -> str | None:
    """Parse Meridian-style slug (e.g. february-26-2025 or feb-26-2025) to yyyy-mm-dd; or return slug if already yyyy-mm-dd."""
    slug = (slug or "").strip()
    if len(slug) == 10 and slug[4] == "-" and slug[7] == "-":
        return slug
    parts = slug.split("-")
    if len(parts) != 3:
        return None
    try:
        month_part, day, year = parts[0], int(parts[1]), int(parts[2])
        month_name = month_part.capitalize()
        if month_name not in MONTH_NAMES:
            month_name = MONTH_ABBREV_TO_FULL.get(month_part[:3].capitalize())
        if month_name not in MONTH_NAMES:
            return None
        month = MONTH_NAMES.index(month_name) + 1
        return f"{year:04d}-{month:02d}-{day:02d}"
    except (ValueError, IndexError):
        return None
