"""Print a complaint report for every week in the review dataset.

Each week starts on Monday and runs through Sunday. For each week this
script prints up to three negative complaint themes, how many times each
one appears, and one example review.
"""

import sys
from datetime import date, timedelta

from reviews import load_reviews, weekly_report


def monday_of(day: date) -> date:
    """Return the Monday of the week that contains this date.

    weekday() is 0 on Monday, 1 on Tuesday, and 6 on Sunday.
    Moving back that many days lands on Monday.
    """
    return day - timedelta(days=day.weekday())


def week_starts(reviews: list[dict]) -> list[str]:
    """Find every Monday that has at least one review, oldest first.

    A review written on Wednesday still belongs to the Monday of that week.
    Dates are returned as YYYY-MM-DD text, which is what weekly_report expects.
    """
    mondays = set()

    for review in reviews:
        review_day = date.fromisoformat(review["date"])
        mondays.add(monday_of(review_day))

    return [day.isoformat() for day in sorted(mondays)]


def print_week(week_start: str, report: list[dict]) -> None:
    """Print one week: its start date, then its top complaints."""
    print(f"Week starting {week_start}")

    if not report:
        print("No negative complaints this week.")
        print()
        return

    for position, item in enumerate(report, start=1):
        label = "complaint" if item["count"] == 1 else "complaints"
        print(f"{position}. {item['theme']}: {item['count']} {label}")
        print(f"   Example: {item['example']}")

    print()


def main() -> None:
    """Load every review, then print a report for each week in the data."""
    # Review text can include emoji. This keeps the printout readable on Windows.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    reviews = load_reviews()
    for week_start in week_starts(reviews):
        report = weekly_report(reviews, week_start)
        print_week(week_start, report)


if __name__ == "__main__":
    main()
