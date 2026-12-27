"""
One-time correction: payments taken with a backdated sale were saved with the
day they were entered. This moves them to the sale's date.

Run from the backend folder. Uses DATABASE_URL (environment variable or .env).

    python fix_old_payment_dates.py                 preview only, changes nothing
    python fix_old_payment_dates.py --apply         save the old dates to a CSV, then correct
    python fix_old_payment_dates.py --undo FILE     put the old dates back from that CSV

Only payments linked to a sale (sales.payment_id) are touched, and only when the
sale is on an earlier day (IST) than the payment. Amounts and dues never change.
"""
import argparse
import csv
import sys
from datetime import datetime, timedelta, timezone

from database import SessionLocal, engine
from models import PaymentHistory, Sale

IST = timezone(timedelta(hours=5, minutes=30))


def to_ist(value):
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(IST)


def find_wrong_dates(db):
    rows = (
        db.query(Sale, PaymentHistory)
        .join(PaymentHistory, Sale.payment_id == PaymentHistory.id)
        .order_by(PaymentHistory.date, PaymentHistory.id)
        .all()
    )
    wrong = []
    for sale, payment in rows:
        sale_at, paid_at = to_ist(sale.date), to_ist(payment.date)
        # The one-hour margin skips a normal sale saved right at midnight.
        if sale_at.date() < paid_at.date() and paid_at - sale_at > timedelta(hours=1):
            wrong.append((sale, payment))
    return wrong


def preview(db, wrong):
    for sale, payment in wrong:
        print(
            f"payment {payment.id:<6} sale {sale.id:<6} "
            f"{(payment.customer_name or '-')[:24]:<24} Rs {payment.amount_paid:>9.2f}   "
            f"{to_ist(payment.date):%d %b %Y} -> {to_ist(sale.date):%d %b %Y}"
        )
    unlinked = db.query(Sale).filter(Sale.payment_id.is_(None), Sale.amount_paid > 0).count()
    print(f"\n{len(wrong)} payment(s) to correct, Rs {sum(p.amount_paid for _, p in wrong):.2f} in total.")
    print(f"{unlinked} paid sale(s) have no linked payment, so they can't be checked here.")


def apply_fix(db, wrong):
    backup = f"payment_dates_backup_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with open(backup, "x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["payment_id", "old_date", "new_date"])
        for sale, payment in wrong:
            writer.writerow([payment.id, payment.date.isoformat(), sale.date.isoformat()])
    for sale, payment in wrong:
        payment.date = sale.date
    db.commit()
    print(f"\nCorrected {len(wrong)} payment(s). Old dates saved in {backup}")


def undo(db, path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    restored = 0
    for row in rows:
        payment = db.get(PaymentHistory, int(row["payment_id"]))
        if payment is None:
            print(f"payment {row['payment_id']} no longer exists, skipped")
            continue
        payment.date = datetime.fromisoformat(row["old_date"])
        restored += 1
    db.commit()
    print(f"Restored {restored} payment date(s).")


def main():
    parser = argparse.ArgumentParser(description="Move payments of backdated sales to the sale date.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--apply", action="store_true", help="make the correction")
    group.add_argument("--undo", metavar="FILE", help="restore dates from a backup CSV")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(f"Database: {engine.url.database} on {engine.url.host or 'local file'}\n")

    with SessionLocal() as db:
        if args.undo:
            undo(db, args.undo)
            return
        wrong = find_wrong_dates(db)
        preview(db, wrong)
        if args.apply and wrong:
            apply_fix(db, wrong)
        elif not args.apply:
            print("Preview only. Nothing was changed.")


if __name__ == "__main__":
    main()
