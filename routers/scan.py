# backend/routers/scan.py
"""Notebook pages: read a photo, save the checked rows together, and undo a saved page."""
import json
import os
from datetime import datetime, time, timezone

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import case, func, text
from sqlalchemy.orm import Session

from database import engine
from dependencies import get_db
from models import Customer, PaymentHistory, Sale, ScanAlias, ScanPage, ScanUsage
from routers.payments import create_backdated_payment
from routers.sales import IST, create_sale
from schemas import PageImage, PageSave, SaleCreate
from services.linked_accounts import get_linked_group
from services.page_reader import NotRead, ask_gemini, best_match, page_date, written_key
from services.page_undo import changes, snapshot, undo_group
from utils import normalize_name

router = APIRouter(prefix="/scan", tags=["Notebook pages"])


def one_transaction():
    """A session whose commits only become real when the request succeeds.

    Saving a page reuses create_sale, which commits several times. Here those are
    savepoints, so either the whole page is saved (or undone) or none of it is.
    """
    with engine.connect() as connection:
        with connection.begin():
            db = Session(bind=connection, autoflush=False, join_transaction_mode="create_savepoint")
            try:
                if connection.dialect.name == "postgresql":
                    db.execute(text("select pg_advisory_xact_lock(hashtext('scan-page'))"))  # One page at a time
                yield db
            finally:
                db.close()


def count_scan(db: Session):
    """The API has no login, so limit how many photos a day can be sent to Google."""
    limit = int(os.getenv("SCAN_DAILY_LIMIT", "30"))
    today = datetime.now(IST).date().isoformat()
    usage = db.query(ScanUsage).filter(ScanUsage.day == today).with_for_update().first()
    if not usage:
        usage = ScanUsage(day=today, scans=0)
        db.add(usage)
    if usage.scans >= limit:
        raise HTTPException(429, f"This app's own limit of {limit} photos a day is reached. Try again after midnight.")
    usage.scans += 1
    db.commit()
    return today


def uncount_scan(db: Session, day: str):
    db.query(ScanUsage).filter(ScanUsage.day == day, ScanUsage.scans > 0).update({ScanUsage.scans: ScanUsage.scans - 1})
    db.commit()


def list_people(db: Session) -> list:
    """Everyone a line can belong to, with their usual price: the fixed one, else the last one used."""
    walkin = case((Sale.customer_id.is_(None), Sale.customer_name))
    last_sales = db.query(func.max(Sale.id)).group_by(Sale.customer_id, walkin)
    last = {
        s.customer_id or s.customer_name: s.cost_per_jar
        for s in db.query(Sale.customer_id, Sale.customer_name, Sale.cost_per_jar).filter(Sale.id.in_(last_sales))
    }
    customers = db.query(Customer.id, Customer.name, Customer.fixed_price_per_jar).order_by(Customer.name).all()
    people = [
        {
            "customer_id": c.id,
            "name": c.name,
            "price": c.fixed_price_per_jar if c.fixed_price_per_jar is not None else last.get(c.id),
        }
        for c in customers
    ]
    people += [
        {"customer_id": None, "name": name, "price": price}
        for name, price in sorted((k, v) for k, v in last.items() if isinstance(k, str))
    ]
    return people


@router.get("/people")
def people(db: Session = Depends(get_db)):
    return list_people(db)


@router.post("/read")
def read_page(payload: PageImage, db: Session = Depends(get_db)):
    """Read a photo of a page. Saves nothing: the rows go back to be checked."""
    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(503, "Photo reading is not set up yet: GEMINI_API_KEY is missing on the server.")
    counted_on = count_scan(db)
    everyone = list_people(db)
    learned = {a.written: a for a in db.query(ScanAlias)}
    db.close()  # Don't hold a database connection while Google reads the photo

    try:
        page = ask_gemini(payload.image, payload.mime_type)
    except NotRead:
        uncount_scan(db, counted_on)
        raise

    today = datetime.now(IST).date()
    first_day = current_day = page_date(page["date"], today)
    several_days = False
    rows = []
    new_date = None
    for line in page["rows"][:100]:
        # A date written part-way down starts a new day. One that can't be read is left empty to be chosen
        if line.get("new_date"):
            day = page_date(line["new_date"], today)
            if not rows:
                first_day = current_day = day or first_day  # Nothing above it, so it is the page date
            elif day and day == first_day and not several_days:
                # The date part-way down was also given as the page date, so the rows above it have none of their own
                first_day, current_day, several_days = None, day, True
                new_date = day.isoformat()
            elif day is None or day != current_day:
                new_date = day.isoformat() if day else ""
                current_day = day
                several_days = True

        written = str(line.get("name") or "").strip()[:200]
        jars, paid = line.get("jars"), line.get("paid")
        jars = jars if isinstance(jars, int) and 0 < jars <= 1000 else None
        paid = paid if isinstance(paid, (int, float)) and paid > 0 else None
        if not written and jars is None and paid is None:
            continue

        alias = learned.get(written_key(written))
        person = alias and next(
            (
                p for p in everyone
                if p["customer_id"] == alias.customer_id
                and (alias.customer_id or p["name"].lower() == alias.customer_name.lower())
            ),
            None,
        )
        sure = person is not None
        if not person:
            person, sure = best_match(written, everyone)
        rows.append({
            "new_date": new_date,
            "written": written,
            "customer_id": person["customer_id"] if person else None,
            "customer_name": person["name"] if person else "",
            "jars": jars,
            "price": person["price"] if person else None,
            "paid": paid,
            "check_name": not sure or bool(line.get("name_unsure")),
            "check_jars": jars is None or bool(line.get("jars_unsure")),
            # Amounts sit between lines, so each one is always checked by hand
            "check_paid": paid is not None or bool(line.get("paid_unsure")),
        })
        new_date = None  # Kept until here, so an empty line under a date doesn't lose it

    total = page["total_paid"]
    return {
        "date": first_day.isoformat() if first_day else None,
        # With several days there is a total for each, so one figure would mislead
        "total_paid": total if isinstance(total, (int, float)) and not several_days else None,
        "rows": rows,
        "people": everyone,
    }


def describe(page: ScanPage) -> dict:
    return {
        "id": page.id,
        "page_date": page.page_date,
        "sales": page.sales,
        "jars": page.jars,
        "paid": page.paid,
        "created_at": page.created_at,
        "undone_at": page.undone_at,
    }


@router.get("/pages")
def list_pages(db: Session = Depends(get_db)):
    """The last saved pages, newest first."""
    columns = (
        ScanPage.id, ScanPage.page_date, ScanPage.sales, ScanPage.jars,
        ScanPage.paid, ScanPage.created_at, ScanPage.undone_at,
    )
    return [describe(p) for p in db.query(*columns).order_by(ScanPage.id.desc()).limit(20)]


def save_row(db: Session, row, customer, name: str, when: str) -> dict:
    """Save one line: a sale, a payment, or both. Returns the ids it made."""
    entry = {"customer_name": name, "sale_id": None, "payment_id": None}
    extra = 0
    if row.jars:
        price = row.price
        if price is None:
            raise HTTPException(400, "Enter the price.")
        total = row.jars * price
        # A walk-in has no advance: money above this sale pays their older dues
        extra = 0 if customer else max(0, round(row.paid - total, 2))
        result = create_sale(
            SaleCreate(
                is_profiled=customer is not None,
                customer_id=customer.id if customer else None,
                customer_name=name,
                total_jars=row.jars,
                customer_own_jars=row.own_jars,
                cost_per_jar=price,
                amount_paid=round(row.paid - extra, 2),
                sale_date=when,
                allow_duplicate=row.allow_duplicate,
            ),
            db,
        )
        entry["sale_id"], entry["payment_id"] = result["sale"].id, result["sale"].payment_id

    payment = extra if row.jars else row.paid
    if payment > 0:
        if not customer:
            due = (
                db.query(func.sum(Sale.due_amount))
                .filter(Sale.customer_id.is_(None), Sale.customer_name == name)
                .scalar()
            ) or 0
            if payment > due + 0.01:
                raise HTTPException(400, f"Paid is more than {name} owes. A walk-in can't keep advance.")
        paid = create_backdated_payment(
            customer_id=customer.id if customer else None,
            customer_name=name,
            amount=payment,
            payment_date=when,
            db=db,
        )
        entry["extra_payment_id" if entry["payment_id"] else "payment_id"] = paid["payment"]["id"]
    return entry


@router.post("/pages")
def save_page(payload: PageSave, db: Session = Depends(one_transaction)):
    """Save every row of a checked page, or none. Row problems come back together (409), by row number."""
    saved = db.query(ScanPage).filter(ScanPage.key == payload.key).first()
    if saved:
        return {**describe(saved), "already_saved": True}  # Sent again after a slow save

    today = datetime.now(IST).date()
    days = sorted({row.sale_date or payload.page_date for row in payload.rows})
    if days[-1] > today:
        raise HTTPException(400, "The page date is in the future.")

    problems, groups = [], {}
    for index, row in enumerate(payload.rows):
        def problem(message, duplicate=False):
            problems.append({"row": index, "message": message, "duplicate": duplicate})

        day = row.sale_date or payload.page_date
        when = None  # Now
        if day < today:
            when = datetime.combine(day, time(12), IST).astimezone(timezone.utc).isoformat()

        if not row.jars and not row.paid:
            problem("Enter jars or an amount paid.")
            continue
        if row.own_jars > row.jars:
            problem("Own jars can't be more than jars.")
            continue

        name = normalize_name(row.customer_name)
        if row.customer_id:
            customer = db.get(Customer, row.customer_id)
            if not customer:
                problem("This customer no longer exists.")
                continue
        else:
            customer = db.query(Customer).filter(func.lower(func.trim(Customer.name)) == name.lower()).first()
        if not customer and not name:
            problem("Choose a customer.")
            continue

        if customer:
            name = customer.name
            holder, account_ids = get_linked_group(db, customer)
            group_key, walkin = holder.id, None
        else:
            # Walk-ins are matched by exact name elsewhere, so use the spelling already saved
            known = (
                db.query(Sale.customer_name)
                .filter(Sale.customer_id.is_(None), func.lower(func.trim(Sale.customer_name)) == name.lower())
                .order_by(Sale.id.desc())
                .first()
            )
            name = known[0] if known and not row.jars else name
            account_ids, walkin = [], name.strip().lower()
            group_key = walkin

        if group_key not in groups:
            groups[group_key] = {
                "account_ids": account_ids,
                "walkin": walkin,
                "entries": [],
                "before": snapshot(db, account_ids, walkin),
            }
        try:
            entry = save_row(db, row, customer, name, when)
        except HTTPException as error:
            problem(str(error.detail), duplicate=error.status_code == 409)
            continue

        entry["written"] = written_key(row.written)
        groups[group_key]["entries"].append(entry)
        if entry["written"]:
            alias = db.get(ScanAlias, entry["written"]) or ScanAlias(written=entry["written"])
            alias.customer_id, alias.customer_name = customer.id if customer else None, name
            db.add(alias)
            db.flush()

    if problems:
        raise HTTPException(409, {"message": "Some rows need another look. Nothing was saved.", "rows": problems})

    last_sale_id = db.query(func.max(Sale.id)).scalar() or 0
    for group in groups.values():
        group["changes"] = changes(group.pop("before"), snapshot(db, group["account_ids"], group["walkin"]))
        group["last_sale_id"] = last_sale_id
        own_sales = {e["sale_id"] for e in group["entries"]}
        own_payments = {i for e in group["entries"] for i in (e["payment_id"], e.get("extra_payment_id"))}
        for table, before, after in group["changes"]:
            own = {"sales": own_sales, "payment_history": own_payments}.get(table)
            if own is not None and before is None and after["id"] not in own:
                # Saved from another phone meanwhile: undo would take that away too
                raise HTTPException(409, "Someone else saved a sale or payment just now. Nothing was saved, try again.")

    page = ScanPage(
        key=payload.key,
        page_date=",".join(day.isoformat() for day in days),
        sales=sum(1 for r in payload.rows if r.jars),
        jars=sum(r.jars for r in payload.rows),
        paid=sum(r.paid for r in payload.rows),
        undo=json.dumps(list(groups.values())),
    )
    db.add(page)
    db.commit()
    return describe(page)


@router.post("/pages/{page_id}/undo")
def undo_page(page_id: int, db: Session = Depends(one_transaction)):
    """Take back everything a page saved, or nothing if it fails."""
    page = db.get(ScanPage, page_id)
    if not page:
        raise HTTPException(404, "Page not found")
    if page.undone_at:
        return {**describe(page), "changed_since": 0}

    groups = json.loads(page.undo)
    exact = [undo_group(db, group) for group in groups]
    # The page may have been undone because of a wrong name, so don't trust its names next time
    names = [entry["written"] for group in groups for entry in group["entries"]]
    db.query(ScanAlias).filter(ScanAlias.written.in_(names)).delete(synchronize_session=False)
    page.undone_at = datetime.now(timezone.utc)
    db.commit()
    return {**describe(page), "changed_since": exact.count(False)}
