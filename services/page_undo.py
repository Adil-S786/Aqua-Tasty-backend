# backend/services/page_undo.py
"""
Undo for a saved notebook page.

Saving a sale also settles older dues, uses advance, completes reminders and brings back
archived customers. So the rows a page changed are kept as they were before and after it.
If they are still the same, undo puts them back exactly. If the customer's records changed
since, the page's sales and payments are deleted the normal way, which keeps the books balanced.
"""
from datetime import datetime, timezone

from sqlalchemy import DateTime, func
from sqlalchemy.orm import Session

from models import ArchivedWalkin, Customer, JarTracking, PaymentHistory, Reminder, Sale, SettledDue
from services.activity_service import update_customer_activity_status
from services.jar_service import recalc_jartracking

# In the order that rows can be put back: a sale points to its payment
MODELS = {
    m.__tablename__: m
    for m in (Customer, Sale, PaymentHistory, JarTracking, Reminder, ArchivedWalkin, SettledDue)
}
CUSTOMER_FIELDS = ("id", "advance_payment", "active", "activity_status")


def _plain(value):
    if isinstance(value, datetime):
        value = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).isoformat()
    return value


def _columns(model):
    if model is Customer:
        return CUSTOMER_FIELDS
    return [c.name for c in model.__table__.columns if c.name != "last_update"]


def _row(record) -> dict:
    return {name: _plain(getattr(record, name)) for name in _columns(type(record))}


def snapshot(db: Session, account_ids: list, walkin: str = None) -> dict:
    """Every row that a sale or payment for these accounts (or this walk-in) can change."""
    def owned(model, name_column=None):
        if account_ids:
            return db.query(model).filter(model.customer_id.in_(account_ids))
        return db.query(model).filter(
            model.customer_id.is_(None), func.lower(func.trim(name_column)) == walkin
        )

    db.flush()
    db.expire_all()
    sales = owned(Sale, Sale.customer_name).all()
    records = [
        *sales,
        *owned(PaymentHistory, PaymentHistory.customer_name),
        *owned(JarTracking, JarTracking.customer_name),
        *db.query(SettledDue).filter(SettledDue.sale_id.in_([s.id for s in sales])),
    ]
    if account_ids:
        records += db.query(Customer).filter(Customer.id.in_(account_ids))
        records += db.query(Reminder).filter(Reminder.customer_id.in_(account_ids))
    else:
        records += db.query(ArchivedWalkin).filter(ArchivedWalkin.name == walkin)

    state = {table: {} for table in MODELS}
    for record in records:
        row = _row(record)
        key = type(record).__mapper__.primary_key[0].name
        state[record.__tablename__][str(row[key])] = row
    return state


def changes(before: dict, after: dict) -> list:
    """[table, row before (None if new), row after (None if deleted)] for each row that differs."""
    return [
        [table, before[table].get(key), after[table].get(key)]
        for table in MODELS
        for key in {**before[table], **after[table]}
        if before[table].get(key) != after[table].get(key)
    ]


def _find(db: Session, table: str, row: dict):
    model = MODELS[table]
    return db.get(model, row[model.__mapper__.primary_key[0].name])


def _untouched(db: Session, group: dict) -> bool:
    """True when nothing has happened since the page that putting the rows back would spoil."""
    for table, before, after in group["changes"]:
        now = _find(db, table, after or before)
        if (_row(now) if now else None) != after:
            return False

    accounts, last_sale = group["account_ids"], group["last_sale_id"]
    if accounts:
        newer = db.query(Sale.id).filter(Sale.customer_id.in_(accounts), Sale.id > last_sale)
        linked = db.query(Customer.id).filter(
            (Customer.id.in_(accounts) & Customer.parent_customer_id.isnot(None) & Customer.parent_customer_id.notin_(accounts))
            | (Customer.parent_customer_id.in_(accounts) & Customer.id.notin_(accounts))
        )
        return newer.first() is None and linked.first() is None
    newer = db.query(Sale.id).filter(
        Sale.customer_id.is_(None), func.lower(func.trim(Sale.customer_name)) == group["walkin"], Sale.id > last_sale
    )
    return newer.first() is None


def _put_back(db: Session, group: dict):
    new_records = []
    for table, before, after in group["changes"]:
        model = MODELS[table]
        if before is None:
            new_records.append(_find(db, table, after))
            continue
        values = {
            name: datetime.fromisoformat(value)
            if value is not None and isinstance(model.__table__.columns[name].type, DateTime)
            else value
            for name, value in before.items()
        }
        record = _find(db, table, before) if after else None
        if record is None:
            db.add(model(**values))
        else:
            for name, value in values.items():
                setattr(record, name, value)
    db.flush()  # Older sales first let go of anything about to be deleted
    for record in new_records:
        db.delete(record)
        db.flush()  # Sales come before payments in MODELS


def _delete_normally(db: Session, group: dict):
    # Imported here: the routers import from services
    from routers.payments import delete_payment
    from routers.sales import delete_sale_with_payment

    for entry in reversed(group["entries"]):
        if entry.get("extra_payment_id") and db.get(PaymentHistory, entry["extra_payment_id"]):
            delete_payment(entry["extra_payment_id"], "payment_only", db)
        sale = db.get(Sale, entry["sale_id"]) if entry.get("sale_id") else None
        payment = db.get(PaymentHistory, entry["payment_id"]) if entry.get("payment_id") else None
        if sale:
            if payment and sale.payment_id is None:
                sale.payment_id = payment.id
            delete_sale_with_payment(sale, db)
        elif payment:
            delete_payment(payment.id, "payment_only", db)
    db.flush()

    if group["walkin"]:
        recalc_jartracking(db, None, group["entries"][0]["customer_name"])
    for account_id in group["account_ids"]:
        if db.get(Customer, account_id):
            update_customer_activity_status(account_id, db)


def undo_group(db: Session, group: dict) -> bool:
    """Undo one customer's part of a page. True when everything went back exactly."""
    if _untouched(db, group):
        _put_back(db, group)
        return True
    _delete_normally(db, group)
    return False
