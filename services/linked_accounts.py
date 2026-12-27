# backend/services/linked_accounts.py
from sqlalchemy import func
from sqlalchemy.orm import Session

from models import Customer, PaymentHistory, Sale


def get_linked_group(db: Session, customer: Customer):
    """Return (account that holds the advance, ids of every account in the group)."""
    holder = customer
    if customer.parent_customer_id:
        holder = db.get(Customer, customer.parent_customer_id) or customer
    children = db.query(Customer.id).filter(Customer.parent_customer_id == holder.id).all()
    return holder, [holder.id] + [c.id for c in children]


def ledger_gap(db: Session, account_ids: list, advance: float) -> float:
    """How far these accounts are from adding up on their own.

    Negative: they paid more than their own dues and advance show, so their
    money went to someone else. Positive: someone else's money paid for them.
    """
    sales, due = (
        db.query(func.coalesce(func.sum(Sale.total_cost), 0.0), func.coalesce(func.sum(Sale.due_amount), 0.0))
        .filter(Sale.customer_id.in_(account_ids))
        .one()
    )
    paid = (
        db.query(func.coalesce(func.sum(PaymentHistory.amount_paid), 0.0))
        .filter(PaymentHistory.customer_id.in_(account_ids))
        .scalar()
    )
    return sales - paid - (due - advance)
