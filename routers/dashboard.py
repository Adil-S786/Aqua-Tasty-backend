# backend/routers/dashboard.py
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import func
from typing import Optional

from dependencies import get_db
from models import Sale, Expense, Customer, JarTracking, PaymentHistory

router = APIRouter(tags=["Dashboard"])


@router.get("/summary")
def get_summary(db: Session = Depends(get_db)):
    total_income = db.query(func.coalesce(func.sum(Sale.amount_paid), 0.0)).scalar() or 0.0
    total_due = db.query(func.coalesce(func.sum(Sale.due_amount), 0.0)).scalar() or 0.0
    total_expense = db.query(func.coalesce(func.sum(Expense.amount), 0.0)).scalar() or 0.0
    total_our_jars_out = db.query(func.coalesce(func.sum(Sale.our_jars), 0)).scalar() or 0
    return {
        "total_income": float(total_income),
        "total_due": float(total_due),
        "total_expense": float(total_expense),
        "net_profit": float(total_income - total_expense),
        "total_our_jars_out": int(total_our_jars_out)
    }


@router.get("/dashboard/stats")
def get_dashboard_stats(
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    db: Session = Depends(get_db)
):
    """Dashboard filtered stats. Accepts start_date and end_date (YYYY-MM-DD)"""
    def total(column):
        return func.coalesce(func.sum(column), 0)

    def in_range(query, column):
        if start_date:
            query = query.filter(func.date(column) >= start_date)
        if end_date:
            query = query.filter(func.date(column) <= end_date)
        return query

    # Totals are added up in the database, so no rows are loaded here
    total_sale, due_amount, sale_received, total_orders, profiled_sales, total_jars, jar_due = in_range(
        db.query(
            total(Sale.total_cost),
            total(Sale.due_amount),
            total(Sale.amount_paid),
            func.count(Sale.id),
            func.count(Sale.customer_id),
            total(Sale.total_jars),
            total(Sale.our_jars),
        ),
        Sale.date,
    ).one()
    walkin_sales = total_orders - profiled_sales

    total_received = in_range(db.query(total(PaymentHistory.amount_paid)), PaymentHistory.date).scalar()
    due_received = max(0.0, total_received - sale_received)
    total_expense = in_range(db.query(total(Expense.amount)), Expense.date).scalar()
    new_customers = in_range(db.query(func.count(Customer.id)), Customer.created_at).scalar()
    jar_returned = in_range(db.query(total(JarTracking.our_jars_returned)), JarTracking.last_update).scalar()

    profit = total_received - total_expense

    return {
        "total_sale": float(total_sale),
        "sale_amount_received": float(sale_received),
        "due_amount_received": float(due_received),
        "total_received": float(total_received),
        "due": float(due_amount),
        "walkin_sales": walkin_sales,
        "profile_sales": profiled_sales,
        "total_orders": total_orders,
        "new_customers": new_customers,
        "total_jars_sold": total_jars,
        "jar_due": jar_due,
        "jar_returned": jar_returned,
        "expense": float(total_expense),
        "profit": float(profit),
    }


@router.get("/walkin/bill")
def get_walkin_bill(name: str, db: Session = Depends(get_db)):
    """Return bill details for a WALK-IN customer."""
    clean_name = name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Walk-in name is required")

    all_sales = (
        db.query(Sale)
        .filter(
            Sale.customer_id.is_(None),
            func.lower(Sale.customer_name) == func.lower(clean_name),
        )
        .order_by(Sale.date.desc())
        .all()
    )
    due_sales = [s for s in all_sales if s.due_amount > 0]

    total_due = sum(s.due_amount for s in due_sales)

    jt = (
        db.query(JarTracking)
        .filter(
            JarTracking.customer_id.is_(None),
            func.lower(JarTracking.customer_name) == func.lower(clean_name),
        )
        .first()
    )
    jar_due = jt.current_due_jars if jt else 0

    payments = (
        db.query(PaymentHistory)
        .filter(
            PaymentHistory.customer_id.is_(None),
            func.lower(PaymentHistory.customer_name) == func.lower(clean_name),
        )
        .order_by(PaymentHistory.date.desc())
        .all()
    )
    last_payment = payments[0] if payments else None

    return {
        "name": clean_name,
        "jar_due": jar_due,
        "total_due": total_due,
        "pending_sales": [
            {
                "id": s.id,
                "date": s.date,
                "total_cost": s.total_cost,
                "amount_paid": s.amount_paid,
                "due_amount": s.due_amount,
            }
            for s in due_sales
        ],
        # Full history, for the monthly bill
        "sales": [
            {
                "id": s.id,
                "date": s.date,
                "total_jars": s.total_jars,
                "total_cost": s.total_cost,
                "amount_paid": s.amount_paid,
                "due_amount": s.due_amount,
            }
            for s in all_sales
        ],
        "payments": [
            {"id": p.id, "date": p.date, "amount_paid": p.amount_paid}
            for p in payments
        ],
        "last_payment": {
            "amount_paid": last_payment.amount_paid,
            "date": last_payment.date,
        }
        if last_payment
        else None,
    }
