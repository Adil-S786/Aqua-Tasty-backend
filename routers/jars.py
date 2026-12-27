# backend/routers/jars.py
from fastapi import APIRouter, Depends, HTTPException, Body
from sqlalchemy.orm import Session
from sqlalchemy import func
from typing import Optional

from dependencies import get_db
from schemas import JarReturn
from models import Sale, JarTracking, Customer
from services.linked_accounts import get_linked_group

router = APIRouter(prefix="/jartracking", tags=["Jar Tracking"])


@router.get("")
def get_jartracking(customer_id: int = None, db: Session = Depends(get_db)):
    """Get jar tracking records. If customer_id is provided, filter by that customer."""
    query = db.query(JarTracking)
    
    if customer_id:
        query = query.filter(JarTracking.customer_id == customer_id)
    
    return query.order_by(JarTracking.current_due_jars.desc()).all()


@router.post("/total-jars")
def get_total_jars(
    customer_id: Optional[int] = Body(None),
    customer_name: Optional[str] = Body(None),
    db: Session = Depends(get_db)
):
    """Return total jar due for a profiled or walk-in customer. For linked accounts, returns combined total."""
    if not customer_id and not customer_name:
        raise HTTPException(status_code=400, detail="Customer ID or name required")

    if customer_id:
        # Check if customer has linked accounts
        customer = db.query(Customer).filter(Customer.id == customer_id).first()
        if not customer:
            raise HTTPException(status_code=404, detail="Customer not found")
        
        # Determine all account IDs to include
        account_ids = [customer_id]
        
        if customer.parent_customer_id:
            # This is a child, get parent and all siblings
            parent_id = customer.parent_customer_id
            account_ids = [parent_id]
            children = db.query(Customer).filter(Customer.parent_customer_id == parent_id).all()
            account_ids.extend([c.id for c in children])
        else:
            # Check if this is a parent with children
            children = db.query(Customer).filter(Customer.parent_customer_id == customer_id).all()
            if children:
                account_ids.extend([c.id for c in children])
        
        # Get total jar due from all linked accounts
        total_jars = 0
        for acc_id in account_ids:
            jt = db.query(JarTracking).filter(JarTracking.customer_id == acc_id).first()
            if jt:
                total_jars += jt.current_due_jars or 0
    else:
        # Walk-in customer
        jt = db.query(JarTracking).filter(JarTracking.customer_name == customer_name).first()
        total_jars = jt.current_due_jars if jt else 0

    return {"total_jars": int(total_jars), "account_ids": account_ids if customer_id else []}


def update_tracking(db: Session, returned: int, customer_id=None, customer_name=None) -> int:
    """Record returned jars for one account and return how many it still has."""
    if customer_id:
        owner, tracker = Sale.customer_id == customer_id, JarTracking.customer_id == customer_id
    else:
        owner, tracker = Sale.customer_name == customer_name, JarTracking.customer_name == customer_name

    given, still_out = (
        db.query(
            func.coalesce(func.sum(Sale.total_jars - Sale.customer_own_jars), 0),
            func.coalesce(func.sum(Sale.our_jars), 0),
        )
        .filter(owner)
        .one()
    )

    jt = db.query(JarTracking).filter(tracker).first()
    if jt:
        jt.our_jars_returned = (jt.our_jars_returned or 0) + returned
        jt.current_due_jars = still_out
    else:
        db.add(JarTracking(
            customer_id=customer_id,
            customer_name=customer_name,
            our_jars_given=given,
            our_jars_returned=returned,
            current_due_jars=still_out,
        ))
    return still_out


@router.post("/return")
def return_jars(payload: JarReturn, db: Session = Depends(get_db)):
    """Handle jar returns using FIFO, oldest jars first.

    For linked accounts the selected account's jars go first, then the others'.
    """
    if payload.returned_count <= 0:
        raise HTTPException(status_code=400, detail="Returned count must be greater than 0")

    customer_id = payload.customer_id
    customer_name = payload.customer_name

    if not customer_id and not customer_name:
        raise HTTPException(status_code=400, detail="Customer ID or name required")

    if customer_id:
        customer = db.query(Customer).filter(Customer.id == customer_id).first()
        if not customer:
            raise HTTPException(status_code=404, detail="Customer not found")
        _, account_ids = get_linked_group(db, customer)
        sales = (
            db.query(Sale)
            .filter(Sale.customer_id.in_(account_ids), Sale.our_jars > 0)
            .order_by(Sale.date.asc(), Sale.id.asc())
            .all()
        )
        sales.sort(key=lambda s: s.customer_id != customer_id)  # Stable: keeps oldest first
    else:
        sales = (
            db.query(Sale)
            .filter(Sale.customer_name == customer_name, Sale.our_jars > 0)
            .order_by(Sale.date.asc())
            .all()
        )

    if not sales:
        raise HTTPException(status_code=404, detail="No jar dues found for this customer")

    remaining = payload.returned_count
    returned_by = {}  # customer_id (None for walk-ins) -> jars returned

    for sale in sales:
        if remaining <= 0:
            break

        returned = min(sale.our_jars, remaining)
        sale.our_jars -= returned
        remaining -= returned
        returned_by[sale.customer_id] = returned_by.get(sale.customer_id, 0) + returned

    db.flush()

    remaining_due = 0
    if customer_id:
        remaining_due = (
            db.query(func.coalesce(func.sum(Sale.our_jars), 0)).filter(Sale.customer_id.in_(account_ids)).scalar()
        )
        for account_id, returned in returned_by.items():
            update_tracking(db, returned, customer_id=account_id)
    else:
        remaining_due = update_tracking(db, sum(returned_by.values()), customer_name=customer_name)

    db.commit()
    returned_now = payload.returned_count - remaining

    return {
        "message": f"Returned {returned_now} jars (FIFO applied). Remaining jars due: {remaining_due}",
        "remaining_due": remaining_due,
        "total_returned_now": returned_now,
    }
