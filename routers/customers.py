# backend/routers/customers.py
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import func
from datetime import datetime, timezone, timedelta

from dependencies import get_db
from schemas import CustomerCreate, CustomerUpdate, ConvertWalkIn
from models import ArchivedWalkin, Customer, Sale, JarTracking, Reminder, PaymentHistory, SettledDue
from routers.sales import apply_payment_fifo
from services.linked_accounts import get_linked_group, ledger_gap
from services.activity_service import update_customer_activity_status, update_all_customers_activity_status, mark_customer_inactive

router = APIRouter(prefix="/customers", tags=["Customers"])

# ⭐ IST Timezone Helper (UTC+5:30)
IST = timezone(timedelta(hours=5, minutes=30))

def get_ist_now():
    """Get current datetime in IST"""
    return datetime.now(IST)


@router.post("")
def create_customer(payload: CustomerCreate, db: Session = Depends(get_db)):
    existing = db.query(Customer).filter(func.lower(Customer.name) == func.lower(payload.name)).first()
    if existing:
        detail = "Customer name already exists"
        if existing.active is False:
            detail = f"{existing.name} is archived. Restore them from the archived list instead."
        raise HTTPException(status_code=400, detail=detail)

    customer = Customer(
        name=payload.name.strip(),
        phone=payload.phone.strip() if payload.phone else None,
        address=payload.address,
        fixed_price_per_jar=payload.fixed_price_per_jar,
        delivery_type=payload.delivery_type
    )
    db.add(customer)
    db.commit()
    db.refresh(customer)

    # create default reminder when customer has delivery type
    if customer.delivery_type == "delivery":
        try:
            now_ist = get_ist_now()
            default_reminder = Reminder(
                customer_id=customer.id,
                custom_name=None,
                reason="delivery",
                frequency=3,
                next_date=now_ist,
                note="Auto-created on profile creation (delivery).",
                status="pending"
            )
            db.add(default_reminder)
            db.commit()
        except Exception:
            db.rollback()

    return {"message": "Customer created", "customer": customer}


@router.get("")
def list_customers(activity_status: str = None, db: Session = Depends(get_db)):
    """
    List customers with optional activity_status filter.
    Returns customers with their individual total_due (NOT combined for linked accounts).
    
    Valid filters: inactive, onetime, occasional, was_regular, active, no_pattern
    """
    dues = (
        db.query(Sale.customer_id, func.sum(Sale.due_amount).label("total_due"))
        .group_by(Sale.customer_id)
        .subquery()
    )
    query = (
        db.query(Customer, func.coalesce(dues.c.total_due, 0.0))
        .outerjoin(dues, dues.c.customer_id == Customer.id)
    )
    
    if activity_status:
        query = query.filter(Customer.activity_status == activity_status)
    
    customers = query.order_by(Customer.name).all()
    
    # Add individual total_due for each customer
    result = []
    for customer, total_due in customers:
        # Convert customer to dict and add total_due
        customer_dict = {
            "id": customer.id,
            "name": customer.name,
            "phone": customer.phone,
            "address": customer.address,
            "fixed_price_per_jar": customer.fixed_price_per_jar,
            "delivery_type": customer.delivery_type,
            "activity_status": customer.activity_status,
            "advance_payment": customer.advance_payment,
            "parent_customer_id": customer.parent_customer_id,
            "archived": customer.active is False,
            "total_due": float(total_due)  # Individual due, not combined
        }
        result.append(customer_dict)
    
    return result


@router.put("/{customer_id}")
def update_customer(customer_id: int, payload: CustomerUpdate, db: Session = Depends(get_db)):
    customer = db.query(Customer).filter(Customer.id == customer_id).first()
    if not customer:
        raise HTTPException(status_code=404, detail="Customer not found")

    existing = (
        db.query(Customer)
        .filter(func.lower(Customer.name) == func.lower(payload.name), Customer.id != customer_id)
        .first()
    )
    if existing:
        raise HTTPException(status_code=400, detail="A customer with this name already exists")

    customer.name = payload.name.strip()
    customer.phone = payload.phone.strip() if payload.phone else None
    customer.address = payload.address.strip() if payload.address else None
    customer.fixed_price_per_jar = payload.fixed_price_per_jar
    customer.delivery_type = payload.delivery_type or "self"

    db.commit()
    db.refresh(customer)
    return {"message": "Customer updated successfully", "customer": customer}


def settle_before_archive(db: Session, sale_filter, jar_filter, settle_due: float):
    """Archived customers are hidden, so they may not owe jars or money.

    settle_due is the due the user agreed to give up. It comes off the unpaid
    sales' totals as well, so sales minus payments still equals the due.
    """
    jars = db.query(func.sum(JarTracking.current_due_jars)).filter(*jar_filter).scalar() or 0
    if jars > 0:
        raise HTTPException(status_code=400, detail=f"Cannot archive: {jars} jar(s) still to return.")

    unpaid = db.query(Sale).filter(*sale_filter, Sale.due_amount > 0).all()
    due = sum(s.due_amount for s in unpaid)
    if abs(due - settle_due) >= 0.01:
        raise HTTPException(status_code=400, detail=f"Cannot archive: ₹{due:.2f} is due. Refresh and try again.")

    for sale in unpaid:
        settled = db.get(SettledDue, sale.id)
        if settled:
            settled.amount += sale.due_amount
        else:
            db.add(SettledDue(sale_id=sale.id, amount=sale.due_amount))
        sale.total_cost -= sale.due_amount
        sale.due_amount = 0


def reopen_settled_dues(db: Session, sale_filter) -> float:
    """Undo settle_before_archive. Returns the due that came back."""
    rows = db.query(Sale, SettledDue).join(SettledDue, SettledDue.sale_id == Sale.id).filter(*sale_filter).all()
    for sale, settled in rows:
        sale.total_cost += settled.amount
        sale.due_amount += settled.amount
        db.delete(settled)
    return float(sum(settled.amount for _, settled in rows))


def walkin_records(model, name_column, clean_name: str):
    return [model.customer_id.is_(None), func.lower(func.trim(name_column)) == clean_name]


def delete_open_reminders(db: Session, *owner):
    db.query(Reminder).filter(
        *owner, Reminder.status.in_(["pending", "scheduled", "rescheduled"])
    ).delete(synchronize_session=False)


@router.get("/archived-walkins")
def list_archived_walkins(db: Session = Depends(get_db)):
    """Names (lower case) of archived walk-ins. Archived profiles are flagged in GET /customers."""
    return [name for (name,) in db.query(ArchivedWalkin.name)]


# The walk-in routes must stay above their /{customer_id} versions, or those capture "walkin"
@router.post("/walkin/archive")
def archive_walkin(name: str, settle_due: float = 0, db: Session = Depends(get_db)):
    """Hide a walk-in from the customer list. Their sales and payments are kept."""
    clean_name = name.strip().lower()
    sales = walkin_records(Sale, Sale.customer_name, clean_name)
    jars = walkin_records(JarTracking, JarTracking.customer_name, clean_name)
    if not (db.query(Sale.id).filter(*sales).first() or db.query(JarTracking.id).filter(*jars).first()):
        raise HTTPException(status_code=404, detail="Walk-in not found")
    settle_before_archive(db, sales, jars, settle_due)

    delete_open_reminders(db, *walkin_records(Reminder, Reminder.custom_name, clean_name))
    db.merge(ArchivedWalkin(name=clean_name))
    db.commit()
    return {"message": "Walk-in archived"}


@router.post("/walkin/restore")
def restore_walkin(name: str, db: Session = Depends(get_db)):
    """Put a walk-in back on the customer list, with any due that was settled."""
    clean_name = name.strip().lower()
    db.query(ArchivedWalkin).filter(ArchivedWalkin.name == clean_name).delete()
    due = reopen_settled_dues(db, walkin_records(Sale, Sale.customer_name, clean_name))
    db.commit()
    return {"message": "Walk-in restored", "reopened_due": due}


@router.post("/{customer_id}/archive")
def archive_customer(customer_id: int, settle_due: float = 0, db: Session = Depends(get_db)):
    """Hide a customer from the customer list. Their sales and payments are kept."""
    customer = db.query(Customer).filter(Customer.id == customer_id).first()
    if not customer:
        raise HTTPException(status_code=404, detail="Customer not found")
    _, group_ids = get_linked_group(db, customer)
    if len(group_ids) > 1:
        raise HTTPException(status_code=400, detail="This account is linked. Unlink it before archiving.")
    settle_before_archive(
        db, [Sale.customer_id == customer_id], [JarTracking.customer_id == customer_id], settle_due
    )

    delete_open_reminders(db, Reminder.customer_id == customer_id)
    customer.active = False
    db.commit()
    return {"message": "Customer archived"}


@router.post("/{customer_id}/restore")
def restore_customer(customer_id: int, db: Session = Depends(get_db)):
    """Put a customer back on the customer list, with any due that was settled."""
    customer = db.query(Customer).filter(Customer.id == customer_id).first()
    if not customer:
        raise HTTPException(status_code=404, detail="Customer not found")
    customer.active = True
    due = reopen_settled_dues(db, [Sale.customer_id == customer_id])
    db.commit()
    return {"message": "Customer restored", "reopened_due": due}


# Must stay above DELETE /{customer_id}, or that route captures "walkin"
@router.delete("/walkin")
def delete_walkin(name: str, db: Session = Depends(get_db)):
    """Permanently delete a walk-in's sales, payments, jar records and reminders.

    Walk-ins exist only as a name on records without a customer_id. Profiled
    customers with the same name are not touched.
    """
    clean_name = name.strip().lower()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Walk-in name is required")

    def owned_by_walkin(model, name_column):
        return db.query(model).filter(
            model.customer_id.is_(None),
            func.lower(func.trim(name_column)) == clean_name,
        )

    sales = owned_by_walkin(Sale, Sale.customer_name)
    total_due = sales.with_entities(func.sum(Sale.due_amount)).scalar() or 0.0
    if total_due > 0:
        raise HTTPException(status_code=400, detail="Cannot delete walk-in with pending dues.")

    # Sales first: they point to payments. One commit, so it is all or nothing.
    deleted = {
        "reminders": owned_by_walkin(Reminder, Reminder.custom_name).delete(synchronize_session=False),
        "jar_records": owned_by_walkin(JarTracking, JarTracking.customer_name).delete(synchronize_session=False),
        "sales": sales.delete(synchronize_session=False),
    }
    # Converting a walk-in moves their sales but not their payments, so a
    # payment under this name can still belong to a profiled customer's sale.
    still_used = db.query(Sale.payment_id).filter(Sale.payment_id.isnot(None))
    deleted["payments"] = (
        owned_by_walkin(PaymentHistory, PaymentHistory.customer_name)
        .filter(PaymentHistory.id.notin_(still_used))
        .delete(synchronize_session=False)
    )
    if not any(deleted.values()):
        db.rollback()
        raise HTTPException(status_code=404, detail="Walk-in not found")

    db.query(ArchivedWalkin).filter(ArchivedWalkin.name == clean_name).delete()
    db.commit()
    return {"message": "Walk-in deleted successfully", "deleted": deleted}


@router.delete("/{customer_id}")
def delete_customer(customer_id: int, db: Session = Depends(get_db)):
    """Permanently delete a customer with all their sales, payments, jar records and reminders."""
    customer = db.query(Customer).filter(Customer.id == customer_id).first()
    if not customer:
        raise HTTPException(status_code=404, detail="Customer not found")

    # Linked accounts share payments and advance, so deleting one would leave
    # the others with a history that no longer adds up.
    has_children = db.query(Customer.id).filter(Customer.parent_customer_id == customer_id).first()
    if customer.parent_customer_id or has_children:
        raise HTTPException(status_code=400, detail="This account is linked. Unlink it before deleting.")

    total_due = (
        db.query(func.sum(Sale.due_amount))
        .filter(Sale.customer_id == customer_id)
        .scalar()
    ) or 0.0
    if total_due > 0:
        raise HTTPException(status_code=400, detail="Cannot delete customer with pending dues.")

    # Children first: sales also point to payments. One commit, so it is all or nothing.
    deleted = {}
    for label, model in (
        ("reminders", Reminder),
        ("jar_records", JarTracking),
        ("sales", Sale),
        ("payments", PaymentHistory),
    ):
        deleted[label] = (
            db.query(model).filter(model.customer_id == customer_id).delete(synchronize_session=False)
        )
    db.query(Customer).filter(Customer.id == customer_id).delete(synchronize_session=False)
    db.commit()
    return {"message": "Customer deleted successfully", "deleted": deleted}


@router.post("/convert-walkin")
def convert_walkin(payload: ConvertWalkIn, db: Session = Depends(get_db)):
    """Convert a walk-in customer into a new profiled customer."""
    walkin_name = (payload.customer_name or "").strip()
    if not walkin_name:
        raise HTTPException(status_code=400, detail="customer_name (walk-in) required")

    new_name = (payload.name or "").strip()
    if not new_name:
        raise HTTPException(status_code=400, detail="name (new profile) required")

    db.query(ArchivedWalkin).filter(ArchivedWalkin.name == walkin_name.lower()).delete()

    existing_profile = db.query(Customer).filter(func.lower(Customer.name) == func.lower(new_name)).first()
    if existing_profile:
        raise HTTPException(status_code=400, detail="A profiled customer with this name already exists")

    new_customer = Customer(
        name=new_name,
        phone=payload.phone.strip() if payload.phone else None,
        address=payload.address,
        fixed_price_per_jar=payload.fixed_price_per_jar,
        delivery_type=payload.delivery_type,
        active=True
    )
    db.add(new_customer)
    db.commit()
    db.refresh(new_customer)

    updated_sales = (
        db.query(Sale)
        .filter(Sale.customer_id.is_(None), func.trim(Sale.customer_name) == walkin_name)
        .update(
            {
                Sale.customer_id: new_customer.id,
                Sale.customer_name: new_customer.name,
            },
            synchronize_session=False,
        )
    )

    jt = db.query(JarTracking).filter(JarTracking.customer_id.is_(None), func.trim(JarTracking.customer_name) == walkin_name).first()
    if jt:
        jt.customer_id = new_customer.id
        jt.customer_name = new_customer.name
        db.add(jt)
    else:
        total_given = (
            db.query(func.coalesce(func.sum(Sale.total_jars - Sale.customer_own_jars), 0))
            .filter(Sale.customer_id == new_customer.id)
            .scalar()
        )

        total_returned = (
            db.query(func.coalesce(func.sum(Sale.our_jars_returned), 0))
            .filter(Sale.customer_id == new_customer.id)
            .scalar()
        )

        current_due = total_given - total_returned

        jt = db.query(JarTracking).filter(JarTracking.customer_id == new_customer.id).first()

        if jt:
            jt.our_jars_given = total_given
            jt.our_jars_returned = total_returned
            jt.current_due_jars = current_due
        else:
            jt = JarTracking(
                customer_id=new_customer.id,
                our_jars_given=total_given,
                our_jars_returned=total_returned,
                current_due_jars=current_due,
            )
            db.add(jt)

    db.commit()

    return {
        "message": f"Walk-in '{walkin_name}' converted to profiled '{new_customer.name}' successfully.",
        "customer_id": new_customer.id,
        "updated_sales": int(updated_sales),
    }


@router.get("/check-name")
def check_customer_name(name: str, db: Session = Depends(get_db)):
    clean = name.strip().lower()
    exists = (
        db.query(Customer)
        .filter(func.lower(Customer.name) == clean)
        .first()
    )
    return {"exists": bool(exists)}


@router.post("/update-activity-status")
def update_all_activity_statuses(db: Session = Depends(get_db)):
    """
    Update activity status for all customers based on their purchase patterns.
    This should be run after migration or periodically to refresh statuses.
    """
    status_counts = update_all_customers_activity_status(db)
    return {
        "message": "Activity statuses updated for all customers",
        "summary": status_counts
    }


@router.post("/{customer_id}/mark-inactive")
def mark_inactive(customer_id: int, db: Session = Depends(get_db)):
    """
    Manually mark a customer as inactive.
    """
    customer = db.query(Customer).filter(Customer.id == customer_id).first()
    if not customer:
        raise HTTPException(status_code=404, detail="Customer not found")
    
    success = mark_customer_inactive(customer_id, db)
    if success:
        return {"message": f"Customer {customer.name} marked as inactive"}
    else:
        raise HTTPException(status_code=500, detail="Failed to mark customer as inactive")



@router.post("/{customer_id}/link")
def link_customer_account(customer_id: int, parent_id: int, db: Session = Depends(get_db)):
    """
    Link a customer account to a parent account (e.g., shop to home).
    Only parent accounts (those without parent_customer_id) can have children.
    
    When linking:
    1. If either account has advance payment, use it to settle dues across both accounts (FIFO)
    2. Store any remaining advance in the parent account
    """
    customer = db.query(Customer).filter(Customer.id == customer_id).first()
    if not customer:
        raise HTTPException(status_code=404, detail="Customer not found")
    
    parent = db.query(Customer).filter(Customer.id == parent_id).first()
    if not parent:
        raise HTTPException(status_code=404, detail="Parent customer not found")
    
    # Prevent linking to a child account
    if parent.parent_customer_id is not None:
        raise HTTPException(status_code=400, detail="Cannot link to a child account. Please link to the parent account instead.")
    
    # Prevent self-linking
    if customer_id == parent_id:
        raise HTTPException(status_code=400, detail="Cannot link a customer to itself")
    
    # Prevent linking if already has a parent
    if customer.parent_customer_id is not None:
        raise HTTPException(status_code=400, detail="Customer is already linked to another account")
    
    # Groups are one level deep: dues and payments don't follow a child's own children
    if db.query(Customer.id).filter(Customer.parent_customer_id == customer_id).first():
        raise HTTPException(
            status_code=400,
            detail=f"{customer.name} already has linked accounts. Open {customer.name} and link {parent.name} there instead.",
        )
    
    print(f"🔗 LINKING ACCOUNTS: Customer {customer_id} ({customer.name}) → Parent {parent_id} ({parent.name})")
    
    # ⭐ NEW: Check if either account has advance payment
    customer_advance = customer.advance_payment or 0
    parent_advance = parent.advance_payment or 0
    total_advance = customer_advance + parent_advance
    
    print(f"   Customer advance: ₹{customer_advance}, Parent advance: ₹{parent_advance}, Total: ₹{total_advance}")
    
    # Link the accounts first
    customer.parent_customer_id = parent_id
    db.add(customer)
    db.flush()
    
    # ⭐ NEW: If there's any advance, use it to settle dues across both accounts
    settlement_message = None
    if total_advance > 0:
        print(f"   Found ₹{total_advance} in advance payments, settling dues...")
        
        # The parent holds the advance, and it settles dues across the whole group
        customer.advance_payment = 0
        parent.advance_payment = total_advance
        db.flush()
        remaining_advance, _, settled_count = apply_payment_fifo(parent_id, 0, db, include_advance=True)
        
        if settled_count > 0:
            settlement_message = f"Used ₹{total_advance - remaining_advance:.2f} advance to settle {settled_count} sale(s). Remaining advance: ₹{remaining_advance:.2f}"
        else:
            settlement_message = f"No dues to settle. ₹{remaining_advance:.2f} stored as advance in parent account."
    
    db.commit()
    
    response = {
        "message": f"Successfully linked {customer.name} to {parent.name}",
        "customer_id": customer_id,
        "parent_id": parent_id
    }
    
    if settlement_message:
        response["settlement_message"] = settlement_message
        response["advance_payment"] = parent.advance_payment
    
    return response


@router.post("/{customer_id}/unlink")
def unlink_customer_account(customer_id: int, db: Session = Depends(get_db)):
    """
    Unlink a customer account from its parent.
    
    Advance this account paid in is moved back to it. Refused while either side's
    payments have settled the other's sales: neither bill would add up alone.
    """
    customer = db.query(Customer).filter(Customer.id == customer_id).first()
    if not customer:
        raise HTTPException(status_code=404, detail="Customer not found")
    
    if customer.parent_customer_id is None:
        raise HTTPException(status_code=400, detail="Customer is not linked to any account")
    
    parent_id = customer.parent_customer_id
    parent, account_ids = get_linked_group(db, customer)
    own_advance = customer.advance_payment or 0
    others = [i for i in account_ids if i != customer_id]
    others_advance = (
        db.query(func.coalesce(func.sum(Customer.advance_payment), 0.0)).filter(Customer.id.in_(others)).scalar()
    )
    own_gap = ledger_gap(db, [customer_id], own_advance)
    others_gap = ledger_gap(db, others, others_advance)

    # Opposite gaps mean money crossed over. A gap on one side only is an old
    # mismatch in that account's records, which unlinking doesn't make worse.
    crossed = min(abs(own_gap), abs(others_gap)) if own_gap * others_gap < 0 else 0
    advance_moved = min(crossed, parent.advance_payment or 0) if own_gap < 0 else 0
    if crossed - advance_moved >= 1:
        payer, receiver = (customer.name, "the linked account") if own_gap < 0 else ("the linked account", customer.name)
        raise HTTPException(
            status_code=400,
            detail=f"Cannot unlink: ₹{crossed - advance_moved:.2f} paid by {payer} was used for {receiver}'s dues, "
            "so their separate bills would be wrong.",
        )

    if advance_moved > 0:
        parent.advance_payment -= advance_moved
        customer.advance_payment = own_advance + advance_moved
    customer.parent_customer_id = None
    db.commit()
    db.refresh(customer)
    
    return {
        "message": f"Successfully unlinked {customer.name}",
        "customer_id": customer_id,
        "previous_parent_id": parent_id,
        "advance_moved": advance_moved
    }


@router.get("/{customer_id}/linked-accounts")
def get_linked_accounts(customer_id: int, db: Session = Depends(get_db)):
    """
    Get all linked accounts (parent + children) for a customer.
    Returns the parent and all its children.
    """
    customer = db.query(Customer).filter(Customer.id == customer_id).first()
    if not customer:
        raise HTTPException(status_code=404, detail="Customer not found")
    
    # Determine the parent ID
    if customer.parent_customer_id:
        parent_id = customer.parent_customer_id
    else:
        parent_id = customer.id
    
    # Get parent
    parent = db.query(Customer).filter(Customer.id == parent_id).first()
    
    # Get all children
    children = db.query(Customer).filter(Customer.parent_customer_id == parent_id).all()
    
    return {
        "parent": parent,
        "children": children,
        "total_accounts": 1 + len(children)
    }


@router.get("/{customer_id}/combined-bill")
def get_combined_bill(customer_id: int, db: Session = Depends(get_db)):
    """
    Get combined bill for linked accounts.
    Includes sales, dues, and jar tracking for parent + all children.
    """
    customer = db.query(Customer).filter(Customer.id == customer_id).first()
    if not customer:
        raise HTTPException(status_code=404, detail="Customer not found")
    
    # Determine the parent ID
    if customer.parent_customer_id:
        parent_id = customer.parent_customer_id
    else:
        parent_id = customer.id
    
    # Get all linked accounts
    parent = db.query(Customer).filter(Customer.id == parent_id).first()
    children = db.query(Customer).filter(Customer.parent_customer_id == parent_id).all()
    all_accounts = [parent] + children
    all_ids = [acc.id for acc in all_accounts]
    
    # Get combined sales with dues
    due_sales = (
        db.query(Sale)
        .filter(Sale.customer_id.in_(all_ids), Sale.due_amount > 0)
        .order_by(Sale.date.desc())
        .all()
    )
    
    # Calculate totals
    total_due = sum(s.due_amount for s in due_sales)
    
    # Get jar tracking
    total_jars_due = 0
    for acc_id in all_ids:
        jt = db.query(JarTracking).filter(JarTracking.customer_id == acc_id).first()
        if jt:
            total_jars_due += jt.current_due_jars
    
    # Get last payment
    last_payment = (
        db.query(PaymentHistory)
        .filter(PaymentHistory.customer_id.in_(all_ids))
        .order_by(PaymentHistory.date.desc())
        .first()
    )
    
    return {
        "accounts": [{"id": acc.id, "name": acc.name, "type": "parent" if acc.id == parent_id else "child"} for acc in all_accounts],
        "total_due": float(total_due),
        "total_jars_due": int(total_jars_due),
        "pending_sales": [
            {
                "id": s.id,
                "customer_id": s.customer_id,
                "customer_name": next((acc.name for acc in all_accounts if acc.id == s.customer_id), ""),
                "date": s.date,
                "total_cost": s.total_cost,
                "amount_paid": s.amount_paid,
                "due_amount": s.due_amount,
            }
            for s in due_sales
        ],
        "last_payment": {
            "amount_paid": last_payment.amount_paid,
            "date": last_payment.date,
        } if last_payment else None,
    }
