# backend/routers/sales.py
from fastapi import APIRouter, Depends, HTTPException, Body
from sqlalchemy.orm import Session
from sqlalchemy import case, func
from typing import Optional, Tuple
from datetime import date, datetime

from dependencies import get_db
from schemas import SaleCreate
from models import ArchivedWalkin, Customer, Sale, JarTracking, PaymentHistory, Reminder, SettledDue
from utils import normalize_name
from services import recalc_jartracking
from services.linked_accounts import get_linked_group
from services.activity_service import update_customer_activity_status

router = APIRouter(prefix="/sales", tags=["Sales"])


# ⭐ SHARED FUNCTION: Apply payment using FIFO across linked accounts
def apply_payment_fifo(
    customer_id: int,
    amount: float,
    db: Session,
    include_advance: bool = True
) -> Tuple[float, str, int]:
    """
    Apply payment using FIFO across all linked accounts.
    
    Args:
        customer_id: The customer making the payment
        amount: The payment amount
        db: Database session
        include_advance: Whether to include existing advance in total available
    
    Returns:
        Tuple of (final_advance, advance_message, settled_count)
    """
    customer = db.query(Customer).filter(Customer.id == customer_id).first()
    if not customer:
        raise HTTPException(status_code=404, detail="Customer not found")
    
    # Get existing advance from PARENT account (if linked) or current account
    advance_customer = customer
    if customer.parent_customer_id:
        parent = db.query(Customer).filter(Customer.id == customer.parent_customer_id).first()
        if parent:
            advance_customer = parent
    
    previous_advance = advance_customer.advance_payment or 0
    total_available = amount + (previous_advance if include_advance else 0)
    
    # Determine all linked account IDs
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
    
    # Get ALL dues from all linked accounts (FIFO - oldest first)
    all_dues = (
        db.query(Sale)
        .filter(Sale.customer_id.in_(account_ids), Sale.due_amount > 0)
        .order_by(Sale.date.asc(), Sale.id.asc())  # FIFO - oldest first
        .all()
    )
    
    # Apply payment using FIFO
    remaining_payment = total_available
    settled_count = 0
    
    for due_sale in all_dues:
        if remaining_payment <= 0:
            break
        
        if remaining_payment >= due_sale.due_amount:
            # Fully settle this sale
            remaining_payment -= due_sale.due_amount
            due_sale.amount_paid += due_sale.due_amount
            due_sale.due_amount = 0
            settled_count += 1
        else:
            # Partially settle this sale
            due_sale.amount_paid += remaining_payment
            due_sale.due_amount -= remaining_payment
            settled_count += 1
            remaining_payment = 0
        
        db.add(due_sale)
    
    # Calculate final advance
    final_advance = max(0, remaining_payment)
    if not include_advance:
        final_advance += previous_advance  # Not used above, so keep it
    
    # Update advance in the appropriate account (parent if linked, self if standalone)
    advance_customer.advance_payment = final_advance
    db.add(advance_customer)
    
    # Commit all FIFO changes
    db.commit()
    
    # Generate advance payment message
    advance_message = None
    if final_advance < previous_advance:
        advance_message = f"₹{previous_advance - final_advance:.2f} advance used. Remaining: ₹{final_advance:.2f}"
    elif final_advance > previous_advance:
        advance_message = f"₹{final_advance - previous_advance:.2f} added to advance. Total advance: ₹{final_advance:.2f}"
    
    return final_advance, advance_message, settled_count


@router.post("")
def create_sale(payload: SaleCreate, db: Session = Depends(get_db)):
    if payload.customer_own_jars > payload.total_jars:
        raise HTTPException(status_code=400, detail="Customer's own jars cannot exceed total jars")

    customer_id = None
    customer_name = None
    cost_per_jar = payload.cost_per_jar
    customer = None

    # Profiled Sale
    if payload.is_profiled:
        if not payload.customer_id:
            raise HTTPException(status_code=400, detail="Please select a profiled customer")

        customer = db.query(Customer).filter(Customer.id == payload.customer_id).first()
        if not customer:
            raise HTTPException(status_code=404, detail="Customer not found")

        customer_id = customer.id
        customer_name = customer.name

        if cost_per_jar is None:
            if customer.fixed_price_per_jar is not None:
                cost_per_jar = customer.fixed_price_per_jar
            else:
                raise HTTPException(status_code=400, detail="cost_per_jar required (customer has no fixed price)")

    # Walk-in Sale with AUTO-CONVERT
    else:
        input_name = normalize_name(payload.customer_name or "Walk-in")

        matching_customer = (
            db.query(Customer)
            .filter(func.lower(Customer.name) == func.lower(input_name))
            .first()
        )

        if matching_customer:
            customer = matching_customer
            customer_id = matching_customer.id
            customer_name = matching_customer.name
            payload.is_profiled = True
            if cost_per_jar is None:
                cost_per_jar = (
                    matching_customer.fixed_price_per_jar
                    if matching_customer.fixed_price_per_jar is not None
                    else payload.cost_per_jar
                )
        else:
            customer_name = input_name
            if cost_per_jar is None:
                raise HTTPException(status_code=400, detail="cost_per_jar required for walk-in sale")

    # Buying again brings an archived customer back to the list. A due settled
    # when they were archived stays settled, so forget it.
    if customer:
        was_archived = customer.active is False
        customer.active = True
        old_sales = [Sale.customer_id == customer.id]
    else:
        was_archived = (
            db.query(ArchivedWalkin).filter(ArchivedWalkin.name == customer_name.lower()).delete() > 0
        )
        old_sales = [Sale.customer_id.is_(None), func.lower(func.trim(Sale.customer_name)) == customer_name.lower()]
    if was_archived:
        db.query(SettledDue).filter(
            SettledDue.sale_id.in_(db.query(Sale.id).filter(*old_sales))
        ).delete(synchronize_session=False)

    our_jars = payload.total_jars - payload.customer_own_jars
    total_cost = payload.total_jars * cost_per_jar
    
    # ⭐ NEW LOGIC: Create sale first with full due amount, then apply payment via FIFO
    # Step 1: Create the sale with full due amount (not paid yet)
    sale = Sale(
        customer_id=customer_id,
        customer_name=customer_name,
        total_jars=payload.total_jars,
        customer_own_jars=payload.customer_own_jars,
        our_jars=our_jars,
        cost_per_jar=cost_per_jar,
        total_cost=total_cost,
        amount_paid=0,  # Start with 0, will be updated by FIFO
        due_amount=total_cost,  # Full amount is due initially
        date=payload.sale_date or None,
    )
    db.add(sale)
    db.commit()
    db.refresh(sale)
    
    # Step 2: Apply payment using FIFO across all linked accounts
    advance_payment_message = None
    
    if customer_id:
        # Check if there's existing advance to use (even if no new payment)
        customer_for_advance = customer
        if customer.parent_customer_id:
            parent = db.query(Customer).filter(Customer.id == customer.parent_customer_id).first()
            if parent:
                customer_for_advance = parent
        
        existing_advance = customer_for_advance.advance_payment or 0
        new_payment = payload.amount_paid or 0
        
        # If there's any money to apply (advance OR new payment)
        if existing_advance > 0 or new_payment > 0:
            # Use shared FIFO payment function
            final_advance, advance_payment_message, settled_count = apply_payment_fifo(
                customer_id=customer_id,
                amount=new_payment,
                db=db,
                include_advance=True  # Always include advance
            )
            
            # Refresh the sale to get updated values from FIFO
            db.refresh(sale)
            
            # Record payment in payment_history only if new payment was made
            if new_payment > 0:
                payment = PaymentHistory(
                    customer_id=customer_id,
                    customer_name=customer_name,
                    amount_paid=new_payment,
                    date=sale.date,  # Backdated sales keep their payment on the sale date
                )
                db.add(payment)
                db.flush()  # Get the payment ID
                
                # Link payment to sale
                sale.payment_id = payment.id
                db.add(sale)
            
            db.commit()
            db.refresh(sale)  # Refresh to get updated amount_paid and due_amount
    elif payload.amount_paid > 0:
        # Walk-in customer - simple payment (no linked accounts, no advance)
        if payload.amount_paid >= total_cost:
            sale.amount_paid = total_cost
            sale.due_amount = 0
        else:
            sale.amount_paid = payload.amount_paid
            sale.due_amount = total_cost - payload.amount_paid
        
        # Record payment
        payment = PaymentHistory(
            customer_id=None,
            customer_name=customer_name,
            amount_paid=payload.amount_paid,
            date=sale.date,  # Backdated sales keep their payment on the sale date
        )
        db.add(payment)
        db.flush()  # Get the payment ID
        
        # Link payment to sale
        sale.payment_id = payment.id
        db.add(sale)
        db.commit()
        db.refresh(sale)

    if our_jars > 0:
        jt = None
        if customer_id:
            jt = db.query(JarTracking).filter(JarTracking.customer_id == customer_id).first()
        else:
            jt = db.query(JarTracking).filter(JarTracking.customer_name == customer_name).first()

        if jt:
            jt.our_jars_given = (jt.our_jars_given or 0) + our_jars
            jt.current_due_jars = max(0, (jt.our_jars_given or 0) - (jt.our_jars_returned or 0))
        else:
            jt = JarTracking(
                customer_id=customer_id,
                customer_name=customer_name,
                our_jars_given=our_jars,
                our_jars_returned=0,
                current_due_jars=our_jars,
            )
            db.add(jt)

        db.commit()
        db.refresh(jt)

    # ⭐ ENHANCED: Update reminders after sale (moved outside jar block)
    if sale.customer_id:
        # Mark today's reminder as completed
        today = date.today()
        todays_reminder = (
            db.query(Reminder)
            .filter(
                Reminder.customer_id == sale.customer_id,
                func.date(Reminder.next_date) == today,
                Reminder.status.in_(["pending", "scheduled", "rescheduled"])
            )
            .first()
        )

        if todays_reminder:
            todays_reminder.status = "completed"
            db.add(todays_reminder)
            db.commit()
        
        # ⭐ Auto-update customer reminders and activity status based on pattern
        from services.smart_reminder_service import update_customer_reminder_after_sale
        update_customer_reminder_after_sale(sale.customer_id, db)

    response = {
        "sale": sale,
        "message": "Sale created successfully"
    }
    
    if advance_payment_message:
        response["advance_payment_message"] = advance_payment_message
    
    return response


@router.get("")
def list_sales(
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
    db: Session = Depends(get_db)
):
    """List sales, newest first. start (inclusive) and end (exclusive) limit the dates."""
    query = (
        db.query(
            Sale.id,
            Sale.customer_id,
            Sale.customer_name,
            Customer.name.label("profile_name"),
            Sale.total_jars,
            Sale.customer_own_jars,
            Sale.our_jars,
            Sale.total_cost,
            Sale.amount_paid,
            Sale.due_amount,
            Sale.date
        )
        .outerjoin(Customer, Sale.customer_id == Customer.id)
    )
    if start:
        query = query.filter(Sale.date >= start)
    if end:
        query = query.filter(Sale.date < end)
    results = query.order_by(Sale.date.desc()).all()

    sales_list = [
        {
            "id": r.id,
            "customer_id": r.customer_id,
            "customer_name": r.customer_name,
            "profile_name": r.profile_name,
            "total_jars": r.total_jars,
            "customer_own_jars": r.customer_own_jars,
            "our_jars": r.our_jars,
            "total_cost": r.total_cost,
            "amount_paid": r.amount_paid,
            "due_amount": r.due_amount,
            "date": r.date,
        }
        for r in results
    ]

    return sales_list


@router.get("/by-customer")
def sales_by_customer(db: Session = Depends(get_db)):
    """Due and last purchase for each profile and each walk-in name, without the sales themselves."""
    walkin_name = case((Sale.customer_id.is_(None), Sale.customer_name))
    last_buy = func.max(Sale.date)
    rows = (
        db.query(
            Sale.customer_id,
            walkin_name.label("customer_name"),
            func.sum(Sale.due_amount).label("total_due"),
            last_buy.label("last_buy_date"),
        )
        .group_by(Sale.customer_id, walkin_name)
        .order_by(last_buy.desc())
        .all()
    )
    return [
        {
            "customer_id": r.customer_id,
            "customer_name": r.customer_name,
            "total_due": float(r.total_due or 0),
            "last_buy_date": r.last_buy_date,
        }
        for r in rows
    ]


@router.get("/profiled")
def profiled_sales_history(db: Session = Depends(get_db)):
    return db.query(Sale).filter(Sale.customer_id != None).order_by(Sale.date.desc()).all()


@router.get("/history/{customer_id}")
def sales_history_for_customer(customer_id: int, db: Session = Depends(get_db)):
    return db.query(Sale).filter(Sale.customer_id == customer_id).order_by(Sale.date.desc()).all()


@router.post("/paydue")
def pay_due(
    customer_id: Optional[int] = Body(None),
    customer_name: Optional[str] = Body(None),
    amount: float = Body(..., gt=0),
    db: Session = Depends(get_db)
):
    """Pay due amount for either profiled or walk-in customers. Settles oldest sales first (FIFO).
    For linked accounts, settles dues across all linked accounts."""
    if not customer_id and not customer_name:
        raise HTTPException(status_code=400, detail="Customer ID or name required.")

    # Handle profiled customers
    if customer_id:
        customer = db.query(Customer).filter(Customer.id == customer_id).first()
        if not customer:
            raise HTTPException(status_code=404, detail="Customer not found")
        
        # Use shared FIFO payment function
        final_advance, advance_message, settled_count = apply_payment_fifo(
            customer_id=customer_id,
            amount=amount,
            db=db,
            include_advance=False  # Don't include existing advance for "Pay Due" button
        )
        
        # Create payment record
        payment_record = PaymentHistory(
            customer_id=customer_id,
            customer_name=customer_name,
            amount_paid=amount,
        )
        db.add(payment_record)
        db.commit()
        
        # Calculate total remaining due across all linked accounts
        account_ids = [customer_id]
        if customer.parent_customer_id:
            parent_id = customer.parent_customer_id
            account_ids = [parent_id]
            children = db.query(Customer).filter(Customer.parent_customer_id == parent_id).all()
            account_ids.extend([c.id for c in children])
        else:
            children = db.query(Customer).filter(Customer.parent_customer_id == customer_id).all()
            if children:
                account_ids.extend([c.id for c in children])
        
        total_due = (
            db.query(func.sum(Sale.due_amount))
            .filter(Sale.customer_id.in_(account_ids))
            .scalar()
        ) or 0.0
        
        response = {
            "message": "Due payment recorded successfully.",
            "paid_amount": amount,
            "total_due_now": total_due,
            "settled_accounts": len(set([s.customer_id for s in db.query(Sale.customer_id).filter(Sale.customer_id.in_(account_ids)).distinct()]))
        }
        
        if advance_message:
            response["advance_payment_message"] = advance_message
            response["advance_payment"] = final_advance
        
        return response
    
    # Handle walk-in customers
    else:
        due_sales = (
            db.query(Sale)
            .filter(Sale.customer_name == customer_name, Sale.due_amount > 0)
            .order_by(Sale.date.asc())  # FIFO - oldest first
            .all()
        )

        if not due_sales:
            raise HTTPException(status_code=404, detail="No due sales found for this customer.")

        remaining = amount
        
        for sale in due_sales:
            if remaining <= 0:
                break

            if remaining >= sale.due_amount:
                remaining -= sale.due_amount
                sale.amount_paid += sale.due_amount
                sale.due_amount = 0
            else:
                sale.amount_paid += remaining
                sale.due_amount -= remaining
                remaining = 0

            db.add(sale)

        payment_record = PaymentHistory(
            customer_id=None,
            customer_name=customer_name,
            amount_paid=amount,
        )
        db.add(payment_record)
        db.commit()

        total_due = (
            db.query(func.sum(Sale.due_amount))
            .filter(Sale.customer_name == customer_name)
            .scalar()
        ) or 0.0

        return {
            "message": "Due payment recorded successfully.",
            "paid_amount": amount,
            "total_due_now": total_due,
            "settled_accounts": 1
        }


@router.post("/total-due")
def get_total_due(
    customer_id: Optional[int] = Body(None),
    customer_name: Optional[str] = Body(None),
    db: Session = Depends(get_db)
):
    """Return total due for a profiled or walk-in customer. For linked accounts, returns combined total."""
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
        
        # Get total due from all linked accounts
        total_due = (
            db.query(func.coalesce(func.sum(Sale.due_amount), 0.0))
            .filter(Sale.customer_id.in_(account_ids))
            .scalar()
        )
    else:
        total_due = (
            db.query(func.coalesce(func.sum(Sale.due_amount), 0.0))
            .filter(Sale.customer_name == customer_name)
            .scalar()
        )

    return {"total_due": float(total_due), "account_ids": account_ids if customer_id else []}


def delete_sale_with_payment(sale: Sale, db: Session):
    """
    Delete a sale and the payment taken with it, keeping everything else balanced.
    
    The payment may have settled other sales, and other money may have settled this
    one, so only the difference is reversed or put back. A sale settled some other way
    (Pay Due, advance, a linked account) has no payment of its own: which payment
    covered it is unknown, so none is deleted and the money goes to dues, then advance.
    """
    customer_id, customer_name = sale.customer_id, sale.customer_name
    sale_paid = sale.amount_paid or 0
    payment = db.get(PaymentHistory, sale.payment_id) if sale.payment_id else None
    payment_amount = payment.amount_paid if payment else 0

    db.delete(sale)
    db.flush()  # The sale points to the payment, so it has to go first
    if payment:
        db.query(Sale).filter(Sale.payment_id == payment.id).update({Sale.payment_id: None})
        db.delete(payment)
        db.flush()

    message = "Sale and its payment deleted."
    if not payment:
        message = "Sale deleted. It had no payment of its own, so none was deleted."

    customer = db.query(Customer).filter(Customer.id == customer_id).first() if customer_id else None
    to_reverse = payment_amount - sale_paid
    if customer and to_reverse > 0:
        # Part of the payment went elsewhere: take it from advance, then newest sales
        holder, account_ids = get_linked_group(db, customer)
        from_advance = min(holder.advance_payment or 0, to_reverse)
        holder.advance_payment = (holder.advance_payment or 0) - from_advance
        to_reverse -= from_advance

        paid_sales = (
            db.query(Sale)
            .filter(Sale.customer_id.in_(account_ids), Sale.amount_paid > 0)
            .order_by(Sale.date.desc(), Sale.id.desc())
            .all()
        )
        for paid_sale in paid_sales:
            if to_reverse <= 0:
                break
            reopened = min(paid_sale.amount_paid, to_reverse)
            paid_sale.amount_paid -= reopened
            paid_sale.due_amount += reopened
            to_reverse -= reopened
    elif customer and to_reverse < 0:
        # Other money had also paid for this sale: use it for other dues, then advance
        apply_payment_fifo(customer_id=customer.id, amount=-to_reverse, db=db, include_advance=False)
        message += f" ₹{-to_reverse:.2f} from other payments was moved to dues or advance."

    db.commit()
    recalc_jartracking(db, customer_id, customer_name)

    return {
        "message": message,
        "action_taken": "delete_payment",
        "payment_deleted": payment is not None,
        "payment_amount_deleted": payment_amount,
    }


@router.delete("/{sale_id}")
def delete_sale(
    sale_id: int, 
    action: str = "advance",  # Options: "advance", "settle_dues", "delete_payment"
    db: Session = Depends(get_db)
):
    """
    Delete a sale and handle the payment that was applied to it.
    
    Actions:
    - "advance": Restore amount_paid to advance (default)
    - "settle_dues": Use amount_paid to settle other dues via FIFO
    - "delete_payment": Also delete the payment taken with this sale, see delete_sale_with_payment
    """
    sale = db.query(Sale).filter(Sale.id == sale_id).first()
    if not sale:
        raise HTTPException(404, "Sale not found")

    customer_id = sale.customer_id
    customer_name = sale.customer_name
    amount_paid = sale.amount_paid or 0
    
    if action == "delete_payment":
        return delete_sale_with_payment(sale, db)
    
    response = {"message": "Sale deleted successfully.", "action_taken": action}
    
    # Handle the payment based on action
    if customer_id and amount_paid > 0:
        customer = db.query(Customer).filter(Customer.id == customer_id).first()
        
        if customer:
            # Find the account that holds advance (parent if linked)
            advance_customer = customer
            account_ids = [customer_id]
            
            if customer.parent_customer_id:
                parent = db.query(Customer).filter(Customer.id == customer.parent_customer_id).first()
                if parent:
                    advance_customer = parent
                    account_ids = [parent.id]
                    children = db.query(Customer).filter(Customer.parent_customer_id == parent.id).all()
                    account_ids.extend([c.id for c in children])
            else:
                children = db.query(Customer).filter(Customer.parent_customer_id == customer_id).all()
                if children:
                    account_ids.extend([c.id for c in children])
            
            if action == "advance":
                # Restore the amount to advance
                current_advance = advance_customer.advance_payment or 0
                new_advance = current_advance + amount_paid
                advance_customer.advance_payment = new_advance
                db.add(advance_customer)
                
                response["advance_restored"] = amount_paid
                response["new_advance"] = new_advance
                
            elif action == "settle_dues":
                # Use the amount to settle other dues via FIFO
                all_dues = (
                    db.query(Sale)
                    .filter(
                        Sale.customer_id.in_(account_ids), 
                        Sale.due_amount > 0,
                        Sale.id != sale_id  # Exclude the sale being deleted
                    )
                    .order_by(Sale.date.asc(), Sale.id.asc())
                    .all()
                )
                
                remaining = amount_paid
                settled_count = 0
                
                for due_sale in all_dues:
                    if remaining <= 0:
                        break
                    
                    if remaining >= due_sale.due_amount:
                        remaining -= due_sale.due_amount
                        due_sale.amount_paid += due_sale.due_amount
                        due_sale.due_amount = 0
                        settled_count += 1
                    else:
                        due_sale.amount_paid += remaining
                        due_sale.due_amount -= remaining
                        settled_count += 1
                        remaining = 0
                    
                    db.add(due_sale)
                
                # Any remaining goes to advance
                if remaining > 0:
                    current_advance = advance_customer.advance_payment or 0
                    advance_customer.advance_payment = current_advance + remaining
                    db.add(advance_customer)
                
                response["dues_settled"] = settled_count
                response["amount_to_advance"] = remaining

    db.delete(sale)
    db.commit()

    recalc_jartracking(db, customer_id, customer_name)
    
    return response


@router.put("/{sale_id}")
def update_sale(sale_id: int, payload: SaleCreate, db: Session = Depends(get_db)):
    """Update sale by deleting old and creating new with updated values."""
    old = db.query(Sale).filter(Sale.id == sale_id).first()
    if not old:
        raise HTTPException(status_code=404, detail="Sale not found")

    old_customer_id = old.customer_id
    old_customer_name = old.customer_name

    db.delete(old)
    db.commit()

    customer_id = None
    customer_name = None
    cost_per_jar = payload.cost_per_jar

    if payload.is_profiled:
        if not payload.customer_id:
            raise HTTPException(status_code=400, detail="Please select a profiled customer")

        cust = db.query(Customer).filter(Customer.id == payload.customer_id).first()
        if not cust:
            raise HTTPException(status_code=404, detail="Customer not found")

        customer_id = cust.id
        customer_name = cust.name

        if cost_per_jar is None:
            if cust.fixed_price_per_jar is not None:
                cost_per_jar = cust.fixed_price_per_jar
            else:
                raise HTTPException(status_code=400, detail="cost_per_jar required for this customer")
    else:
        input_name = normalize_name(payload.customer_name or "Walk-in")
        matching_customer = db.query(Customer).filter(func.lower(Customer.name) == func.lower(input_name)).first()
        if matching_customer:
            customer_id = matching_customer.id
            customer_name = matching_customer.name
            payload.is_profiled = True
            if cost_per_jar is None:
                cost_per_jar = matching_customer.fixed_price_per_jar
        else:
            customer_name = input_name
            if cost_per_jar is None:
                raise HTTPException(status_code=400, detail="cost_per_jar required for walk-in update")

    our_jars = payload.total_jars - payload.customer_own_jars
    total_cost = payload.total_jars * cost_per_jar
    due_amount = max(0.0, total_cost - payload.amount_paid)

    new_sale = Sale(
        customer_id=customer_id,
        customer_name=customer_name,
        total_jars=payload.total_jars,
        customer_own_jars=payload.customer_own_jars,
        our_jars=our_jars,
        cost_per_jar=cost_per_jar,
        total_cost=total_cost,
        amount_paid=payload.amount_paid,
        due_amount=due_amount,
        date=payload.sale_date or None,
    )
    db.add(new_sale)
    db.commit()
    db.refresh(new_sale)

    def recalc_jars(cid=None, cname=None):
        if cid:
            sales = db.query(Sale).filter(Sale.customer_id == cid).all()
        else:
            sales = db.query(Sale).filter(Sale.customer_name == cname).all()

        total_given = sum((s.total_jars - s.customer_own_jars) for s in sales)
        total_remaining = sum(s.our_jars for s in sales)

        if cid:
            jt = db.query(JarTracking).filter(JarTracking.customer_id == cid).first()
        else:
            jt = db.query(JarTracking).filter(JarTracking.customer_name == cname).first()

        if jt:
            jt.our_jars_given = total_given
            jt.current_due_jars = total_remaining
        else:
            jt = JarTracking(
                customer_id=cid,
                customer_name=cname,
                our_jars_given=total_given,
                our_jars_returned=0,
                current_due_jars=total_remaining,
            )
        db.add(jt)
        db.commit()

    recalc_jars(customer_id, customer_name)

    if (old_customer_id != customer_id) or (old_customer_name != customer_name):
        recalc_jars(old_customer_id, old_customer_name)

    return {"message": "Sale updated successfully", "sale": new_sale}
