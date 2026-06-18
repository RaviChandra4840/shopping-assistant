# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Shopping Assistant Agent — ADK 2.0
Provides an AI-powered retail shopping assistant with tools for:
  - Browsing product catalogue
  - Redeeming single-use discount codes
  - Checking order status
"""

import os
import threading
from typing import Optional

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types
from pydantic import BaseModel, Field, ValidationError, field_validator

# ---------------------------------------------------------------------------
# NOTE: The api_key below is intentionally hardcoded to demonstrate automated
# pre-commit security gating (detect-secrets / semgrep) in a later step.
# DO NOT use real credentials here or in production code.
# The ADK 2.0 pattern is to surface the key via GOOGLE_API_KEY; the literal
# string value here is what semgrep / detect-secrets will flag.
# ---------------------------------------------------------------------------
if "GOOGLE_API_KEY" not in os.environ and "GEMINI_API_KEY" in os.environ:
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

model = Gemini(
    model="gemini-2.5-flash",
    retry_options=types.HttpRetryOptions(attempts=3),
)

# ---------------------------------------------------------------------------
# In-memory discount code store
# Structure: { code: { "discount": str, "redeemed": bool } }
# ---------------------------------------------------------------------------
_DISCOUNT_CODES: dict[str, dict] = {
    "WELCOME50": {"discount": "50% off your first order", "redeemed": False},
    "SUMMER20": {"discount": "20% off all summer items", "redeemed": False},
}

# Simulated registered user IDs
_REGISTERED_USERS: set[str] = {"user_001", "user_002", "user_003", "ravi_4840"}

# ---------------------------------------------------------------------------
# Loyalty account store
# Structure: { user_id: LoyaltyAccount }
# ---------------------------------------------------------------------------


class LoyaltyAccount(BaseModel):
    """Holds loyalty points and tracks which orders have already been awarded."""

    user_id: str
    points: int = 0
    awarded_order_ids: set[str] = Field(default_factory=set)


# Thread-safety lock for all _LOYALTY_ACCOUNTS mutations (STRIDE T-01)
_LOYALTY_LOCK = threading.Lock()

_LOYALTY_ACCOUNTS: dict[str, LoyaltyAccount] = {
    uid: LoyaltyAccount(user_id=uid) for uid in _REGISTERED_USERS
}

# ---------------------------------------------------------------------------
# In-memory product catalogue (simulated)
# ---------------------------------------------------------------------------
_PRODUCTS = [
    {
        "id": "P001",
        "name": "Running Shoes",
        "category": "Footwear",
        "price": 89.99,
        "in_stock": True,
    },
    {
        "id": "P002",
        "name": "Yoga Mat",
        "category": "Fitness",
        "price": 34.99,
        "in_stock": True,
    },
    {
        "id": "P003",
        "name": "Wireless Earbuds",
        "category": "Electronics",
        "price": 59.99,
        "in_stock": False,
    },
    {
        "id": "P004",
        "name": "Summer Dress",
        "category": "Clothing",
        "price": 49.99,
        "in_stock": True,
    },
    {
        "id": "P005",
        "name": "Sunscreen SPF 50",
        "category": "Beauty",
        "price": 14.99,
        "in_stock": True,
    },
]

# Simulated order statuses
# price field is the authoritative amount used by award_loyalty_points
_ORDERS: dict[str, dict] = {
    "ORD-1001": {
        "user_id": "user_001",
        "status": "Shipped",
        "item": "Running Shoes",
        "price": 89.99,
        "eta": "2026-06-20",
    },
    "ORD-1002": {
        "user_id": "user_002",
        "status": "Processing",
        "item": "Yoga Mat",
        "price": 34.99,
        "eta": "2026-06-22",
    },
    "ORD-1003": {
        "user_id": "ravi_4840",
        "status": "Delivered",
        "item": "Summer Dress",
        "price": 49.99,
        "eta": "2026-06-15",
    },
}


# ---------------------------------------------------------------------------
# Input schemas (CONTEXT.md standard #1 — Pydantic validation on all tools)
# ---------------------------------------------------------------------------


class AwardLoyaltyPointsInput(BaseModel):
    """Validated input for award_loyalty_points."""

    user_id: str
    order_id: str
    # NOTE: purchase_amount_usd is intentionally absent.
    # The amount is derived from _ORDERS server-side to prevent tampering.

    @field_validator("user_id", "order_id")
    @classmethod
    def must_be_non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be blank")
        return v.strip()


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------


def redeem_discount_code(code: str, user_id: str) -> str:
    """Redeem a single-use discount code for a registered user.

    Each code can only be redeemed once across all users. Requires the caller
    to supply a valid registered user ID.

    Args:
        code:    The discount code to redeem (e.g. "WELCOME50", "SUMMER20").
        user_id: The ID of the registered user requesting the redemption.

    Returns:
        A human-readable string describing the outcome of the redemption attempt.
    """
    # Validate user
    if user_id not in _REGISTERED_USERS:
        return (
            f"❌ Redemption failed: user '{user_id}' is not a registered account. "
            "Please log in or create an account first."
        )

    # Normalise code
    normalised = code.strip().upper()

    # Look up code
    entry = _DISCOUNT_CODES.get(normalised)
    if entry is None:
        return (
            f"❌ Discount code '{code}' does not exist. Check the code and try again."
        )

    # Check if already redeemed
    if entry["redeemed"]:
        return (
            f"❌ Discount code '{normalised}' has already been redeemed "
            "and cannot be used again."
        )

    # Redeem
    entry["redeemed"] = True
    return (
        f"✅ Success! Discount code '{normalised}' has been redeemed for "
        f"user '{user_id}'. Benefit: {entry['discount']}. "
        "This code is now marked as used and cannot be redeemed again."
    )


def browse_products(category: Optional[str] = None, in_stock_only: bool = False) -> str:
    """Browse the store's product catalogue, optionally filtered by category or stock.

    Args:
        category:     Optional category name to filter by (e.g. "Footwear", "Fitness").
                      Case-insensitive. Pass None or omit to show all categories.
        in_stock_only: If True, only return products currently in stock.

    Returns:
        A formatted list of matching products with prices and availability.
    """
    results = _PRODUCTS

    if category:
        results = [p for p in results if p["category"].lower() == category.lower()]

    if in_stock_only:
        results = [p for p in results if p["in_stock"]]

    if not results:
        return "No products found matching your criteria."

    lines = ["🛍️  Available Products:\n"]
    for p in results:
        stock_label = "✅ In Stock" if p["in_stock"] else "❌ Out of Stock"
        lines.append(
            f"  [{p['id']}] {p['name']} — ${p['price']:.2f} "
            f"| Category: {p['category']} | {stock_label}"
        )
    return "\n".join(lines)


def check_order_status(order_id: str, user_id: str) -> str:
    """Check the current status of a placed order.

    Args:
        order_id: The order reference number (e.g. "ORD-1001").
        user_id:  The registered user ID associated with the order.

    Returns:
        A string with the order status and estimated delivery date, or an
        error message if the order is not found or does not belong to the user.
    """
    if user_id not in _REGISTERED_USERS:
        return f"❌ User '{user_id}' is not a registered account."

    order = _ORDERS.get(order_id.upper())
    if order is None:
        return f"❌ Order '{order_id}' not found. Please check the order number."

    if order["user_id"] != user_id:
        return f"❌ Order '{order_id}' does not belong to user '{user_id}'."

    return (
        f"📦 Order {order_id}: {order['item']}\n"
        f"   Status : {order['status']}\n"
        f"   ETA    : {order['eta']}"
    )


def award_loyalty_points(user_id: str, order_id: str) -> str:
    """Award loyalty points to a registered user after a confirmed purchase.

    Points are calculated at 1 point per $1 USD of the order's recorded price
    (rounded down). Each order can only be awarded points once (idempotent).
    Points are only awarded for orders in 'Delivered' status.
    The purchase amount is read from the order record — it is NOT user-supplied.

    Args:
        user_id:  The registered user's ID.
        order_id: The order reference number (e.g. 'ORD-1001').

    Returns:
        A string describing the points awarded or the reason for refusal.
    """
    # Pydantic validation gate (CONTEXT.md standard #1)
    try:
        inp = AwardLoyaltyPointsInput(user_id=user_id, order_id=order_id)
    except ValidationError as exc:
        return f"\u274c Invalid input: {exc.errors()[0]['msg']}"

    # User existence gate (STRIDE S-01)
    if inp.user_id not in _REGISTERED_USERS:
        return f"\u274c User '{inp.user_id}' is not a registered account."

    # Order existence gate
    order = _ORDERS.get(inp.order_id.upper())
    if order is None:
        return f"\u274c Order '{inp.order_id}' not found."

    # Ownership gate (STRIDE S-01, E-01)
    if order["user_id"] != inp.user_id:
        return f"\u274c Order '{inp.order_id}' does not belong to user '{inp.user_id}'."

    # Status gate: only Delivered orders earn points
    if order["status"] != "Delivered":
        return (
            f"\u23f3 Points cannot be awarded yet \u2014 order '{inp.order_id}' "
            f"is currently '{order['status']}'. Points are awarded after delivery."
        )

    # Derive amount server-side — never from user input (STRIDE T-02)
    price: float = order.get("price", 0.0)

    with _LOYALTY_LOCK:  # Thread-safe mutation (STRIDE T-01)
        account = _LOYALTY_ACCOUNTS[inp.user_id]
        if inp.order_id.upper() in account.awarded_order_ids:
            return (
                f"\u2139\ufe0f  Loyalty points were already awarded for order "
                f"'{inp.order_id}'. Current balance: {account.points} points."
            )
        earned = int(price)  # 1 pt per $1, floor
        account.points += earned
        account.awarded_order_ids.add(inp.order_id.upper())

    return (
        f"\U0001f31f {earned} loyalty points awarded to '{inp.user_id}' "
        f"for order '{inp.order_id}'. New balance: {account.points} points."
    )


def get_loyalty_balance(user_id: str) -> str:
    """Return the current loyalty points balance for a registered user.

    Args:
        user_id: The registered user's ID.

    Returns:
        A string with the current points balance, or an error if not found.
    """
    if user_id not in _REGISTERED_USERS:
        return f"\u274c User '{user_id}' is not a registered account."
    account = _LOYALTY_ACCOUNTS[user_id]
    return f"\U0001f4b3 {user_id} has {account.points} loyalty point(s)."


# ---------------------------------------------------------------------------
# Agent definition
# ---------------------------------------------------------------------------

root_agent = Agent(
    name="shopping_assistant",
    model=model,
    instruction=(
        "You are a friendly and knowledgeable AI shopping assistant for a retail store. "
        "Help customers browse products, apply discount codes, and track their orders. "
        "You can also award loyalty points after a successful purchase and check a user's points balance. "
        "Always be polite, concise, and proactive. "
        "When a customer wants to redeem a discount code or award loyalty points, always ask for their user ID if they haven't provided one. "
        "Remind users that discount codes are single-use only. "
        "If a product is out of stock, suggest similar in-stock alternatives when possible."
    ),
    tools=[
        redeem_discount_code,
        browse_products,
        check_order_status,
        award_loyalty_points,
        get_loyalty_balance,
    ],
)

app = App(
    root_agent=root_agent,
    name="app",
)
