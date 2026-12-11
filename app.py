import copy
import json
import re
import uuid
from pathlib import Path

import streamlit as st
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

DATASET_ID = "NPCI/tau-indian-banking"
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


@st.cache_resource(show_spinner="Loading the local language model (first run may take a few minutes)...")
def load_local_llm():
    """Downloads open model weights once, then runs inference locally. No inference API is used."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return tokenizer, model, device


@st.cache_resource(show_spinner="Loading the synthetic NPCI banking dataset...")
def load_database():
    local_dir = snapshot_download(repo_id=DATASET_ID, repo_type="dataset")
    matches = list(Path(local_dir).rglob("db.json"))
    if not matches:
        raise FileNotFoundError("Could not find db.json in the downloaded NPCI dataset.")
    with matches[0].open("r", encoding="utf-8") as f:
        db = json.load(f)
    if not isinstance(db.get("customers"), dict) or not db["customers"]:
        raise ValueError("The downloaded db.json does not contain a valid customers dictionary.")
    return db


def customer_record(customer_id, db):
    customers = db.get("customers", {})
    customer = customers.get(str(customer_id)) if isinstance(customers, dict) else None
    return customer


def related_records(customer_id, kind, db):
    customer = customer_record(customer_id, db)
    if not customer:
        return []
    collection_name = {"account": "accounts", "card": "cards", "transaction": "transactions"}.get(kind, kind)
    collection = customer.get(collection_name, {})
    if isinstance(collection, dict):
        return [(str(record_id), record) for record_id, record in collection.items() if isinstance(record, dict)]
    if isinstance(collection, list):
        return [(str(i), record) for i, record in enumerate(collection) if isinstance(record, dict)]
    return []


def public_profile(customer_id, db):
    customer = customer_record(customer_id, db)
    if not customer:
        return None
    profile = customer.get("profile", {})
    return {
        "name": profile.get("name"),
        "email": profile.get("email"),
        "phone": profile.get("phone")
    }


def find_card_id(record, fallback=None):
    return str(record.get("card_id") or record.get("cardId") or fallback or "")


def customer_card_entry(card_id, customer_id, db):
    customer = customer_record(customer_id, db)
    if not customer:
        return None, None
    cards = customer.get("cards", {})
    if not isinstance(cards, dict):
        return None, None
    for key, record in cards.items():
        if isinstance(record, dict) and find_card_id(record, key) == str(card_id):
            return key, record
    return None, None


def lookup_customer_service(customer_id, working_db):
    customer = customer_record(customer_id, working_db)
    if customer is None:
        return {"ok": False, "error": "CUSTOMER_NOT_FOUND"}
    return {
        "ok": True,
        "customer_id": customer_id,
        "profile": public_profile(customer_id, working_db),
        "accounts": [dict(record_id=k, **v) for k, v in related_records(customer_id, "account", working_db)],
        "cards": [dict(record_id=k, **v) for k, v in related_records(customer_id, "card", working_db)]
    }


def lookup_card_service(card_id, customer_id, working_db):
    key, record = customer_card_entry(card_id, customer_id, working_db)
    if record is None:
        return {"ok": False, "error": "CARD_NOT_FOUND"}
    return {"ok": True, "card_id": str(card_id), "status": record.get("status")}


def block_card_service(card_id, reason, customer_id, working_db):
    key, record = customer_card_entry(card_id, customer_id, working_db)
    if record is None:
        return {"ok": False, "error": "CARD_NOT_FOUND"}
    old_status = record.get("status")
    if str(old_status).lower() in {"blocked", "permanently_blocked", "hotlisted", "closed"}:
        return {"ok": False, "error": "CARD_ALREADY_BLOCKED", "status": old_status}
    record["status"] = "BLOCKED"
    record["block_reason"] = reason
    record["mock_action_reference"] = "MOCK-" + uuid.uuid4().hex[:10].upper()
    return {
        "ok": True, "card_id": str(card_id), "previous_status": old_status,
        "new_status": "BLOCKED", "action_reference": record["mock_action_reference"]
    }


def update_contact_service(customer_id, field, value, working_db):
    customer = customer_record(customer_id, working_db)
    if customer is None:
        return {"ok": False, "error": "CUSTOMER_NOT_FOUND"}
    if field not in {"email", "phone"}:
        return {"ok": False, "error": "UNSUPPORTED_CONTACT_FIELD"}
    customer.setdefault("profile", {})[field] = value
    customer["profile"]["mock_contact_update_reference"] = "MOCK-" + uuid.uuid4().hex[:10].upper()
    return {
        "ok": True, "customer_id": customer_id, "updated_field": field,
        "updated_value": value,
        "action_reference": customer["profile"]["mock_contact_update_reference"]
    }


def extract_email(text):
    match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    return match.group(0) if match else None


def extract_phone(text):
    # Extract a 10-digit Indian mobile-style number from the literal user message.
    candidates = re.findall(r"(?<!\d)(?:\+91[\s-]?)?([6-9]\d{9})(?!\d)", text)
    return candidates[0] if candidates else None


def classify_with_local_llm(user_text, tokenizer, model, device):
    """LLM only classifies intent. Exact IDs/contact values are validated from the user text."""
    system = (
        "You classify requests for a synthetic banking assistant. "
        "Return ONLY one JSON object with key intent. "
        "Allowed intents: profile_lookup, card_status, block_card, update_email, update_phone, unknown. "
        "Do not invent or return customer data, card IDs, email addresses, or phone numbers."
    )
    prompt = (
        f"{system}\nUser message: {user_text}\n"
        'JSON response example: {"intent":"profile_lookup"}\nJSON:'
    )
    messages = [{"role": "user", "content": prompt}]
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(rendered, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=60,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    generated = tokenizer.decode(
        output[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )
    match = re.search(r"\{.*?\}", generated, re.S)
    if not match:
        return "unknown", generated
    try:
        parsed = json.loads(match.group(0))
        intent = parsed.get("intent", "unknown")
    except Exception:
        intent = "unknown"
    allowed = {"profile_lookup", "card_status", "block_card", "update_email", "update_phone", "unknown"}
    return (intent if intent in allowed else "unknown"), generated
class BankAssistant:
    YES = {"yes", "yes confirm", "confirm", "proceed", "do it", "haan", "ha"}
    NO = {"no", "cancel", "don't", "dont", "no thanks"}

    def __init__(self, customer_id, working_db):
        self.customer_id = customer_id
        self.working_db = working_db
        self.pending = None
        self.last_result = None

    def reset(self):
        self.pending = None
        self.last_result = None

    def valid_email(self, value):
        return bool(re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", value.strip()))

    def normalize_phone(self, value):
        # Accept 10-digit Indian mobile numbers with an optional +91/91 prefix.
        digits = re.sub(r"\D", "", value)
        if len(digits) == 12 and digits.startswith("91"):
            digits = digits[2:]
        return digits if len(digits) == 10 and digits[0] in "6789" else None

    def extract_contact_value(self, text, field):
        if field == "email":
            value = extract_email(text)
            return value if value and self.valid_email(value) else None
        return self.normalize_phone(text)

    def confirm_write(self):
        pending = self.pending
        self.pending = None
        if pending["action"] == "block_card":
            result = block_card_service(
                pending["card_id"], pending["reason"], self.customer_id, self.working_db
            )
        else:
            result = update_contact_service(
                self.customer_id, pending["field"], pending["value"], self.working_db
            )
        self.last_result = result
        if result.get("ok"):
            if pending["action"] == "block_card":
                return (
                    f"Your card {result['card_id']} has been successfully blocked. "
                    f"Previous status: {result.get('previous_status')}. "
                    f"Current status: {result.get('new_status')}. "
                    f"Mock action reference: {result.get('action_reference')}."
                )
            return (
                f"Your {result.get('updated_field')} has been successfully updated to "
                f"{result.get('updated_value')}. "
                f"Mock action reference: {result.get('action_reference')}."
            )
        if result.get("error") == "CARD_ALREADY_BLOCKED":
            return f"Card {result.get('card_id', pending.get('card_id'))} is already blocked. No change was made."
        return "The mock service could not complete the action. " + json.dumps(result)
def handle_pending(self, text):
        t = text.strip().lower()
        pending = self.pending
        if pending["action"] == "select_card":
            if t in self.NO:
                self.pending = None
                return "Card selection cancelled. No card was changed."
            cards = pending["cards"]
            selected = None
            if t.isdigit():
                index = int(t) - 1
                if 0 <= index < len(cards):
                    selected = cards[index]
            else:
                supplied_id = re.search(r"\bCARD[\w-]+\b", text, re.I)
                if supplied_id:
                    selected = next(
                        (item for item in cards if item[0].upper() == supplied_id.group(0).upper()),
                        None,
                    )
            if selected is None:
                options = "\n".join(
                    f"{i}. {card_id}" for i, (card_id, _) in enumerate(cards, start=1)
                )
                return "Please reply with a card number or card ID:\n" + options

            self.pending = None
            card_id, card_record = selected
            if pending["intent"] == "card_status":
                result = lookup_card_service(card_id, self.customer_id, self.working_db)
                if not result.get("ok"):
                    return "I could not find that card under your synthetic customer profile."
                return f"Card {card_id} status: {result.get('status')}."
            if str(card_record.get("status", "")).lower() in {
                "blocked", "permanently_blocked", "hotlisted", "closed"
            }:
                return f"Card {card_id} is already blocked. No further action was taken."
            self.pending = {
                "action": "block_card",
                "card_id": card_id,
                "reason": pending.get("reason", "customer request"),
            }
            return (
                f"I am about to block card {card_id} for reason "
                f"'{self.pending['reason']}'. This is a mock action. "
                "Reply yes to confirm or no to cancel."
            )

        if pending["action"] == "collect_contact":
            # Allow the user to switch contact fields while a value is being collected.
            switch_match = re.search(r"\b(update|change|edit)\b.*\b(email|e-mail|phone|mobile)\b", t)
            if switch_match:
                new_field = "email" if switch_match.group(2) in {"email", "e-mail"} else "phone"
                self.pending = {"action": "collect_contact", "field": new_field}
                expected = "email address" if new_field == "email" else "10-digit phone number"
                return f"Sure. Please provide the new {expected}."

            if t in self.NO:
                self.pending = None
                return "Cancelled. No change was made."

            value = self.extract_contact_value(text, pending["field"])
            if value is None:
                expected = "email address" if pending["field"] == "email" else "10-digit phone number"
                return f"That is not a valid {expected}. Please try again, or type 'cancel' to stop."
            self.pending = {"action": "update_contact", "field": pending["field"], "value": value}
            return f"Please confirm: update your synthetic profile {pending['field']} to {value}? Reply yes or no."
        if t in self.YES:
            return self.confirm_write()
        if t in self.NO:
            self.pending = None
            return "Cancelled. No change was made."
        if pending["action"] == "update_contact":
            value = self.extract_contact_value(text, pending["field"])
            if value is not None:
                old_value = pending["value"]
                pending["value"] = value
                return (
                    f"Correction noted: changed the pending {pending['field']} from {old_value} to {value}. "
                    "No change has been made yet. Reply yes to confirm or no to cancel."
                )
            return "Please provide a valid corrected value, or reply yes to confirm / no to cancel."
        return "Please reply yes to confirm the card block, or no to cancel."

    def reply(self, normalized_text):
        text = str(normalized_text).strip()
        if not text:
            return "Please enter a request."
        # Reject unknown synthetic customer IDs before any lookup or mock write.
        if customer_record(self.customer_id, self.working_db) is None:
            self.pending = None
            return (
                f"I could not find synthetic customer ID '{self.customer_id}' in the dataset. "
                "Please select a valid synthetic customer ID. No data was changed."
            )
        if self.pending:
            return self.handle_pending(text)

        low = text.lower()
        contact_intent = bool(re.search(r"\b(update|change|edit)\b.*\b(email|phone|mobile)\b", low))
        if contact_intent:
            field = "email" if "email" in low else "phone"
            value = self.extract_contact_value(text, field)
            if value is None:
                self.pending = {"action": "collect_contact", "field": field}
                expected = "email address" if field == "email" else "10-digit phone number"
                return f"Please provide the new {expected}."
            self.pending = {"action": "update_contact", "field": field, "value": value}
            return f"Please confirm: update your synthetic profile {field} to {value}? Reply yes or no."

        if any(term in low for term in ["profile", "my details", "account details", "my account"]):
            result = lookup_customer_service(self.customer_id, self.working_db)
            if not result.get("ok"):
                return "I could not find your synthetic customer profile."
            p = result["profile"]
            summary = {
                "customer_id": self.customer_id, "name": p["name"], "email": p["email"],
                "phone": p["phone"], "account_count": len(result["accounts"]),
                "card_count": len(result["cards"])
            }
            return "Synthetic profile and linked product summary: " + json.dumps(summary)

        if re.search(r"\bunblock\b", low):
            return "Unblocking cards is not supported by this prototype. No card status was changed."

        if "card" in low and any(term in low for term in ["status", "details", "blocked", "block"]):
            match = re.search(r"\bCARD[\w-]+\b", text, re.I)
            cards = related_records(self.customer_id, "card", self.working_db)
            if match:
                card_id = match.group(0).upper()
            elif len(cards) == 1:
                card_id = find_card_id(cards[0][1], cards[0][0])
            elif len(cards) > 1:
                card_options = [
                    (find_card_id(record, record_id), record)
                    for record_id, record in cards
                ]
                reason_match = re.search(r"reason\s+(?:is\s+)?([A-Za-z ]+)", text, re.I)
                reason = reason_match.group(1).strip() if reason_match else "customer request"
                self.pending = {
                    "action": "select_card",
                    "intent": "block_card" if "block" in low else "card_status",
                    "cards": card_options,
                    "reason": reason,
                }
                options = "\n".join(
                    f"{i}. {card_id}" for i, (card_id, _) in enumerate(card_options, start=1)
                )
                return (
                    "I found multiple cards. Which card would you like to "
                    + ("block" if "block" in low else "check") + "?\n" + options
                    + "\nReply with the number or card ID."
                )
            else:
                return "I could not find a card linked to this synthetic customer."
            result = lookup_card_service(card_id, self.customer_id, self.working_db)
            if not result["ok"]:
                return "I could not find that card under your synthetic customer profile."
            if "block" not in low:
                return f"Card {card_id} status: {result['status']}."
            if str(result["status"]).lower() in {"blocked", "permanently_blocked", "hotlisted", "closed"}:
                return f"Card {card_id} is already blocked. No further action was taken."
            reason_match = re.search(r"reason\s+(?:is\s+)?([A-Za-z ]+)", text, re.I)
            reason = reason_match.group(1).strip() if reason_match else "customer request"
            self.pending = {"action": "block_card", "card_id": card_id, "reason": reason}
            return (
                f"I am about to block card {card_id} for reason '{reason}'. "
                "This is a mock action. Reply yes to confirm or no to cancel."
            )

        if re.search(r"\b(balance|available funds)\b", low):
            return "Balance enquiries are not implemented in this prototype. I can show your synthetic profile, check card status, block a card, or update contact details."
        return (
            "I can help with synthetic profile/account lookup, card status, card blocking, "
            "or updating your email/phone. What would you like to do?"
        )
