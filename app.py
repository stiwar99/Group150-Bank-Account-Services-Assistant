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


def fallback_intent(raw_text):
    """Conservative rule override for explicit supported banking requests."""
    text = raw_text.lower()
    if re.search(r"\b(update|change|edit|correct)\b.*\b(email|e-mail)\b", text):
        return "update_email"
    if re.search(r"\b(update|change|edit|correct)\b.*\b(phone|mobile)\b", text):
        return "update_phone"
    if re.search(r"\bunblock\b", text):
        return "unknown"
    if "card" in text and (
        re.search(r"\b(block|hotlist)\b", text)
        or any(term in text for term in ["lost", "stolen", "stop"])
    ):
        return "block_card"
    if "card" in text and any(term in text for term in ["status", "details", "active"]):
        return "card_status"
    if any(term in text for term in ["profile", "my details", "account details", "my account"]):
        return "profile_lookup"
    return "unknown"


def normalize_using_intent(intent, raw_text, customer_id, working_db):
    """Convert an intent into a safe command; explicit supported phrases override model labels."""
    explicit_intent = fallback_intent(raw_text)
    if re.search(r"\bunblock\b", raw_text, re.I):
        intent = "unknown"
    elif explicit_intent != "unknown":
        intent = explicit_intent
    if intent == "profile_lookup":
        return "show my account details"
    if intent in {"card_status", "block_card"}:
        # Only accept a card ID literally present in the user's message.
        match = re.search(r"\bCARD[\w-]+\b", raw_text, re.I)
        card_id = match.group(0).upper() if match else None
        if not card_id:
            cards = related_records(customer_id, "card", working_db)
            if len(cards) == 1:
                card_id = find_card_id(cards[0][1], cards[0][0])
        if intent == "card_status":
            return f"check card status {card_id}" if card_id else "check card status"
        reason_match = re.search(r"reason\s+(?:is\s+)?([A-Za-z ]+)", raw_text, re.I)
        reason = reason_match.group(1).strip() if reason_match else "customer request"
        return f"block card {card_id} reason {reason}" if card_id else "block my card"
    if intent == "update_email":
        email = extract_email(raw_text)
        return f"Update my email {email}" if email else "Update my email"
    if intent == "update_phone":
        phone = extract_phone(raw_text)
        return f"Update my phone {phone}" if phone else "Update my phone"
    return raw_text


def main():
    st.set_page_config(
        page_title="Bank Account Services Assistant",
        page_icon="🏦",
        layout="wide",
        initial_sidebar_state="expanded",
    )

# Banking Assistant Interface
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

        :root {
            --ink: #17243a;
            --muted: #6d7890;
            --navy: #12243d;
            --blue: #315efb;
            --pale: #f4f7fc;
            --line: #e7ecf4;
        }
        html, body, [class*="css"] {
            font-family: 'DM Sans', sans-serif;
        }
        .stApp {
            background:
                radial-gradient(circle at 80% 0%, rgba(49,94,251,.08), transparent 27rem),
                #f5f7fb;
            color: var(--ink);
        }
        [data-testid="stHeader"] { background: rgba(245,247,251,.88); }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #10243e 0%, #172f50 100%);
            border-right: 0;
        }
        /* Sidebar: dark navy shell with readable, high-contrast content */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #10243e 0%, #172f50 100%);
            border-right: 0;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
            color: #f3f7ff !important;
        }
        [data-testid="stSidebar"] [data-testid="stAlert"] {
            background: #eaf2ff !important;
            border: 1px solid #c9dcff !important;
            border-radius: 13px !important;
        }
        [data-testid="stSidebar"] [data-testid="stAlert"] *,
        [data-testid="stSidebar"] [data-testid="stAlert"] p {
            color: #17345a !important;
        }
        [data-testid="stSidebar"] [data-baseweb="select"] > div {
            background: #ffffff !important;
            border: 1px solid #dce5f3 !important;
            border-radius: 12px !important;
            min-height: 42px;
        }
        [data-testid="stSidebar"] [data-baseweb="select"] *,
        [data-testid="stSidebar"] [data-baseweb="select"] input {
            color: #17243a !important;
            -webkit-text-fill-color: #17243a !important;
        }
        /* Make the fresh-session action visibly enabled and readable */
        [data-testid="stSidebar"] div.stButton > button,
        [data-testid="stSidebar"] div.stButton > button:enabled {
            background: #315efb !important;
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
            border: 1px solid #315efb !important;
            border-radius: 11px !important;
            font-weight: 700 !important;
            opacity: 1 !important;
            box-shadow: 0 5px 14px rgba(49,94,251,.22) !important;
        }
        [data-testid="stSidebar"] div.stButton > button *,
        [data-testid="stSidebar"] div.stButton > button:enabled * {
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
            opacity: 1 !important;
        }
        [data-testid="stSidebar"] div.stButton > button:hover {
            background: #244bd6 !important;
            border-color: #244bd6 !important;
        }
        [data-testid="stSidebar"] div.stButton > button:disabled {
            background: #315efb !important;
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
            opacity: 1 !important;
            cursor: not-allowed !important;
        }
        [data-testid="stSidebar"] div.stButton > button:disabled * {
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
            opacity: 1 !important;
        }
        [data-testid="stSidebar"] [data-testid="stStatusWidget"] {
            color: #f3f7ff !important;
        }
        [data-testid="stSidebar"] [data-testid="stAlert"] svg {
            color: #315efb !important;
            fill: #315efb !important;
        }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            color: #d5e2f7 !important;
        }
        .block-container {
            max-width: 1120px;
            padding-top: 2.2rem;
            padding-bottom: 3rem;
        }
        h1, h2, h3 {
            font-family: 'Manrope', sans-serif !important;
            color: var(--ink);
            letter-spacing: -0.035em;
        }
        h1 { font-size: clamp(2rem, 4vw, 2.8rem) !important; font-weight: 800 !important; }
        [data-testid="stChatMessage"] {
            background: #ffffff;
            border: 1px solid var(--line);
            border-radius: 18px;
            padding: 1rem 1.15rem;
            box-shadow: 0 8px 24px rgba(20,42,75,.045);
            margin-bottom: .85rem;
        }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
            background: #edf3ff;
            border-color: #dce7ff;
        }
        [data-testid="stChatInput"] {
            background: #ffffff;
            border: 1px solid #dce4f0;
            border-radius: 16px;
            box-shadow: 0 10px 30px rgba(20,42,75,.08);
            padding: .25rem;
        }
        [data-testid="stChatInput"] textarea { color: #17243a; }
        [data-testid="stChatInput"] button {
            background: var(--blue) !important;
            color: white !important;
            border-radius: 11px !important;
        }
        [data-testid="stExpander"] {
            background: #ffffff;
            border: 1px solid var(--line);
            border-radius: 14px;
        }
        [data-testid="stAlert"] { border-radius: 14px; }
        .hero-card {
            background: linear-gradient(120deg, #12243d 0%, #244b7a 62%, #315efb 100%);
            color: white;
            border-radius: 24px;
            padding: 1.65rem 1.8rem;
            margin: .2rem 0 1.35rem 0;
            box-shadow: 0 18px 40px rgba(24,55,102,.18);
        }
        .hero-card h1 { color: white !important; margin: 0 0 .35rem 0; }
        .hero-card p { color: #dbe7ff; margin: 0; font-size: 1rem; }
        .eyebrow {
            color: #bcd0ff;
            text-transform: uppercase;
            letter-spacing: .14em;
            font-size: .72rem;
            font-weight: 700;
            margin-bottom: .55rem;
        }
        .section-label {
            color: #6d7890;
            text-transform: uppercase;
            letter-spacing: .12em;
            font-size: .72rem;
            font-weight: 700;
            margin: 1.1rem 0 .6rem;
        }
        .stButton button {
            border-radius: 11px;
            font-weight: 600;
            transition: all .15s ease;
        }
        hr { border-color: #e5eaf2; }
        footer { visibility: hidden; }
        @media (max-width: 700px) {
            .block-container { padding: 1rem .8rem 2rem; }
            .hero-card { padding: 1.25rem; border-radius: 18px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero-card">
          <div class="eyebrow">Group 150 · Secure service demo</div>
          <h1>Bank Account Assistant</h1>
          <p>Your simple, conversational way to check account details, manage cards and update contact information.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.subheader("Session settings")
        st.info("Synthetic customer data only. All changes are local to this session's in-memory copy.")
        try:
            original_db = load_database()
        except Exception as exc:
            st.error(f"Dataset could not be loaded: {exc}")
            st.stop()
        customer_ids = sorted(original_db["customers"].keys())
        active = original_db.get("active_customer")
        enter_custom_option = "＋ Enter / type a customer ID..."
        options = [enter_custom_option] + customer_ids
        default_index = customer_ids.index(active) + 1 if active in customer_ids else 1
        selected_customer = st.selectbox(
            "Select synthetic customer",
            options,
            index=default_index,
            key="dataset_customer_id",
            help="Choose a customer from the dataset, or select the last option to type an ID (including an invalid ID for testing).",
        )
        if selected_customer == enter_custom_option:
            customer_id = st.text_input(
                "Type customer ID",
                value=st.session_state.get("manual_customer_id", ""),
                placeholder="For example: CUST_DOES_NOT_EXIST",
                help="An ID not found in the synthetic dataset will produce a no-match response.",
                key="manual_customer_id",
            ).strip()
            if not customer_id:
                st.info("Enter a customer ID to start this session.")
                st.stop()
            if customer_id not in original_db["customers"]:
                st.warning(
                    "Customer ID not found in the synthetic dataset. Send a message in the chat to see the assistant's no-match response. No profile will be invented and no data will be changed."
                )
        else:
            customer_id = selected_customer
        st.caption(f"Available synthetic customers: {len(customer_ids)}")
        if st.button("Start a fresh session"):
            for key in ["working_db", "assistant", "messages"]:
                st.session_state.pop(key, None)
            st.rerun()

    if "working_db" not in st.session_state or st.session_state.get("customer_id") != customer_id:
        st.session_state.working_db = copy.deepcopy(original_db)
        st.session_state.assistant = BankAssistant(customer_id, st.session_state.working_db)
        st.session_state.messages = []
        st.session_state.customer_id = customer_id
        st.session_state.last_llm_debug = None

    try:
        tokenizer, model, device = load_local_llm()
        st.sidebar.success(f"Local LLM loaded: {MODEL_ID} ({device})")
    except Exception as exc:
        tokenizer = model = device = None
        st.sidebar.warning(f"Local LLM unavailable; rule-based fallback enabled. Details: {exc}")

    profile = public_profile(customer_id, st.session_state.working_db)
    cards = related_records(customer_id, "card", st.session_state.working_db)
    with st.expander("Current synthetic session (for demonstration)", expanded=False):
        st.write({"customer_id": customer_id, "name": profile.get("name") if profile else "No matching synthetic customer", "card_count": len(cards)})
        st.caption("Do not use real customer data. This is a synthetic dataset.")

    st.markdown(
        "Ask about your account, check a card, block a card, or update your email/phone. "
        "The assistant asks for confirmation before any mock write."
    )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_text = st.chat_input("Type your banking request...")
    if user_text:
        st.session_state.messages.append({"role": "user", "content": user_text})
        with st.chat_message("user"):
            st.markdown(user_text)

        assistant = st.session_state.assistant
        debug = {}

        # Pending confirmation
        if assistant.pending:
            normalized = user_text
            intent_label = "pending_state_input"
            debug["note"] = "Pending multi-turn state handled directly; LLM is bypassed for confirmation and validation."
        elif tokenizer is not None and model is not None:
            try:
                intent_label, raw_llm = classify_with_local_llm(user_text, tokenizer, model, device)

                # Explicit banking phrases take priority over a weak/incorrect LLM label.
                # This prevents requests such as "card status" being misrouted to profile lookup.
                rule_intent = fallback_intent(user_text)
                if rule_intent != "unknown":
                    intent_label = rule_intent + " (rule override)"
                normalized = normalize_using_intent(
                    intent_label.replace(" (rule override)", ""),
                    user_text, customer_id, st.session_state.working_db
                )
                debug["llm_raw_output"] = raw_llm
            except Exception as exc:
                intent_label = "fallback"
                normalized = user_text
                debug["llm_error"] = repr(exc)
        else:
            intent_label = "rule_fallback"
            normalized = user_text

        debug["detected_intent"] = intent_label
        debug["normalized_command"] = normalized
        response = assistant.reply(normalized)

        st.session_state.messages.append({
            "role": "assistant", "content": response, "debug": debug
        })
        with st.chat_message("assistant"):
            st.markdown(response)

    st.divider()
    st.caption(
        "Academic prototype only for Group 150. No bank API is connected. The local model assists with intent classification; "
        "Python services validate records and execute confirmed mock actions."
    )


if __name__ == "__main__":
    main()
