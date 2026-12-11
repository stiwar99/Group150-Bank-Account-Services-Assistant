
import copy

import pytest

from app import (
    BankAssistant,
    block_card_service,
    lookup_card_service,
    lookup_customer_service,
    update_contact_service,
)


@pytest.fixture
def sample_db():
    return {
        "customers": {
            "CUST001": {
                "profile": {
                    "name": "Test Customer",
                    "email": "old@example.com",
                    "phone": "9876543210",
                },
                "accounts": {
                    "ACC001": {"balance": 5000}
                },
                "cards": {
                    "CARD1234": {
                        "card_id": "CARD1234",
                        "status": "ACTIVE",
                    }
                },
            }
        }
    }


@pytest.fixture
def assistant(sample_db):
    working_db = copy.deepcopy(sample_db)
    return BankAssistant("CUST001", working_db)


def test_customer_profile_lookup(sample_db):
    result = lookup_customer_service("CUST001", sample_db)

    assert result["ok"] is True
    assert result["profile"]["name"] == "Test Customer"
    assert len(result["cards"]) == 1


def test_card_status_lookup(sample_db):
    result = lookup_card_service("CARD1234", "CUST001", sample_db)

    assert result["ok"] is True
    assert result["status"] == "ACTIVE"


def test_card_block_requires_confirmation(assistant):
    response = assistant.reply("Block card CARD1234")

    assert "confirm" in response.lower()
    assert assistant.working_db["customers"]["CUST001"]["cards"]["CARD1234"]["status"] == "ACTIVE"

    response = assistant.reply("yes")

    assert "successfully blocked" in response.lower()
    assert assistant.working_db["customers"]["CUST001"]["cards"]["CARD1234"]["status"] == "BLOCKED"


def test_card_block_cancelled_without_changing_status(assistant):
    assistant.reply("Block card CARD1234")

    response = assistant.reply("no")

    assert "cancelled" in response.lower()
    assert assistant.working_db["customers"]["CUST001"]["cards"]["CARD1234"]["status"] == "ACTIVE"


def test_contact_update_requires_confirmation(assistant):
    assistant.reply("Update my email")

    response = assistant.reply("new@example.com")

    assert "confirm" in response.lower()
    assert assistant.working_db["customers"]["CUST001"]["profile"]["email"] == "old@example.com"

    response = assistant.reply("yes")

    assert "successfully updated" in response.lower()
    assert assistant.working_db["customers"]["CUST001"]["profile"]["email"] == "new@example.com"


def test_invalid_email_does_not_update_profile(assistant):
    assistant.reply("Update my email")

    response = assistant.reply("not-a-valid-email")

    assert "not a valid email" in response.lower()
    assert assistant.working_db["customers"]["CUST001"]["profile"]["email"] == "old@example.com"


def test_unknown_customer_is_rejected(sample_db):
    assistant = BankAssistant("INVALID_CUSTOMER", copy.deepcopy(sample_db))

    response = assistant.reply("Show my account details")

    assert "could not find" in response.lower()


def test_already_blocked_card_is_not_blocked_again(sample_db):
    sample_db["customers"]["CUST001"]["cards"]["CARD1234"]["status"] = "BLOCKED"

    result = block_card_service(
        "CARD1234", "customer request", "CUST001", sample_db
    )

    assert result["ok"] is False
    assert result["error"] == "CARD_ALREADY_BLOCKED"
