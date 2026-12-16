import pytest

from hyperscale.ai import credits
from tests.stubs import FakeCredits
from tests.stubs import is_uuid

pytestmark = pytest.mark.usefixtures("credit_service")


def reserve() -> credits.Reservation:
    return credits.reserve(
        operation="draft",
        model_key="bedrock:global.anthropic.claude-sonnet-5-5",
        pricing_tier="small",
        metadata={"user_id": 1},
    )


def reserve_error() -> credits.CreditServiceError:
    with pytest.raises(credits.CreditServiceError) as caught:
        reserve()
    return caught.value


def test_reserve(credit_service: FakeCredits) -> None:
    reservation = reserve()

    [sent] = credit_service.sent
    key = sent["headers"]["Idempotency-Key"]
    assert sent == {
        "method": "POST",
        "url": "https://credits.invalid/v1/reservations/",
        "json": {
            "operation": "draft",
            "model_key": "bedrock:global.anthropic.claude-sonnet-5-5",
            "pricing_tier": "small",
            "metadata": {"user_id": 1},
        },
        "headers": {
            "Authorization": "Bearer canary-key",
            "Accept": "application/json",
            "Idempotency-Key": key,
        },
        "timeout": (3.05, 10),
        "allow_redirects": False,
    }
    assert is_uuid(key)
    assert reservation == credits.Reservation("res-1", 5, "2030-01-01T00:00:00Z", key)


def test_each_reservation_has_its_own_key() -> None:
    assert reserve().idempotency_key != reserve().idempotency_key


def test_settle_and_cancel_use_keys_made_from_the_reservations(
    credit_service: FakeCredits,
) -> None:
    reservation = reserve()

    credits.settle(reservation, provider_request_id="aws-1", provider_usage={"a": 1})
    credits.cancel(reservation)

    _, settled, cancelled = credit_service.sent
    key = reservation.idempotency_key
    base = "https://credits.invalid/v1/reservations/res-1"
    assert settled["url"] == f"{base}/settle/"
    assert settled["json"] == {
        "provider_request_id": "aws-1",
        "provider_usage": {"a": 1},
    }
    assert settled["headers"]["Idempotency-Key"] == f"{key}:settle"
    assert cancelled["url"] == f"{base}/cancel/"
    assert cancelled["json"] is None
    assert cancelled["headers"]["Idempotency-Key"] == f"{key}:cancel"


def test_an_error_has_the_services_code(credit_service: FakeCredits) -> None:
    credit_service.refusals["reserve"] = (402, "insufficient_credits")

    error = reserve_error()

    assert (error.status, error.code) == (402, "insufficient_credits")
    assert error.message == "No."


def test_a_connection_fault_never_quotes_the_request(
    credit_service: FakeCredits,
) -> None:
    credit_service.broken.add("reserve")

    error = reserve_error()

    assert (error.status, error.code) == (None, "transport_error")
    assert error.message == "ConnectionError"


def test_a_redirect_is_an_error(credit_service: FakeCredits) -> None:
    credit_service.refusals["reserve"] = (302, "moved")

    assert reserve_error().status == 302


@pytest.mark.parametrize("bad_id", ["../x", "a/b", "", "a" * 65, "r id", "r?x=1", None])
def test_a_reservation_id_that_could_change_the_path_is_refused(
    credit_service: FakeCredits, bad_id: str | None
) -> None:
    credit_service.reservation["reservation_id"] = bad_id
    if bad_id is None:
        del credit_service.reservation["reservation_id"]

    assert reserve_error().code == "bad_response"
    assert credit_service.names == ["reserve"]


def test_a_bad_reply_with_a_usable_id_releases_the_credits(
    credit_service: FakeCredits,
) -> None:
    del credit_service.reservation["reserved_credits"]

    assert reserve_error().code == "bad_response"
    assert credit_service.names == ["reserve", "cancel"]


def test_a_failed_release_is_still_a_bad_reply(credit_service: FakeCredits) -> None:
    del credit_service.reservation["reserved_credits"]
    credit_service.broken.add("cancel")

    assert reserve_error().code == "bad_response"


@pytest.mark.parametrize("status,body", [(502, "<html>"), (200, "[]"), (500, "{}")])
def test_a_reply_that_isnt_the_services_is_a_bad_reply(
    credit_service: FakeCredits, status: int, body: str
) -> None:
    credit_service.raw = (status, body)

    error = reserve_error()

    assert (error.status, error.code) == (status, "bad_response")
