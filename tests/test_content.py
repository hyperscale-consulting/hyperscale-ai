from collections.abc import Sequence
from typing import Any

import pytest

from hyperscale.ai import CachePoint
from hyperscale.ai import Document
from hyperscale.ai import Image
from hyperscale.ai.content import clean
from hyperscale.ai.content import Part

PHOTO = Image(b"photo", "image/jpeg")
SCAN = Document(b"scan", "application/pdf")


def image(size: int) -> Image:
    return Image(bytes(size), "image/png")


def document(size: int) -> Document:
    return Document(bytes(size), "application/pdf")


def test_a_string_is_one_part() -> None:
    assert clean("hello") == ("hello",)


def test_parts_keep_their_order_and_text_its_spaces() -> None:
    parts = [PHOTO, " a ", CachePoint(), SCAN, "b"]

    assert clean(parts) == tuple(parts)


def test_blank_text_is_dropped() -> None:
    assert clean([PHOTO, "  ", "\n", ""]) == (PHOTO,)


@pytest.mark.parametrize(
    "prompt", ["", " \n", [], ["", "  "], [CachePoint()], [" ", CachePoint()]]
)
def test_a_prompt_with_nothing_in_it_is_refused(prompt: str | list[Part]) -> None:
    with pytest.raises(ValueError, match="empty"):
        clean(prompt)


def test_cache_points_that_end_up_side_by_side_become_one() -> None:
    parts = ["a", CachePoint(), "  ", CachePoint(), "b"]

    assert clean(parts) == ("a", CachePoint(), "b")


@pytest.mark.parametrize("parts", [[SCAN], [SCAN, "  "], [PHOTO, SCAN]])
def test_a_document_needs_text_beside_it(parts: list[Part]) -> None:
    with pytest.raises(ValueError, match="text"):
        clean(parts)


@pytest.mark.parametrize("kind", ["jpeg", "png", "gif", "webp"])
def test_image_types(kind: str) -> None:
    part = Image(b"x", f"image/{kind}")

    assert clean([part]) == (part,)


@pytest.mark.parametrize(
    "part",
    [
        Image(b"x", "image/tiff"),
        Image(b"x", "image/jpg"),
        Image(b"x", "application/pdf"),
        Document(b"x", "text/plain"),
        Document(b"x", "image/png"),
    ],
)
def test_other_types_are_refused(part: Image | Document) -> None:
    with pytest.raises(ValueError, match="media type"):
        clean(["read this", part])


def test_the_largest_prompts_allowed() -> None:
    clean([image(3_750_000)])
    clean([PHOTO] * 20)
    clean(["read this", document(4_500_000)])
    clean(["read this"] + [SCAN] * 5)
    # 15,000,000 bytes is 20,000,000 in base64.
    clean([image(3_750_000)] * 4)


@pytest.mark.parametrize(
    "parts,message",
    [
        ([image(3_750_001)], "image"),
        ([PHOTO] * 21, "images"),
        (["read this", document(4_500_001)], "document"),
        (["read this"] + [SCAN] * 6, "documents"),
        ([image(3_750_000)] * 4 + [image(1)], "in total"),
        (["read", *[document(4_500_000)] * 3, image(1_500_001)], "in total"),
    ],
)
def test_prompts_over_a_limit_are_refused(parts: Sequence[Part], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        clean(parts)


def test_another_kind_of_part_is_refused() -> None:
    parts: list[Any] = ["a", b"bytes"]

    with pytest.raises(TypeError, match="bytes"):
        clean(parts)


def test_a_file_never_shows_its_bytes() -> None:
    assert "canary" not in repr(
        [Image(b"canary", "image/png"), Document(b"canary", "")]
    )
