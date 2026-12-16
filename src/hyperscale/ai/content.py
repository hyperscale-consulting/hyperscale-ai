"""What a prompt is made of, and the limits Bedrock puts on it."""

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field

IMAGE_TYPES = ("image/jpeg", "image/png", "image/gif", "image/webp")
DOCUMENT_TYPES = ("application/pdf",)

# From AWS's Converse documentation.
MAX_IMAGES = 20
MAX_IMAGE_BYTES = 3_750_000
MAX_DOCUMENTS = 5
MAX_DOCUMENT_BYTES = 4_500_000
# All the files, as they are sent. AWS doesn't state a total.
MAX_ENCODED_BYTES = 20_000_000


@dataclass(frozen=True)
class Image:
    """A JPEG, PNG, GIF or WebP image of at most 3.75 MB.

    Bedrock also refuses an image over 8000 pixels wide or high. That isn't
    checked here, as it would take an image library: such a call fails with
    ``AIUnavailable``. Scale large photos down first.
    """

    data: bytes = field(repr=False)
    media_type: str


@dataclass(frozen=True)
class Document:
    """A PDF of at most 4.5 MB. It needs some text beside it in the prompt.

    It has no name, because a file name can hold personal data and the model
    would see it.
    """

    data: bytes = field(repr=False)
    media_type: str


@dataclass(frozen=True)
class CachePoint:
    """Cache everything before this point, where the central setting allows it.

    First in a prompt, it covers the instructions.
    """


type Part = str | Image | Document | CachePoint


def clean(prompt: str | Sequence[Part]) -> tuple[Part, ...]:
    """The parts worth sending. Raises ValueError if Bedrock would refuse them."""
    parts: list[Part] = []
    for part in [prompt] if isinstance(prompt, str) else prompt:
        match part:
            case str():
                if not part.strip():
                    continue
            case CachePoint():
                if parts and isinstance(parts[-1], CachePoint):
                    continue
            case Image():
                _check_file(part, "image", IMAGE_TYPES, MAX_IMAGE_BYTES)
            case Document():
                _check_file(part, "document", DOCUMENT_TYPES, MAX_DOCUMENT_BYTES)
            case _:
                raise TypeError(f"A prompt can't hold {type(part).__name__}.")
        parts.append(part)
    if all(isinstance(part, CachePoint) for part in parts):
        raise ValueError("The prompt is empty.")
    images = [part for part in parts if isinstance(part, Image)]
    documents = [part for part in parts if isinstance(part, Document)]
    if len(images) > MAX_IMAGES:
        raise ValueError(f"A prompt can hold {MAX_IMAGES} images, not {len(images)}.")
    if len(documents) > MAX_DOCUMENTS:
        raise ValueError(
            f"A prompt can hold {MAX_DOCUMENTS} documents, not {len(documents)}."
        )
    if documents and not any(isinstance(part, str) for part in parts):
        raise ValueError("A document needs some text beside it.")
    encoded = sum(_encoded_size(file.data) for file in (*images, *documents))
    if encoded > MAX_ENCODED_BYTES:
        raise ValueError(
            f"The files are {encoded:,} bytes in total once encoded. "
            f"The most is {MAX_ENCODED_BYTES:,}."
        )
    return tuple(parts)


def _check_file(
    file: Image | Document, kind: str, types: tuple[str, ...], most: int
) -> None:
    if file.media_type not in types:
        raise ValueError(
            f"The media type of this {kind} isn't one of {', '.join(types)}."
        )
    if len(file.data) > most:
        raise ValueError(
            f"This {kind} is {len(file.data):,} bytes. The most is {most:,}."
        )


def _encoded_size(data: bytes) -> int:
    return (len(data) + 2) // 3 * 4
