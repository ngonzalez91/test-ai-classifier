"""Classify a support case into one category with Claude."""

from enum import Enum

import anthropic
from pydantic import BaseModel, Field

MODEL = "claude-haiku-5-5"


class Category(str, Enum):
    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    FEATURE_REQUEST = "feature_request"
    OTHER = "other"


class Classification(BaseModel):
    # Reasoning comes first so the model explains before it picks the category.
    reasoning: str = Field(
        description="One or two sentences: why this category fits, and why the closest alternative does not."
    )
    category: Category


SYSTEM_PROMPT = """\
You classify customer support cases for a software product.
Pick the one category that best matches what the customer needs resolved.

- billing: charges, invoices, refunds, payment methods, plan prices, cancelling a subscription.
- technical: bugs, errors, crashes, slowness, outages, something not working as it should.
- account: signing in, passwords, two-factor codes, profile details, users and permissions, closing an account.
- feature_request: asking for something the product does not do yet.
- other: anything else, such as feedback, sales or partnership questions, and messages with no clear request.
"""


class ClassificationError(Exception):
    """The model answered, but without a usable category."""


def classify(client: anthropic.Anthropic, text: str) -> Classification:
    response = client.messages.parse(
        model=MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        output_config={"effort": "low"},
        output_format=Classification,
        messages=[{"role": "user", "content": text}],
    )

    if response.stop_reason != "end_turn" or response.parsed_output is None:
        raise ClassificationError(f"no category (stop_reason={response.stop_reason})")

    return response.parsed_output
