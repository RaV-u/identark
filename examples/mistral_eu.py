"""
Mistral AI — DirectGateway using the EU regional inference endpoint.

Use the EU regional endpoint to process supported inference requests in EU data centres.
This does not make all account metadata or every feature's data handling regional; see
Mistral's regional inference documentation before making a data-residency decision.

Run:
    export MISTRAL_API_KEY=...
    python examples/mistral_eu.py
"""

import asyncio
import os

from openai import AsyncOpenAI

from identark import DirectGateway, Message, Role


async def main() -> None:
    # Mistral exposes an OpenAI-compatible API — no mistralai package needed.
    # DirectGateway auto-detects "mistral" from the base_url.
    gateway = DirectGateway(
        llm_client=AsyncOpenAI(
            base_url="https://api.eu.mistral.ai/v1",
            api_key=os.environ["MISTRAL_API_KEY"],
        ),
        model="mistral-small-latest",
        system_prompt="You are a helpful assistant. Reply concisely.",
    )

    response = await gateway.invoke_llm(
        new_messages=[\n            Message(\n                role=Role.USER,\n                content="What is data sovereignty in the context of AI?",\n            ),\n        ]
    )

    print(response.message.content)
    print(f"\nProvider : {gateway.provider}")   # "mistral"
    print(f"Model    : {gateway.model}")
    print(f"Cost     : ${response.cost_usd:.6f}")
    print(f"Tokens   : {response.usage.input_tokens} in / {response.usage.output_tokens} out")

    cost = await gateway.get_session_cost()
    print(f"Session  : ${cost:.6f}")


if __name__ == "__main__":
    asyncio.run(main())
