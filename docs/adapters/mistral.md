# Mistral Integration

Use Mistral through its OpenAI-compatible chat-completions API with `DirectGateway`.
The gateway keeps the same `Message` interface used by the other providers.

## Installation

`DirectGateway` uses the OpenAI Python client for this integration:

```bash
pip install "identark[openai]"
```

Set `MISTRAL_API_KEY` in the environment. Do not put the key in source control.

## Quick Start

Use Mistral's EU regional endpoint when you need EU inference processing:

```python
import asyncio
import os

from openai import AsyncOpenAI
from identark import DirectGateway, Message, Role


async def main() -> None:
    gateway = DirectGateway(
        llm_client=AsyncOpenAI(
            base_url="https://api.eu.mistral.ai/v1",
            api_key=os.environ["MISTRAL_API_KEY"],
        ),
        model="mistral-small-latest",
        system_prompt="You are a helpful assistant. Reply concisely.",
    )

    response = await gateway.invoke_llm(
        new_messages=[
            Message(role=Role.USER, content="Explain EU data residency in one paragraph."),
        ]
    )

    print(response.message.content)
    print(f"Provider: {gateway.provider}")
    print(f"Model: {gateway.model}")
    print(f"Cost: ${response.cost_usd:.6f}")


if __name__ == "__main__":
    asyncio.run(main())
```

Save this as `mistral_quickstart.py`, then run:

```bash
export MISTRAL_API_KEY="..."
python mistral_quickstart.py
```

`DirectGateway` detects Mistral from the `api.eu.mistral.ai` base URL. You can also pass
`provider="mistral"` explicitly.

## ControlPlaneGateway

In production, route the same message through the IdentArk control plane. The agent does not
hold a Mistral API key. Configure the control-plane session to use Mistral; the provider
credential remains in the control plane.

Inside an IdentArk sandbox, the gateway reads its session configuration from the environment:

```python
import asyncio

from identark import ControlPlaneGateway, Message, Role


async def main() -> None:
    async with ControlPlaneGateway() as gateway:
        response = await gateway.invoke_llm(
            new_messages=[
                Message(role=Role.USER, content="Summarize this report."),
            ]
        )
        print(response.message.content)
        print(f"Cost: ${response.cost_usd:.6f}")


if __name__ == "__main__":
    asyncio.run(main())
```

The sandbox supplies `IDENTARK_SESSION_TOKEN`, `IDENTARK_CONTROL_PLANE_URL`, and, when
needed, `IDENTARK_SESSION_ID`. Outside a sandbox, configure `IDENTARK_API_KEY` and
`IDENTARK_CONTROL_PLANE_URL`. The selected provider and model are configured by the
control-plane session; do not pass a provider API key to the agent.

## Supported Models

`identark/pricing.py` contains the bundled defaults used by `DirectGateway` for cost estimates.
The following values are USD per one million tokens:

| Model identifier | Input | Output |
| --- | ---: | ---: |
| `mistral-large-latest` | $2.00 | $6.00 |
| `mistral-small-latest` | $0.20 | $0.60 |
| `open-mistral-nemo` | $0.15 | $0.15 |
| `codestral-latest` | $0.20 | $0.60 |

These are the SDK's bundled estimates, not live quotes from Mistral. I checked Mistral's
published pricing on 2026-12-01. Its current page lists Mistral Large 4 at $0.70 / $2.10,
Mistral Small 4 at $0.15 / $0.60, and Codestral at $0.30 / $0.90 per million input / output
tokens. Those published rates differ from the corresponding bundled defaults above. The
current model catalogue also lists `open-mistral-nemo` as an older model. Treat the SDK's
current `cost_usd` estimate as potentially stale until the bundled table is updated.

Mistral's `*-latest` aliases can move to newer model generations. Pin a dated model identifier
when reproducible behavior and predictable pricing matter. Check the [Mistral API pricing]
(https://docs.mistral.ai/inference/pricing) and [model lifecycle policy]
(https://docs.mistral.ai/inference/model-lifecycle) before changing model identifiers.

## Configuration Options

`DirectGateway` accepts the same options as other OpenAI-compatible providers:

```python
gateway = DirectGateway(
    llm_client=AsyncOpenAI(
        base_url="https://api.eu.mistral.ai/v1",
        api_key=os.environ["MISTRAL_API_KEY"],
    ),
    model="mistral-large-latest",
    system_prompt="You are a concise technical assistant.",
    cost_cap_usd=1.00,
    workspace_dir="/workspace",
    provider="mistral",
)
```

- `system_prompt` is prepended to each conversation.
- `cost_cap_usd` is a local soft cap. It is checked before the next request; it is not enforced
  by Mistral.
- `workspace_dir` is the local root used by workspace file operations.
- `provider="mistral"` is optional when the base URL contains `mistral.ai`.

## Tool Calling

`DirectGateway` passes OpenAI-format function tools to Mistral's compatible chat endpoint:

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Look up an order by its reference.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reference": {"type": "string"},
                },
                "required": ["reference"],
            },
        },
    },
]

response = await gateway.invoke_llm(
    new_messages=[
        Message(role=Role.USER, content="Check order A-1042."),
    ],
    tools=tools,
)

if response.tool_calls:
    for call in response.tool_calls:
        print(call.function.name, call.function.arguments)
```

The gateway returns tool calls; your application remains responsible for executing the named
function and sending its result back in a follow-up message.

## Streaming

`DirectGateway` also supports streaming through the OpenAI-compatible endpoint:

```python
async for chunk in gateway.invoke_llm_stream(
    new_messages=[
        Message(role=Role.USER, content="Write a short explanation of Raft consensus."),
    ]
):
    if chunk.content:
        print(chunk.content, end="", flush=True)
```

## Multi-Turn Conversations

`DirectGateway` keeps the conversation history in memory. Send only the new messages:

```python
await gateway.invoke_llm(
    new_messages=[Message(role=Role.USER, content="My name is Alex.")],
)

response = await gateway.invoke_llm(
    new_messages=[Message(role=Role.USER, content="What is my name?")],
)
print(response.message.content)
```

Call `gateway.reset()` to clear the local history and accumulated cost.

## Cost Tracking

Every response includes `cost_usd`. Read the accumulated session cost with:

```python
total = await gateway.get_session_cost()
print(f"Session cost: ${total:.6f}")
```

The estimate uses the bundled rates in `identark/pricing.py`. It does not include Mistral's
10% regional-inference surcharge, batch discounts, or cached-input rates. Compare it with
your Mistral Studio usage before using it for billing or budget enforcement.

## Error Handling

The OpenAI-compatible path maps provider errors to IdentArk exceptions:

```python
from identark.exceptions import (
    ContentPolicyError,
    CostCapExceededError,
    ProviderError,
    RateLimitError,
)

try:
    response = await gateway.invoke_llm(
        new_messages=[Message(role=Role.USER, content="Hello")],
    )
except RateLimitError:
    print("Mistral rate limit reached; retry after a delay.")
except ContentPolicyError:
    print("The provider blocked the content.")
except CostCapExceededError:
    print("The local cost cap was reached.")
except ProviderError as exc:
    print(f"Mistral request failed: {exc}")
```

HTTP 429 responses become `RateLimitError`. Content-filter responses become
`ContentPolicyError`. Authentication failures and other provider errors become `ProviderError`.

## EU Regional Inference

Use `https://api.eu.mistral.ai/v1` for Mistral's EU regional inference endpoint. Mistral
documents this endpoint as processing supported inference requests in EU and EFTA data
centres. Regional inference costs 1.1 times the standard list price (a 10% surcharge).

Do not treat this as a guarantee that every kind of data is stored or processed only in the EU.
Mistral notes that account configuration, API keys, billing, usage analytics, and other
operational metadata may be handled outside the selected inference region. Transfers can also
depend on the feature used. Read Mistral's [regional inference documentation]
(https://docs.mistral.ai/inference/regional-inference) and [data storage explanation]
(https://help.mistral.ai/en/articles/347629-where-do-you-store-my-data-or-my-organization-s-data)
before making a data-residency decision.

## Native Mistral Python Client

This `DirectGateway` integration uses `AsyncOpenAI` with Mistral's OpenAI-compatible endpoint.
It does not currently use the native `mistralai` client. The native SDK calls
`client.chat.complete(...)`, while `DirectGateway` calls
`client.chat.completions.create(...)`. Passing a native Mistral client is therefore not
supported by this path. Install `identark[openai]` for the examples on this page; do not
install `identark[mistral]` expecting it to make the native client work with `DirectGateway`.

## Full Example

See [`examples/mistral_eu.py`](../../examples/mistral_eu.py) for the complete runnable
OpenAI-compatible example.

## References

- [Mistral API pricing](https://docs.mistral.ai/inference/pricing)
- [Mistral models](https://docs.mistral.ai/models)
- [Mistral model lifecycle policy](https://docs.mistral.ai/inference/model-lifecycle)
- [Mistral regional inference](https://docs.mistral.ai/inference/regional-inference)
- [Mistral data storage](\n  https://help.mistral.ai/en/articles/347629-where-do-you-store-my-data-or-my-organization-s-data)
