from __future__ import annotations

from pathlib import Path
import openai
from openai import OpenAI


def _load_system_prompt() -> str:
    prompt_path = Path(__file__).resolve().parent.parent / "prompts" / "system_prompt.md"
    return prompt_path.read_text(encoding="utf-8")


def _format_retrieved(retrieved_chunks: list[dict]) -> str:
    if not retrieved_chunks:
        return "No retrieval context available."
    blocks = []
    for i, item in enumerate(retrieved_chunks, start=1):
        blocks.append(
            f"[Source {i}] file={item['source']} chunk={item['chunk_id']} score={item['score']:.3f}\n{item['text']}"
        )
    return "\n\n".join(blocks)


def answer_question(config, user_question: str, chat_history: list[dict], retrieved_chunks: list[dict], dataset_summary: str) -> str:
    if not config.openai_api_key:
        return (
            "The app is running, but no model API key is configured yet. "
            "Add OPENAI_API_KEY to your .env file, then restart the app."
        )

    client = OpenAI(api_key=config.openai_api_key, base_url=config.openai_base_url)
    system_prompt = _load_system_prompt()
    retrieval_text = _format_retrieved(retrieved_chunks)

    history_text = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in chat_history[-8:]])

    user_content = f"""
User question:
{user_question}

Conversation history:
{history_text}

Uploaded dataset context:
{dataset_summary}

Retrieved knowledge context:
{retrieval_text}

Instructions:
- Answer for a professional biometrics / clinical / CDISC audience.
- Be practical and implementation-oriented.
- If the user is a beginner, explain concepts clearly without going deep into code internals.
- If the answer relies on retrieved context, cite the source file names inline.
- If information is uncertain or missing, say so explicitly.
- Never claim validated analysis if the app has only inspected metadata or previews.
- For dataset questions, separate: (1) what is directly observed, (2) what is likely, (3) what still needs confirmation.
""".strip()

    try:
        response = client.chat.completions.create(
            model=config.openai_model,
            temperature=config.llm_temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        )
    except openai.RateLimitError:
        return ("**OpenAI quota / billing problem.** The API key was rejected with a rate-limit "
                "error — usually a new key with no prepaid credit (add a balance at "
                "platform.openai.com → Billing) or an exhausted quota. The computed analyses "
                "above stay fully available; the AI layer comes back once billing is set.")
    except openai.AuthenticationError:
        return ("**OpenAI key invalid.** The OPENAI_API_KEY was rejected (check for typos or a "
                "revoked key at platform.openai.com → API keys).")
    except openai.APIError as e:
        return f"**OpenAI service error** ({type(e).__name__}). Please try again in a moment."
    return response.choices[0].message.content
