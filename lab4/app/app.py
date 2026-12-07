import gradio as gr
import re

from openai import (
    OpenAI,
    APIConnectionError,
    APITimeoutError,
    APIStatusError
)

MODEL = "lab4-after"

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    timeout=120,
    max_retries=0
)

SYSTEM_PROMPT = """
Create one study flashcard from the supplied fact.
Write in Ukrainian.
Use only information from the supplied fact.
Keep the question and answer short.

Example:
Fact: Python list is a mutable collection.
Q: Яка властивість списку Python?
A: Список можна змінювати.

Return exactly two lines:
Q: question
A: answer
"""


def generate_cards(notes):

    if not notes.strip():
        return "Помилка: введіть конспект."

    lines = [
        line.strip()
        for line in notes.splitlines()
        if line.strip()
    ]

    if len(lines) > 3 or len(notes) > 500:
        return "Введіть до 3 фактів і до 500 символів."

    cards = []

    try:
        for i, fact in enumerate(lines, 1):

            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT
                    },
                    {
                        "role": "user",
                        "content": f"Fact: {fact}"
                    }
                ],
                temperature=0,
                max_tokens=200,
                reasoning_effort="none"
            )

            text = response.choices[0].message.content or ""

            match = re.fullmatch(
                r"\s*Q:\s*(.+?)\s*\nA:\s*(.+?)\s*",
                text.strip()
            )

            if not match:
                cards.append(
                    f"### Картка {i}\n"
                    "Модель повернула некоректний формат.\n\n"
                    f"{text}"
                )
                continue

            cards.append(
                f"### Картка {i}\n"
                f"**Запитання:** {match.group(1)}\n\n"
                f"**Відповідь:** {match.group(2)}"
            )

        return "\n\n---\n\n".join(cards)

    except APITimeoutError:
        return "Помилка: перевищено час очікування."

    except APIConnectionError:
        return "Помилка: перевірте, чи запущено Ollama."

    except APIStatusError as e:
        return f"Помилка сервера: {e.status_code}"


demo = gr.Interface(
    fn=generate_cards,

    inputs=gr.Textbox(
        lines=6,
        label="Конспект",
        placeholder="Введіть до трьох фактів, кожен з нового рядка..."
    ),

    outputs=gr.Markdown(),

    title="AI-помічник студента",

    description=(
        "Генерація навчальних карток "
        "за допомогою локальної моделі Qwen3."
    ),

    examples=[
        ["Python — інтерпретована мова програмування."],
        ["CPU — центральний процесор.\nGPU — графічний процесор."],
        ["Список Python можна змінювати."]
    ]
)

if __name__ == "__main__":
    demo.queue().launch(
        share=False,
        inbrowser=True
    )