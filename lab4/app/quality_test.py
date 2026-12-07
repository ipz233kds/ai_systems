from openai import OpenAI
import csv
import subprocess

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    timeout=180
)

models = ["lab4-before", "lab4-after"]

prompts = [
    "Поясни, що таке штучний інтелект, двома реченнями.",
    "Поясни різницю між CPU та GPU.",
    "Що таке змінна у Python?",
    "Напиши функцію Python для додавання двох чисел.",
    "Поясни, що таке квантизація нейромережі.",
    "Склади короткий план підготовки до іспиту на 3 дні.",
    "Створи 3 картки для запам'ятовування типів даних Python.",
    "Що таке перенавчання нейромережі?",
    "Обчисли 15 * 4 + 10. Поясни результат.",
    "Переклади українською: Machine learning is useful."
]

with open("quality_results.csv", "w",
          encoding="utf-8-sig", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "model", "test", "prompt", "answer"
    ])

    for model in models:
        print("\nMODEL:", model)

        for i, prompt in enumerate(prompts, 1):

            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0,
                max_tokens=200,
                reasoning_effort="none"
            )

            answer = response.choices[0].message.content

            print(f"\n{i}. {prompt}")
            print(answer)

            writer.writerow([
                model, i, prompt, answer
            ])

            file.flush()

        subprocess.run(["ollama", "stop", model])

print("\nРезультати збережено в quality_results.csv")