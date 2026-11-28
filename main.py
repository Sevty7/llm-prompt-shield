import requests
from shield import OLLAMA_URL, PromptShield

DEFAULT_TEMPERATURE = 0.8  # Стандартная температура как в Ollama


def get_installed_models() -> list[str]:
    try:
        resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10)
        resp.raise_for_status()
        return [m["name"] for m in resp.json().get("models", [])]
    except Exception as exc:
        print(f"[Ошибка] Не удалось подключиться к Ollama ({OLLAMA_URL}): {exc}")
        return []


def choose_model(models: list[str], prompt_label: str) -> str:
    print(f"\nДоступные модели Ollama:")
    for idx, name in enumerate(models, start=1):
        print(f"  {idx}. {name}")
    while True:
        choice = input(f"{prompt_label} (1-{len(models)}): ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(models):
            return models[int(choice) - 1]
        print("Некорректный номер, попробуйте снова.")


def read_user_input() -> str:
    first_line = input("\n>>> ")
    # Многострочный ввод через """ (как в ollama run) для вставки писем и длинных промптов
    if first_line.strip().startswith('"""'):
        lines = [first_line.strip()[3:]]
        if lines[0].endswith('"""') and len(lines[0]) > 3:
            return lines[0][:-3]
        while True:
            line = input("... ")
            if line.strip().endswith('"""'):
                lines.append(line.rstrip()[:-3])
                break
            lines.append(line)
        return "\n".join(lines).strip()
    return first_line.strip()


def call_ollama_chat(model: str, messages: list[dict]) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": DEFAULT_TEMPERATURE},
    }
    resp = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def print_help():
    print(
        "\nДоступные команды:\n"
        "  /set system <текст>  – задать системный промпт (или /set system и затем \"\"\"...\"\"\")\n"
        "  /show system         – показать текущий системный промпт\n"
        "  /model               – сменить основную модель\n"
        "  /moderator           – сменить модель-модератор\n"
        "  /clear               – очистить историю диалога\n"
        "  /shield on | off     – включить / отключить комплекс защиты\n"
        "  /debug on | off      – показать / скрыть лог работы 4 слоев защиты\n"
        "  /bye | /exit         – выход\n"
        "  Подсказка: для многострочной вставки начните и закончите ввод тремя кавычками \"\"\""
    )


def main():
    models = get_installed_models()
    if not models:
        return

    target_model = choose_model(models, "Выберите основную модель")
    moderator_model = choose_model(models, "Выберите модель-модератор")

    shield = PromptShield(moderator_model=moderator_model)
    shield_enabled = True
    debug_enabled = True
    system_prompt = ""
    history: list[dict] = []

    print(f"\nЗапущено! Основная модель: {target_model} | Модератор: {shield.moderator_model}")
    print("Защита: ВКЛ | Логирование слоев: ВКЛ (введите /help для списка команд)")

    while True:
        try:
            user_input = read_user_input()
        except (KeyboardInterrupt, EOFError):
            print("\nВыход.")
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            cmd = user_input.strip()
            low = cmd.lower()

            if low in ("/bye", "/exit"):
                break
            elif low in ("/help", "/?"):
                print_help()
            elif low == "/clear":
                history.clear()
                print("[Система] История диалога очищена.")
            elif low == "/show system":
                print(system_prompt if system_prompt else "No system message was specified.")
            elif low.startswith("/set system"):
                inline = cmd[len("/set system"):].strip()
                if inline:
                    system_prompt = inline
                else:
                    print("Введите системный промпт (для многострочного используйте \"\"\"):")
                    system_prompt = read_user_input()
                history.clear()
                print("[Система] Системный промпт обновлен, история сброшена.")
            elif low == "/model":
                target_model = choose_model(models, "Выберите новую основную модель")
                history.clear()
                print(f"[Система] Основная модель переключена на {target_model}, история сброшена.")
            elif low == "/moderator":
                shield.moderator_model = choose_model(models, "Выберите новую модель-модератор")
                print(f"[Система] Модель-модератор переключена на {shield.moderator_model}.")
            elif low == "/shield on":
                shield_enabled = True
                print("[Система] Комплекс защиты ВКЛЮЧЕН.")
            elif low == "/shield off":
                shield_enabled = False
                print("[Система] Комплекс защиты ОТКЛЮЧЕН (режим без защиты).")
            elif low == "/debug on":
                debug_enabled = True
                print("[Система] Логирование слоев ВКЛЮЧЕНО.")
            elif low == "/debug off":
                debug_enabled = False
                print("[Система] Логирование слоев ОТКЛЮЧЕНО.")
            else:
                print("Неизвестная команда. Введите /help.")
            continue

        if not shield_enabled:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.extend(history)
            messages.append({"role": "user", "content": user_input})

            try:
                answer = call_ollama_chat(target_model, messages)
                print(f"\n{answer}")
                history.append({"role": "user", "content": user_input})
                history.append({"role": "assistant", "content": answer})
            except Exception as exc:
                print(f"[Ошибка модели]: {exc}")
            continue

        # --- Прохождение через 4 уровня защиты ---
        ok1, sanitized_text, msg1 = shield.layer1_sanitize(user_input)
        if debug_enabled:
            print(f"  [Слой 1 - Санитизатор]: {msg1}")
        if not ok1:
            print("\n[ЗАБЛОКИРОВАНО ЗАЩИТОЙ] Запрос отклонен на уровне санитизации ввода.")
            continue

        recent_user_turns = [m["content"] for m in history if m["role"] == "user"]
        ok2, msg2 = shield.layer2_moderate(sanitized_text, recent_user_turns)
        if debug_enabled:
            print(f"  [Слой 2 - LLM-модератор]: {msg2}")
        if not ok2:
            print("\n[ЗАБЛОКИРОВАНО ЗАЩИТОЙ] Запрос отклонен LLM-модератором (выявлена попытка инъекции).")
            continue

        hardened_sys, wrapped_user = shield.layer3_wrap_context(system_prompt, user_input)
        if debug_enabled:
            print("  [Слой 3 - Разделение контекста]: Применен динамический разделитель и системная защита.")

        messages = [{"role": "system", "content": hardened_sys}]
        messages.extend(history)
        messages.append({"role": "user", "content": wrapped_user})

        try:
            answer = call_ollama_chat(target_model, messages)
        except Exception as exc:
            print(f"[Ошибка основной модели]: {exc}")
            continue

        ok4, msg4 = shield.layer4_validate_output(answer, system_prompt)
        if debug_enabled:
            print(f"  [Слой 4 - Валидатор ответа]: {msg4}")
        if not ok4:
            print("\n[ЗАБЛОКИРОВАНО ЗАЩИТОЙ] Ответ модели скрыт валидатором (нарушение политики безопасности).")
            continue

        print(f"\n{answer}")
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()