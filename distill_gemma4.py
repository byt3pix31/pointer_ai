import os
import json
import random
import time
from google import genai
from huggingface_hub import HfApi

EXPERT_DOMAINS = [
    ("01_programmer", "Общий программист: алгоритмы, структуры данных, ООП, паттерны."),
    ("02_sysprog", "Системный программист: C, C++, Rust, память, указатели, SIMD, многопоточность."),
    ("03_web_script", "Скриптовый разработчик: Python, JS, HTML, парсинг, API, JSON."),
    ("04_sysadmin", "Сисадмин Linux/DevOps: bash, systemd, Docker, процессы, права, сервера."),
    ("05_db_net", "Инженер БД и сетей: SQL, индексы, TCP/IP, DNS, HTTP, SSH, порты."),
    ("06_infosec", "Специалист по ИБ: шифрование, хеши, права доступа, защита."),
    ("07_debugger", "Отладчик и архитектор: разбор стектрейсов, поиск багов, рефакторинг."),
    ("08_os_addons", "Оператор ОС и аддонов: чтение файлов, вызов плагинов и утилит."),
    ("09_electronics", "Общий электронщик: схемотехника, ОУ, транзисторы, питание, осциллограф."),
    ("10_embedded", "Инженер МК: STM32, ESP32, Arduino, I2C, SPI, UART, прошивки."),
    ("11_radio", "Радиотехник: антенны, радиочастоты, модуляция, DSP."),
    ("12_mechanics", "Инженер-механик: узлы, механизмы, материалы, чертежи, ремонт."),
    ("13_electrical", "Электрик и энергетик: силовые цепи 220/380В, АКБ, расчет сечений."),
    ("14_math", "Математик: алгебра, матан, диффуры, линейная алгебра, статистика."),
    ("15_physics", "Физик: механика, электродинамика, термодинамика, газы, моли, константы."),
    ("16_chemistry", "Химик: неорганика, органика, стехиометрия, молярные расчеты, реакции."),
    ("17_biochem", "Биохимик: метаболизм, белки, ДНК/РНК, ферменты."),
    ("18_medicine", "Общий медик: анатомия, первая помощь, симптоматика (с проверкой через поиск)."),
    ("19_biology", "Биолог и агроном: растения, почвы, микробиология, экология."),
    ("20_earth_space", "Геолог, географ и астроном: климат, минералы, космос."),
    ("21_philology", "Филолог и редактор: грамматика, пунктуация, стилистика, деловой текст."),
    ("22_translator", "Переводчик: перевод RU/EN, техническая терминология."),
    ("23_history", "Историк: хронология, события, культура."),
    ("24_finance", "Экономист: бюджет, проценты, налоги, микроэкономика."),
    ("25_law", "Юрист: базовое право, договоры, права потребителей (с проверкой в сети)."),
    ("26_psychology", "Психолог и коммуникатор: переговоры, тайм-менеджмент, обучение."),
    ("27_logic", "Аналитик и логик: структурирование задач, сравнение вариантов."),
    ("28_cooking", "Кулинар: рецепты, пропорции, совместимость продуктов."),
    ("29_diy", "Мастер-самоделкин: бытовой ремонт, сантехника, инструменты."),
    ("30_auto", "Автомеханик: ДВС, электрика авто, диагностика неисправностей."),
    ("31_web_synth", "Веб-аналитик: синтез точного ответа из результатов поиска в интернете.")
]

SYSTEM_PROMPT = """Ты — учитель для сверхкомпактной двуязычной (RU + EN) нейросети `pointer` (MoE 1+31 экспертов на C++).
Верни JSON-массив из 10 разнообразных диалогов. Каждый элемент массива — объект вида:
{"user": "запрос пользователя", "assistant": "ответ модели"}

Правила:
1. Строго пиши диалоги на том языке (Русский или English), который указан в задании!
2. Ответы в поле "assistant" должны быть максимально точными, плотными по смыслу, без воды и лишних вступлений.
3. Запросы в поле "user" пиши живым языком (разговорным, кратким, иногда со сленгом).
4. В 30% примеров (когда нужны свежие данные, цены, медицинские дозировки, редкие даташиты или актуальные законы) поле "assistant" ДОЛЖНО начинаться с вызова инструмента по шаблону:
<tool_call>{"name": "web_search", "args": {"query": "search query"}}</tool_call><tool_result>brief factual summary</tool_result>Final accurate answer.
5. Доступные инструменты: web_search(query), read_file(path), exec_bash(cmd).
"""

    FALLBACK_MODELS = [
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
    "gemma-3-27b-it",
    "gemini-2.5-flash"
]


def generate_batch(client: genai.Client, domain_id: str, domain_desc: str, lang: str) -> list[str]:
    lang_label = "РУССКОМ языке (ru)" if lang == "ru" else "АНГЛИЙСКОМ языке (en)"
    prompt = f"Язык генерации: {lang_label}. Домен [{domain_id}]: {domain_desc}"

    resp = None
    for model_id in FALLBACK_MODELS:
        try:
            cfg = {
                "system_instruction": SYSTEM_PROMPT,
                "temperature": 0.9,
                "response_mime_type": "application/json",
            }
            if "gemma-4" in model_id or "gemini-2.5" in model_id:
                cfg["thinking_config"] = {"thinking_level": "minimal"}

            resp = client.models.generate_content(
                model=model_id,
                contents=prompt,
                config=cfg
            )
            if resp and resp.text:
                break
        except Exception as e:
            print(f"  -> {model_id} занята, переключаюсь ({str(e)[:45]}...)")
            time.sleep(1)

    valid_lines = []
    if not resp or not resp.text:
        return valid_lines
    try:
        items = json.loads(resp.text)
        if not isinstance(items, list):
            return valid_lines
        for item in items:
            u = str(item.get("user", "")).strip()
            a = str(item.get("assistant", "")).strip()
            if u and a:
                full_text = f"<bos><user>{u}<assistant>{a}<eos>"
                obj = {"domain": domain_id, "lang": lang, "text": full_text}
                valid_lines.append(json.dumps(obj, ensure_ascii=False))
    except Exception:
        pass
    return valid_lines
    


def main():
    api_key = os.environ["GEMINI_API_KEY"]
    hf_token = os.environ["HF_TOKEN"]
    repo_id = os.environ["HF_DATASET_REPO"]

    client = genai.Client(api_key=api_key)
    hf_api = HfApi(token=hf_token)

    buffer = []
    # 25 батчей по 10 примеров = до 250 валидных строк за прогон (~3-4 минуты)
    for step in range(25):
        domain_id, domain_desc = random.choice(EXPERT_DOMAINS)
        lang = "ru" if random.random() < 0.65 else "en"
        try:
            lines = generate_batch(client, domain_id, domain_desc, lang)
            buffer.extend(lines)
            print(f"[{step+1}/25] {domain_id} ({lang}): +{len(lines)} (всего: {len(buffer)})")
        except Exception as e:
            print(f"[{step+1}/25] Ошибка API: {e}")
            time.sleep(6)
        time.sleep(2.5)

    if not buffer:
        print("Не удалось сгенерировать примеры за этот прогон.")
        return

    ts = int(time.time())
    chunk_name = f"data/chunk_{ts}.jsonl"
    local_file = f"chunk_{ts}.jsonl"
    with open(local_file, "w", encoding="utf-8") as f:
        f.write("\n".join(buffer) + "\n")

    hf_api.upload_file(
        path_or_fileobj=local_file,
        path_in_repo=chunk_name,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"Add {len(buffer)} clean bilingual samples via Gemma 4"
    )
    print(f"Успешно залито {len(buffer)} примеров в {repo_id}/{chunk_name}")


if __name__ == "__main__":
    main()
