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
Сгенерируй 10 разнообразных диалогов в формате JSONL (строго по одному валидному JSON-объекту на строку, без markdown-блоков ```json).
Формат каждой строки:
{"domain": "id_домена", "lang": "ru_или_en", "text": "<bos><user>запрос<assistant>ответ<eos>"}

Правила:
1. Строго пиши диалоги на том языке (Русский или English), который указан в задании!
2. Ответы должны быть максимально точными, плотными по смыслу, без воды и лишних вступлений.
3. Запросы пользователей пиши живым языком (разговорным, кратким, иногда со сленгом).
4. В 30% примеров (особенно когда нужны свежие данные, цены, медицинские дозировки, редкие даташиты или актуальные законы) модель НЕ должна отвечать из головы, а должна вызвать инструмент поиска или аддон по шаблону:
<bos><user>запрос<assistant><tool_call>{"name": "web_search", "args": {"query": "search query"}}</tool_call><tool_result>brief factual summary</tool_result>Final accurate answer.<eos>
5. Доступные инструменты для <tool_call>:
- web_search(query) — поиск в интернете
- read_file(path) — чтение локального файла
- exec_bash(cmd) — выполнение команды в терминале
"""


def generate_batch(client: genai.Client, domain_id: str, domain_desc: str, lang: str) -> list[str]:
    lang_label = "РУССКОМ языке (ru)" if lang == "ru" else "АНГЛИЙСКОМ языке (en)"
    prompt = f"Язык генерации: {lang_label}. Сгенерируй 10 примеров для домена [{domain_id}]: {domain_desc}"
    resp = client.models.generate_content(
        model="gemma-4-31b-it",
        contents=prompt,
        config={
            "system_instruction": SYSTEM_PROMPT,
            "temperature": 0.85,
            "thinking_config": {"thinking_level": "minimal"}
        }
    )
    valid_lines = []
    if not resp.text:
        return valid_lines
    for line in resp.text.strip().splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
            txt = obj.get("text", "")
            if "<bos><user>" in txt and "<assistant>" in txt and "<eos>" in txt:
                obj["domain"] = domain_id
                obj["lang"] = lang
                valid_lines.append(json.dumps(obj, ensure_ascii=False))
        except json.JSONDecodeError:
            continue
    return valid_lines


def main():
    api_key = os.environ["GEMINI_API_KEY"]
    hf_token = os.environ["HF_TOKEN"]
    repo_id = os.environ["HF_DATASET_REPO"]

    client = genai.Client(api_key=api_key)
    hf_api = HfApi(token=hf_token)

    buffer = []
    # 15 батчей по 10 примеров = до 150 строк за один прогон (~2-3 минуты)
    for step in range(15):
        domain_id, domain_desc = random.choice(EXPERT_DOMAINS)
        # 65% на русском, 35% на английском
        lang = "ru" if random.random() < 0.65 else "en"
        try:
            lines = generate_batch(client, domain_id, domain_desc, lang)
            buffer.extend(lines)
            print(f"[{step+1}/15] {domain_id} ({lang}): +{len(lines)} (всего: {len(buffer)})")
        except Exception as e:
            print(f"[{step+1}/15] Ошибка API: {e}")
            time.sleep(6)
        time.sleep(3)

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
        commit_message=f"Add {len(buffer)} bilingual samples via Gemma 4"
    )
    print(f"Успешно залито {len(buffer)} примеров в {repo_id}/{chunk_name}")


if __name__ == "__main__":
    main()
