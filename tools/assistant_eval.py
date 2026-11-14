"""Runs the assistant's 12 prepared questions against real contexts copied from the app
("What the model was shown" -> Copy), with the system prompt read from the source, and
flags answers that would embarrass at a defence: Chinese or Russian in a Ukrainian
answer, figures that are not in the context, parameters the classifier does not have.
Writes every answer to assistant_eval_report.txt in the current folder.

    python tools/assistant_eval.py gui/src/assistant_panel.cpp <runs> <name>=<context file> [...] [--new]

--new does what the app does since 2026-10-23: asks again when an answer drifts out of
Ukrainian, then asks for a rewrite, adds the program's note next to the question, and
brings contexts copied from older builds up to the current form. Needs Ollama with
qwen2.5:7b. Contexts and reports of the 2026-10-23 runs are in results/assistant_eval/.
"""
import json, re, sys, urllib.request

source = open(sys.argv[1], encoding='utf-8').read()
block = re.search(r'const char\* kSystemPrompt =(.*?);\n', source, re.S).group(1)
system = ''.join(bytes(m, 'utf-8').decode('unicode_escape').encode('latin-1').decode('utf-8')
                 for m in re.findall(r'"((?:[^"\\]|\\.)*)"', block))
runs = int(sys.argv[2])
NEW = any(a == '--new' for a in sys.argv)
sys.argv = [a for a in sys.argv if a != '--new']
states = []
for arg in sys.argv[3:]:
    name, path = arg.split('=', 1)
    raw = open(path, encoding='utf-8-sig').read()
    context = raw[raw.index('Dataset:'):]
    if '--new' in sys.argv[0] or NEW:
        context = context.replace('Last run: ', 'Last run (on the open dataset mnist): ', 1)
        csv = re.search(r'BENCHMARK \((\S+?\.csv)\)', context)
        if csv and 'mnist' not in csv.group(1):
            start = context.index('BENCHMARK (')
            end = context.index('No parameter search', start)
            line = ('No benchmark table for the open dataset (mnist): the Advisor shows the file ' + csv.group(1) +
                    ', measured on another dataset, so it is not given here. For advice on this dataset the user '
                    'can run Benchmark or load its own table in the Advisor.\n')
            context = context[:start] + line + context[end:]
    states.append((name, context))

QUESTIONS = [
    "Як працює {c}, простими словами?",
    "За що відповідає кожен параметр {c} і які значення задані зараз?",
    "Які сильні й слабкі сторони {c} на цьому наборі даних?",
    "Що ознаки {f} дають {c} і що вони втрачають?",
    "Що тут краще використати і чому?",
    "Чи {c} на {f} - добрий вибір для цього набору, чи щось виміряно краще?",
    "Який варіант найкращий, якщо швидкість передбачення важливіша за точність?",
    "Чому модель робить свою найчастішу помилку?",
    "Наскільки надійний останній результат? Що кажуть розкид між фолдами та F1?",
    "Як можна підвищити точність?",
    "Який один параметр {c} варто змінити першим? Відповідь у вигляді назва = значення.",
    "Поточне налаштування {c} надто просте чи надто складне для цих даних? Запропонуй одну зміну у вигляді назва = значення.",
]

RUSSIAN = re.compile(r'[ыэъё]|[\u3040-\u9fff]|(?<![а-яіїєґ])(сеть|сети|признак\w*|попроб\w*|котор\w*|если|чтоб\w*|можно|нужно|также|очень|лучше|сейчас|здесь|многомер\w*|временем)', re.I)
# The app's own check, ic::MixedLanguage, the same lists.
MIXED_WORD = re.compile(r'(?=\w*[a-zA-Z])(?=\w*[а-яА-ЯіїєґІЇЄҐ])[^\W\d_]+')
APP_MIXED = re.compile(r'[ыэъё]|[\u3040-\u9fff]|(?<![а-яіїєґa-z0-9])(сеть|сети|признак|который|которые|если|чтобы|нужно|можно|очень|лучше|сейчас|здесь|попробу|также|многомер|временем)', re.I)


def numbers_in(text):
    found = []
    for m in re.finditer(r'(?<![\w.])(\d+(?:[.,]\d+)?)\s*(%?)', text):
        value = m.group(1).replace(',', '.')
        found.append((value, m.group(2) == '%'))
    return found


def context_values(context):
    values = set()
    for m in re.finditer(r'\d+(?:\.\d+)?', context):
        v = float(m.group(0))
        values.add(round(v, 4))
        values.add(round(v * 100, 4))  # a share restated as a percentage
    return values


CHOICE_WORDS = ["краще", "найкращ", "найточніш", "швидк", "вибір"]


def NO_TABLE(context, question=''):
    if 'MOST ACCURATE' in context:
        if not any(w in question.lower() for w in CHOICE_WORDS):
            return ''
        lines = [l for l in context.split('\n')
                 if l.startswith('MOST ACCURATE:') or l.startswith('FASTEST WITHIN') or l.startswith('BEST BALANCE')]
        return "\n(Висновки програми з таблиці, відповідай саме з них: " + ' '.join(lines) + ")"
    return ("\n(Довідка програми: порівняння алгоритмів на цьому наборі ще не виміряно, тож чисел для порівняння "
            "немає; на питання, що краще, відповідь - натиснути Benchmark.)")


def ask(context, question):
    body = {"model": "qwen2.5:7b", "stream": False, "options": {"num_ctx": 8192, "temperature": 0.2, "seed": ask.seed},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": "CONTEXT (measured by the program just now):\n" + context +
                          "\nQUESTION:\n" + question + "\n(Відповідай українською мовою.)" + NO_TABLE(context, question)}]}
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        answer = json.loads(r.read())["message"]["content"]
    # The app asks for a rewrite when the answer drifts out of Ukrainian, twice at most.
    ask.rewrites = 0
    first_body = json.dumps(body)

    def dirty(text):
        return APP_MIXED.search(text) or MIXED_WORD.search(text)

    for attempt in range(3 if NEW else 0):
        if not dirty(answer):
            break
        again = json.loads(first_body)
        again["options"]["seed"] = 1000 + attempt + 10 * ask.seed
        req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=json.dumps(again).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            answer = json.loads(r.read())["message"]["content"]
        ask.rewrites += 1
    for _ in range(1 if NEW else 0):
        if not dirty(answer):
            break
        body["messages"] = body["messages"][:2] + [
            {"role": "assistant", "content": answer},
            {"role": "user", "content": "Перепиши свою відповідь повністю українською мовою: без китайських, англійських і "
                                        "російських слів. Числа, назви алгоритмів і параметрів залиш без змін."}]
        req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            answer = json.loads(r.read())["message"]["content"]
        ask.rewrites += 1
    for russian, ukrainian in (("Попробуйте", "Спробуйте"), ("попробуйте", "спробуйте"), ("Попробуй", "Спробуй"),
                               ("попробуй", "спробуй")):
        answer = answer.replace(russian, ukrainian)
    return answer
ask.seed = 0
ask.rewrites = 0

report = []
problems = 0
total = 0
for name, context in states:
    selected = re.search(r'SELECTED ON SCREEN: classifier (.+?), features (.+?)\.', context)
    classifier, features = selected.group(1), selected.group(2)
    labels = re.findall(r'Parameter "([^"]+)"', context)
    known = context_values(context)
    for q, template in enumerate(QUESTIONS):
        question = template.replace('{c}', classifier).replace('{f}', features)
        for run in range(runs):
            ask.seed = run
            answer = ask(context, question)
            total += 1
            flags = ['rewritten'] if ask.rewrites else []
            if MIXED_WORD.search(answer):
                flags.append('mixedword:' + MIXED_WORD.search(answer).group(0))
            if RUSSIAN.search(answer):
                flags.append('russian:' + RUSSIAN.search(answer).group(0))
            if re.search(r'<[^<>\n]{2,40}>', answer):
                flags.append('placeholder')
            for value, percent in numbers_in(answer):
                v = float(value)
                if v in (0, 1, 2, 3, 4, 5, 7, 9, 10, 15, 20, 25, 30, 32, 50, 100) and not percent:
                    continue  # small counts, sizes and suggested settings
                if '.' not in value and not percent:
                    continue
                if round(v, 4) not in known and not any(abs(v - k) < 0.051 for k in known):
                    flags.append('number:' + value + ('%' if percent else ''))
            for m in re.finditer(r'"?([A-Za-z][A-Za-z ()]{1,28}?)"?\s*=\s*[\d.]+', answer):
                label = m.group(1).strip()
                if q >= 10 and labels and not any(label.lower() in l.lower() or l.lower() in label.lower() for l in labels):
                    flags.append('param:' + label)
            latin = len(re.findall(r'[A-Za-z]{4,}', answer))
            words = len(re.findall(r'\w{4,}', answer))
            if words and latin / words > 0.4:
                flags.append('english')
            problems += bool(flags)
            line = f"[{name} q{q + 1} run{run}] {' '.join(flags) or 'ok'}\n  {answer.strip()}\n"
            report.append(line)
            sys.stdout.buffer.write(f"{name} q{q + 1} run{run}: {' '.join(flags) or 'ok'}\n".encode('utf-8'))
            sys.stdout.flush()

open('assistant_eval_report.txt', 'w', encoding='utf-8').write('\n'.join(report))
print(f"flagged {problems} of {total}")
