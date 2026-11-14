# Протокол запуску

Покрокова перевірка того, що програма зібрана правильно, працює і відтворює результати роботи.
Кожен крок має команду, очікуваний результат і що робити, якщо результат інший. Команди
виконуються з кореня репозиторію; шлях `bin` нижче означає `build-gpu/bin/Release`
(або `build-cpu/bin/Release` для збірки без GPU).

Еталонна машина: Windows 10 x64, AMD Ryzen 5 5600H (12 потоків), NVIDIA GeForce RTX 3050 Ti
Laptop (4 ГБ), Visual Studio 2026, CUDA 13.4. Час на іншій машині відрізнятиметься, точність — ні
(усі генератори випадкових чисел мають фіксований seed 42).

---

## 1. Середовище

| № | Перевірка | Команда | Очікується |
|---|---|---|---|
| 1.1 | CMake доступний | `cmake --version` | версія 3.24 або новіша |
| 1.2 | Git доступний | `git --version` | будь-яка версія (потрібен для FetchContent) |
| 1.3 | CUDA (необов'язково) | `nvcc --version` | 13.x; якщо немає — переходьте до збірки без GPU |
| 1.4 | Відеокарта (необов'язково) | `nvidia-smi` | назва карти і версія драйвера |

## 2. Збірка

| № | Крок | Команда | Очікується |
|---|---|---|---|
| 2.1 | Налаштування з GPU | `cmake -S . -B build-gpu -G "Visual Studio 18 2026" -A x64` | рядок `CUDA enabled: ...` |
| 2.2 | Збірка | `cmake --build build-gpu --config Release` | без помилок і попереджень |
| 2.3 | Налаштування без GPU | `cmake -S . -B build-cpu -G "Visual Studio 18 2026" -A x64 -DIC_ENABLE_CUDA=OFF` | налаштування без рядка `CUDA enabled` |
| 2.4 | Збірка без GPU | `cmake --build build-cpu --config Release` | без помилок і попереджень |
| 2.5 | Файли на місці | `dir build-gpu\bin\Release` | `classification-app.exe`, `benchmark.exe`, `tests.exe` |

Якщо на кроці 2.1 CUDA не знайдено, хоча вона встановлена: перевірте змінну `CUDA_PATH`,
видаліть `build-gpu` і повторіть (CMake кешує результат пошуку компілятора).

## 3. Автоматичні тести

| № | Команда | Очікується |
|---|---|---|
| 3.1 | `build-gpu/bin/Release/tests.exe` | `All tests passed (8839 assertions in 203 test cases)`, ~8 с |
| 3.2 | `build-cpu/bin/Release/tests.exe` | `All tests passed` — без GPU усі обчислення йдуть шляхом процесора |

Будь-який червоний тест означає, що збірка непридатна для вимірювань: результати
експериментів не можна вважати достовірними.

## 4. Дані

| № | Перевірка | Очікується |
|---|---|---|
| 4.1 | `data/mnist` містить `train-images-idx3-ubyte.gz` і `train-labels-idx1-ubyte.gz` | 60 000 зображень, 10 класів |
| 4.2 | `data/mnist-test` містить `t10k-images-idx3-ubyte.gz` і `t10k-labels-idx1-ubyte.gz` | 10 000 зображень |
| 4.3 | `data/cifar10` містить `data_batch_1.bin` … `data_batch_5.bin`, `batches.meta.txt` | 50 000 зображень |
| 4.4 | `data/cifar10-test` містить `test_batch.bin`, `batches.meta.txt` | 10 000 зображень |
| 4.5 | Без завантажень: `python tools/make_synthetic_dataset.py --out data/shapes --per-class 400` | 2 000 зображень, 5 класів |

Тестові файли тримаються в окремих каталогах, щоб вони ніколи не потрапили в навчання.

## 5. Швидка перевірка консольної програми

| № | Команда | Очікується |
|---|---|---|
| 5.1 | `bin/benchmark.exe data/mnist --size 28 --grayscale --limit 200 --classifier knn --features hog` | `2000 images in 10 classes`, accuracy ≈ 0.872, ~1 с |
| 5.2 | `bin/benchmark.exe data/mnist --size 28 --grayscale --limit 100 --csv results/quick.csv` | таблиця з 33 рядків, CNN на сирих пікселях ≈ 0.908, файл CSV записано, ~50 с з GPU |
| 5.3 | Повтор 5.2 | у другому рядку виводу `(from cache)`, ті самі числа точності |
| 5.4 | `bin/benchmark.exe data/mnist --size 28 --grayscale --limit 100 --classifier knn --no-gpu` | та сама точність k-NN, що й з GPU (GPU змінює лише час) |

У CSV стовпці: `features, classifier, accuracy, macro_f1, accuracy_mean, accuracy_stddev,
fit_ms, predict_ms, model_kb, train, test`.

## 6. Графічний застосунок

| № | Дія | Очікується |
|---|---|---|
| 6.1 | `bin/classification-app.exe data\mnist --limit 500 --grayscale` | вікно з докінг-панелями; у Dataset — 5000 зображень, 10 класів |
| 6.2 | Training → Classifier: Naive Bayes, Features: Raw pixels → Train | точність ≈ 80 % за долі секунди |
| 6.3 | Те саме з Features: HOG | точність ≈ 93 % — подання ознак змінює результат |
| 6.4 | Image → Open… → будь-яка картинка з цифрою | відповідь моделі і ймовірності класів |
| 6.5 | How it works | покрокові сторінки від пікселів до відповіді на цьому зображенні |
| 6.6 | Models → ввести назву → Save, потім Load | модель з'являється в списку і завантажується з тією самою точністю |
| 6.7 | Toolbar → Benchmark | таблиця всіх комбінацій заповнюється, Stop зупиняє прогін |
| 6.8 | Toolbar → Assistant (за наявності Ollama з `qwen2.5:7b`) | відповідь українською; Check answer показує джерело кожного числа |

Без Ollama помічник повідомляє, що сервер не запущено; решта програми працює повністю.

## 7. Відтворення головних результатів

Повні прогони на офіційних тестових вибірках (час — для еталонної машини з GPU).

| № | Команда | Очікувана точність |
|---|---|---|
| 7.1 | `bin/benchmark.exe data/mnist --size 28 --grayscale --test data/mnist-test --csv results/mnist_official.csv` | CNN 98,93 %, MLP + пікселі 97,78 %, k-NN + PCA 97,45 % |
| 7.2 | `bin/benchmark.exe data/cifar10 --test data/cifar10-test --csv results/cifar10_official.csv` | CNN 67,36 %, MLP + HOG 59,57 %, softmax + HOG 52,61 % |
| 7.3 | `bin/benchmark.exe data/cifar10 --test data/cifar10-test --classifier cnn --augment 1` | 69,76 %, ~30 хв |
| 7.4 | `bin/benchmark.exe data/mnist --size 28 --grayscale --limit 1000 --scaling --no-gpu` | прискорення ≈ 9,8× на 12 потоках |
| 7.5 | `bin/benchmark.exe data/mnist --size 28 --grayscale --limit 1000 --devices` | ті самі відповіді на CPU і GPU, різний лише час |
| 7.6 | `tools/sklearn_check.sh data/mnist mnist "--size 28 --grayscale --limit 300"` (Git Bash, Python зі scikit-learn) | класичні моделі в межах ~1 в. п. від scikit-learn |

Параметри моделей обрано на валідаційній частині (`tools/validate_cifar.sh`), тож офіційна
тестова вибірка використовується лише для фінального виміру.

## 8. Типові проблеми

| Симптом | Причина і рішення |
|---|---|
| `no class subdirectories, idx files or CIFAR batches in ...` | неправильний шлях або розкладка набору — див. розділ 4 |
| CMake не бачить CUDA | задати `CUDA_PATH`, видалити каталог збірки, налаштувати знову |
| `nvcc` відмовляється від компілятора | проєкт уже передає `-allow-unsupported-compiler`; оновіть CUDA Toolkit |
| k-NN на всьому MNIST у вікні довго відповідає | обмежте набір `--limit 500` або використайте GPU |
| Перша відповідь помічника ~3 хв | Ollama рахує на процесорі; встановіть змінну `OLLAMA_VULKAN=0` і перезапустіть Ollama |
| Точність відрізняється від таблиці | перевірте `--size 28 --grayscale` для MNIST і те, що тестовий каталог не входить у навчальний |
