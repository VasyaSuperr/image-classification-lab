// Texts of the built-in reference.
#include "ic/reference.h"

#include <sstream>

namespace ic {
namespace {
const ParameterInfo kKnnParameters[] = {
    {"knn.k", "Neighbours (k)",
     {"How many of the most similar training pictures vote on the answer.",
      "Скільки найсхожіших навчальних картинок голосують за відповідь."},
     {"Small k (1-3): the model listens closely to every picture, but one badly drawn or "
      "mislabelled picture in its memory can lead it astray. Large k: calmer decisions, but "
      "similar classes (such as 4 and 9) are confused more often. Start with 3-7; an odd "
      "number makes a tie less likely.",
      "Мале k (1-3): модель уважно слухає кожну картинку, але одна погано намальована чи "
      "неправильно підписана картинка в пам'яті може її збити. Велике k: рішення спокійніше, "
      "але схожі класи (наприклад, 4 і 9) плутаються частіше. Почніть із 3-7; непарне число "
      "зменшує шанс нічиєї."}},
    {"knn.metric", "Distance",
     {"How to measure how different two pictures are. Euclidean: the differences of all the "
      "numbers are squared, added up and the square root taken, a \"straight line\" distance. "
      "Manhattan: the differences are simply added up, without their signs. Cosine: only the "
      "pattern of the numbers counts, not how large they are.",
      "Як міряти, наскільки дві картинки різні. Евклідова: різниці всіх чисел підносять до "
      "квадрата, додають і беруть корінь - «відстань по прямій». Мангеттенська: різниці просто "
      "додають, без знаку. Косинусна: важить лише «малюнок» чисел, а не те, наскільки вони "
      "великі."},
     {"Euclidean is the usual choice. Manhattan pays less attention to a few very different "
      "dots. Cosine ignores how bright a picture is overall and often suits histograms and HOG.",
      "Евклідова - звичайний вибір. Мангеттенська менше зважає на кілька дуже різних крапок. "
      "Косинусна не зважає на загальну яскравість картинки й часто пасує до гістограм і HOG."}},
    {"knn.weighted", "Weight votes by distance",
     {"Whether a closer neighbour's vote counts for more. Off: every neighbour has one vote. On: "
      "a vote is 1 divided by the difference, so the most similar picture counts the most.",
      "Чи важить голос ближчого сусіда більше. Вимкнено: кожен сусід має один голос. Увімкнено: "
      "голос дорівнює 1, поділеній на відмінність, тож найсхожіша картинка важить найбільше."},
     {"Helps when k is large: distant neighbours stop outvoting the close ones. With k = 1 it "
      "changes nothing.",
      "Допомагає при великому k: далекі сусіди перестають перекрикувати близьких. При k = 1 "
      "нічого не змінює."}},
};

const ParameterInfo kCentroidParameters[] = {
    {"centroid.metric", "Distance",
     {"How to measure the difference between a picture and the typical (average) picture of each "
      "class. The same three ways as in k-NN.",
      "Як міряти відмінність між картинкою і типовою (середньою) картинкою кожного класу. Ті "
      "самі три способи, що й у k-NN."},
     {"Euclidean is the usual choice; cosine ignores overall brightness. The model has no other "
      "setting, so trying all three takes seconds.",
      "Евклідова - звичайний вибір; косинусна не зважає на загальну яскравість. Інших "
      "налаштувань модель не має, тож перепробувати всі три - справа секунд."}},
};

const ParameterInfo kNaiveBayesParameters[] = {
    {"nb.smoothing", "Variance smoothing",
     {"A small number added to how much each number of the picture usually varies. Why: if a "
      "pixel is black in every training \"1\", its variation is zero, and any dot of ink there "
      "would make \"1\" completely impossible. The addition softens that.",
      "Маленьке число, яке додають до того, наскільки зазвичай змінюється кожне число картинки. "
      "Навіщо: якщо в усіх навчальних «1» якийсь піксель завжди чорний, його зміна дорівнює "
      "нулю, і будь-яка крапка чорнила там зробила б «1» зовсім неможливою. Добавка це "
      "пом'якшує."},
     {"Too small: a few such pixels decide everything and accuracy drops. Too large: all classes "
      "start to look alike. The slider is logarithmic; try 0.001-0.1.",
      "Замала: кілька таких пікселів вирішують усе, і точність падає. Завелика: усі класи стають "
      "схожими. Повзунок логарифмічний; спробуйте 0.001-0.1."}},
};

const ParameterInfo kSoftmaxParameters[] = {
    {"softmax.lr", "Learning rate",
     {"How big a step the model takes each time it corrects its weights after a mistake. Here "
      "it is relative: the program divides it by how many numbers the picture has, so one value "
      "suits both HOG (324 numbers) and raw pixels (thousands).",
      "Наскільки великий крок робить модель, коли виправляє свої ваги після помилки. Тут він "
      "відносний: програма сама ділить його на кількість чисел у картинці, тож одне значення "
      "годиться і для HOG (324 числа), і для сирих пікселів (тисячі)."},
     {"Too large: the error line on the graph jumps or climbs and the model learns nothing. Too "
      "small: the error falls very slowly and training ends before the model has learned. The "
      "default is 1.0; change it three times at a go.",
      "Завеликий: лінія помилки на графіку стрибає або росте, і модель нічого не вчить. Замалий: "
      "помилка падає дуже повільно, і навчання закінчується раніше, ніж модель навчиться. Типово "
      "1.0; змінюйте втричі за раз."}},
    {"softmax.epochs", "Epochs",
     {"How many times the model looks through all the training pictures.",
      "Скільки разів модель переглядає всі навчальні картинки."},
     {"More means longer training and usually a better result, until the error line on the graph "
      "levels off; after that it only wastes time.",
      "Більше - довше навчання і зазвичай кращий результат, поки лінія помилки на графіку не "
      "стане рівною; далі це лише марна трата часу."}},
    {"softmax.batch", "Batch size",
     {"How many pictures the model looks at before it corrects its weights once (their mistakes "
      "are averaged).",
      "Скільки картинок модель переглядає, перш ніж один раз виправити ваги (їхні помилки "
      "усереднюються)."},
     {"Few (1-8): many small, jittery corrections. Many (64-128): fewer, smoother corrections and "
      "faster passes. 16-64 is usual.",
      "Мало (1-8): багато дрібних, смиканих виправлень. Багато (64-128): рідші, плавніші "
      "виправлення і швидші перегляди. Зазвичай 16-64."}},
    {"softmax.l2", "L2",
     {"A penalty for weights that grow too large. It keeps the model from memorising the training "
      "pictures instead of learning a general rule (regularisation).",
      "Штраф за надто великі ваги. Не дає моделі зазубрити навчальні картинки замість того, щоб "
      "навчитися загального правила (регуляризація)."},
     {"Raise it when accuracy on the training pictures is much higher than on the test ones; "
      "lower it when both are low. Zero switches it off.",
      "Збільшуйте, коли точність на навчальних картинках набагато вища, ніж на тестових; "
      "зменшуйте, коли обидві низькі. Нуль вимикає штраф."}},
};

const ParameterInfo kSvmParameters[] = {
    {"svm.c", "C",
     {"How strictly the model punishes itself for mistakes on the training pictures, compared with "
      "its wish to draw the border between classes with plenty of room to spare.",
      "Наскільки суворо модель карає себе за помилки на навчальних картинках, порівняно з "
      "бажанням провести межу між класами із запасом."},
     {"Large C: the model tries not to miss a single training picture and may memorise them. "
      "Small C: a simpler border with more room, but the model may learn too little. Try 0.01, "
      "0.1, 1, 10.",
      "Велике C: модель намагається не помилитися на жодній навчальній картинці й може їх "
      "зазубрити. Мале C: простіша межа з більшим запасом, але модель може недовчитися. Пробуйте "
      "0.01, 0.1, 1, 10."}},
    {"svm.lr", "Learning rate",
     {"How big a step the model takes when it corrects its weights; relative to the number of "
      "numbers in the picture, as in softmax.",
      "Наскільки великий крок робить модель, виправляючи ваги; відносний до кількості чисел у "
      "картинці, як і в softmax."},
     {"Too large and training falls apart; too small and 300 passes are not enough. The default "
      "is 0.03.",
      "Завеликий - навчання розвалюється; замалий - 300 переглядів не вистачає. Типово 0.03."}},
    {"svm.epochs", "Epochs",
     {"How many times the model looks through all the training pictures. Its way of learning is "
      "slow, so it needs more passes than the other models.",
      "Скільки разів модель переглядає всі навчальні картинки. Її спосіб навчання повільний, тож "
      "їй потрібно більше переглядів, ніж іншим моделям."},
     {"Below about 100 the model is clearly undertrained. The default is 300; more still helps a "
      "little and takes proportionally longer.",
      "Менше приблизно 100 - модель помітно недовчена. Типово 300; більше ще трохи допомагає й "
      "триває пропорційно довше."}},
};

const ParameterInfo kTreeParameters[] = {
    {"tree.depth", "Max depth",
     {"The most yes/no questions the tree may ask before it has to answer.",
      "Найбільше запитань «так чи ні», які дерево може поставити, перш ніж мусить відповісти."},
     {"Too few questions: the tree is too simple and makes mistakes. Too many: it remembers the "
      "training pictures word for word (memorises) and does worse on new ones. Try 6-16.",
      "Замало запитань: дерево надто просте й помиляється. Забагато: воно запам'ятовує "
      "навчальні картинки дослівно (зазубрює) і гірше працює на нових. Спробуйте 6-16."}},
    {"tree.leaf", "Min samples in leaf",
     {"The fewest training pictures that may be left at the end of a branch (in a leaf). A "
      "question that would leave fewer is not asked.",
      "Найменше навчальних картинок, яке може лишитися в кінці гілки (у листку). Запитання, після "
      "якого лишилося б менше, дерево не ставить."},
     {"1 lets the tree single out one picture, which is memorising. 2-10 cuts such branches off "
      "and often helps.",
      "1 дозволяє дереву виділити одну-єдину картинку - це зазубрювання. 2-10 відрізає такі "
      "гілки й часто допомагає."}},
    {"tree.criterion", "Criterion",
     {"How the tree measures how mixed the classes in a group of pictures are, to pick the best "
      "question: Gini or entropy.",
      "Як дерево міряє, наскільки перемішані класи в групі картинок, щоб вибрати найкраще "
      "запитання: Джині або ентропія."},
     {"The two nearly always choose similar questions; the difference is usually under one "
      "percent. Gini is slightly faster.",
      "Обидва майже завжди вибирають схожі запитання; різниця зазвичай менша за один відсоток. "
      "Джині трохи швидший."}},
};

const ParameterInfo kForestParameters[] = {
    {"forest.trees", "Trees",
     {"How many trees to grow. Each learns from its own random selection of the training pictures; "
      "the forest averages what their leaves say.",
      "Скільки дерев виростити. Кожне вчиться на своїй випадковій вибірці навчальних картинок; "
      "ліс усереднює те, що кажуть їхні листки."},
     {"More trees give a steadier answer, and more trees never hurt by themselves, but accuracy "
      "hardly grows after about 50-100 while time and size keep growing.",
      "Більше дерев - стабільніша відповідь, і сама кількість дерев не шкодить, але після "
      "приблизно 50-100 точність майже не росте, а час і розмір ростуть далі."}},
    {"forest.depth", "Max depth",
     {"The most questions each tree of the forest may ask.",
      "Найбільше запитань, які може поставити кожне дерево лісу."},
     {"Trees in a forest may be deeper than a single tree: averaging cancels out their individual "
      "mistakes. Try 12-24.",
      "Дерева в лісі можуть бути глибшими за одне дерево: усереднення гасить їхні окремі "
      "помилки. Спробуйте 12-24."}},
    {"forest.features", "Features per split",
     {"From how many randomly chosen numbers of the picture a tree picks each question. Zero: "
      "automatically, the square root of how many numbers there are (32 for 1024 pixels).",
      "Зі скількох випадково вибраних чисел картинки дерево вибирає кожне запитання. Нуль - "
      "автоматично: корінь із кількості чисел (32 для 1024 пікселів)."},
     {"Fewer make the trees more different from each other, which is exactly why together they "
      "are strong, and faster. Too few and every tree is weak.",
      "Менше - дерева різніші між собою (саме тому разом вони сильні) і швидші. Замало - і "
      "кожне дерево слабке."}},
};

const ParameterInfo kMlpParameters[] = {
    {"mlp.hidden", "Hidden",
     {"How many \"neurons\" the first (L1) and second (L2) hidden layers have. A neuron is a small "
      "formula: it multiplies numbers by its own weights, adds them up and passes the result on. "
      "Zero in L2 leaves a single layer.",
      "Скільки «нейронів» у першому (L1) і другому (L2) прихованих шарах. Нейрон - маленька "
      "формула: множить числа на свої ваги, додає й передає результат далі. Нуль у L2 - лише "
      "один шар."},
     {"More neurons can notice subtler differences but learn longer and, on small sets, tend to "
      "memorise. 64-128 in one layer is a good start.",
      "Більше нейронів можуть помітити тонші відмінності, але вчаться довше і на малих наборах "
      "схильні зазубрювати. 64-128 в одному шарі - добрий початок."}},
    {"mlp.activation", "Activation",
     {"The \"switch\" after each neuron. ReLU: a negative result becomes zero, a positive one stays. "
      "tanh: squeezes any result smoothly into the range from -1 to 1. Without a switch several "
      "layers would work like one.",
      "«Вимикач» після кожного нейрона. ReLU: від'ємний результат стає нулем, додатний лишається. "
      "tanh: плавно стискає будь-який результат у межі від -1 до 1. Без вимикача кілька шарів "
      "працювали б як один."},
     {"ReLU learns faster and is the default. tanh is sometimes steadier in small networks but "
      "learns more slowly.",
      "ReLU вчиться швидше, тому вибраний типово. tanh інколи стабільніший у малих мережах, але "
      "вчиться повільніше."}},
    {"mlp.lr", "Learning rate",
     {"How big a step the network takes when it corrects its weights after each group of pictures.",
      "Наскільки великий крок робить мережа, виправляючи ваги після кожної групи картинок."},
     {"Too large: the error line jumps or disappears (NaN). Too small: it falls slowly. The "
      "default is 0.05; change it three times at a go and watch the graph.",
      "Завеликий: лінія помилки стрибає або зникає (NaN). Замалий: падає повільно. Типово 0.05; "
      "змінюйте втричі за раз і дивіться на графік."}},
    {"mlp.epochs", "Epochs",
     {"How many times the network looks through all the training pictures.",
      "Скільки разів мережа переглядає всі навчальні картинки."},
     {"Train until the error line levels off. Far more than that drives accuracy on the training "
      "pictures to 100% while on the test ones it stops growing: memorising.",
      "Навчайте, поки лінія помилки не стане рівною. Набагато більше доводить точність на "
      "навчальних картинках до 100%, а на тестових вона вже не росте: це зазубрювання."}},
    {"mlp.batch", "Batch size",
     {"How many pictures the network looks at before it corrects its weights once.",
      "Скільки картинок мережа переглядає, перш ніж один раз виправити ваги."},
     {"Few: jittery but frequent corrections. Many: smooth, rarer corrections and faster passes. "
      "16-64 is usual.",
      "Мало: смикані, але часті виправлення. Багато: плавні, рідші виправлення і швидші "
      "перегляди. Зазвичай 16-64."}},
};

const ParameterInfo kCnnParameters[] = {
    {"cnn.filters", "Filters",
     {"How many filters the first (F1) and second (F2) layers have. A filter is a small square of "
      "weights that looks for one pattern in the picture: a stroke, a corner, an arc.",
      "Скільки фільтрів у першому (F1) і другому (F2) шарах. Фільтр - маленький квадрат ваг, який "
      "шукає на картинці один візерунок: рисочку, кут, дугу."},
     {"More filters find more kinds of pattern, but time grows in proportion. Usually the second "
      "layer has twice as many: 8/16, 16/32, 32/64.",
      "Більше фільтрів знаходять більше видів візерунків, але час росте пропорційно. Зазвичай "
      "другий шар удвічі більший: 8/16, 16/32, 32/64."}},
    {"cnn.kernel", "Kernel",
     {"The size of a filter's square in pixels (3 means 3x3).",
      "Розмір квадрата фільтра в пікселях (3 - це 3x3)."},
     {"3 is the usual choice for 28-32 pixel pictures. 5 or 7 see bigger pieces at once but have "
      "more weights and are slower.",
      "3 - звичайний вибір для картинок 28-32 пікселі. 5 або 7 бачать більші шматки одразу, але "
      "мають більше ваг і повільніші."}},
    {"cnn.hidden", "Hidden",
     {"How many ordinary neurons stand between the filters and the answer. Zero connects the "
      "filters to the answer directly.",
      "Скільки звичайних нейронів стоїть між фільтрами й відповіддю. Нуль з'єднує фільтри з "
      "відповіддю напряму."},
     {"Such a layer lets the network combine the patterns it found; 64-128 helped on CIFAR-10. "
      "More means more weights and a risk of memorising.",
      "Такий шар дає мережі змогу поєднувати знайдені візерунки; 64-128 допомогли на CIFAR-10. "
      "Більше - це більше ваг і ризик зазубрити."}},
    {"cnn.lr", "Learning rate",
     {"How big a step the network takes when it corrects its weights.",
      "Наскільки великий крок робить мережа, виправляючи ваги."},
     {"The most sensitive setting of the network. With momentum 0.9 keep it small: 0.001-0.01, "
      "default 0.001. If the error does not fall or turns into NaN, divide it by 3.",
      "Найчутливіше налаштування мережі. З моментом 0.9 тримайте його малим: 0.001-0.01, типово "
      "0.001. Якщо помилка не падає або стає NaN - поділіть на 3."}},
    {"cnn.momentum", "Momentum",
     {"Inertia: the share of the previous step added to the next one. Like a ball rolling downhill: "
      "while the direction stays the same, it speeds up. Zero means no inertia.",
      "Інерція: частка попереднього кроку, яку додають до наступного. Як м'яч, що котиться з "
      "гори: поки напрямок не змінюється, рух пришвидшується. Нуль - без інерції."},
     {"0.9 is standard and speeds training up several times. With inertia the learning rate must be "
      "smaller.",
      "0.9 - стандарт, пришвидшує навчання в кілька разів. З інерцією крок навчання має бути "
      "меншим."}},
    {"cnn.epochs", "Epochs",
     {"How many times the network looks through all the training pictures.",
      "Скільки разів мережа переглядає всі навчальні картинки."},
     {"Every pass is long for a CNN. 5 is enough for MNIST, 15 for CIFAR-10; stop when the error "
      "line has levelled off.",
      "Кожен перегляд для CNN довгий. Для MNIST досить 5, для CIFAR-10 - 15; зупиняйтеся, коли "
      "лінія помилки стала рівною."}},
};

const ParameterInfo kRunParameters[] = {
    {"data.size", "Input size",
     {"Every picture is shrunk or enlarged to this many pixels on each side before anything else, "
      "so all of them become tables of the same size.",
      "Кожну картинку спершу зменшують чи збільшують до стількох пікселів по кожній стороні, "
      "щоб усі стали таблицями однакового розміру."},
     {"Larger keeps finer detail but gives more numbers, so everything is slower. 32 suits digits "
      "and CIFAR-10; at 16 HOG has only 2 x 2 squares of 8 x 8 to describe the shape with.",
      "Більший розмір зберігає дрібні деталі, але дає більше чисел, тож усе повільніше. Для цифр і "
      "CIFAR-10 підходить 32; на 16 у HOG лишається лише 2 x 2 квадрати 8 x 8, щоб описати форму."}},
    {"data.greyscale", "Greyscale",
     {"Turns each colour pixel into one brightness number instead of three (red, green, blue).",
      "Перетворює кожен кольоровий піксель на одне число яскравості замість трьох (червоний, "
      "зелений, синій)."},
     {"Three times fewer numbers and faster. Turn it off when colour tells the classes apart "
      "(sky against grass), leave it on for digits.",
      "Утричі менше чисел і швидше. Вимикайте, коли класи відрізняються кольором (небо і трава); "
      "для цифр залишайте ввімкненим."}},
    {"data.equalize", "Equalise",
     {"Stretches the brightness of each picture: its darkest pixel becomes 0 and its brightest 255, "
      "the rest spread evenly in between.",
      "Розтягує яскравість кожної картинки: найтемніший піксель стає 0, найсвітліший 255, решта "
      "рівномірно між ними."},
     {"Helps when photos are taken in different light, so a pale and a dark one look alike. "
      "Little difference on clean scans such as MNIST.",
      "Допомагає, коли фото зроблені за різного світла: бліде й темне стають схожими. На чистих "
      "сканах на кшталт MNIST різниця невелика."}},
    {"data.per_class", "Per class",
     {"How many pictures of each class to load at most. 0 loads all of them.",
      "Скільки картинок кожного класу завантажити щонайбільше. 0 - усі."},
     {"A few hundred per class gives a first answer in seconds; all of them give the best "
      "accuracy but k-NN and the networks then take minutes.",
      "Кілька сотень на клас дають першу відповідь за секунди; усі - найкращу точність, але k-NN "
      "і мережі тоді рахують хвилинами."}},
    {"data.cache", "Use cache",
     {"Keeps the already prepared pictures in a file, so the next load with the same settings "
      "skips reading and resizing.",
      "Зберігає вже підготовані картинки у файлі, тож наступне завантаження з тими самими "
      "налаштуваннями не читає й не змінює їх наново."},
     {"Leave it on. Turn it off only to measure how long the preparation itself takes.",
      "Залишайте ввімкненим. Вимикайте лише, щоб заміряти, скільки триває сама підготовка."}},
    {"run.augment", "Augment",
     {"Adds altered copies of every training picture: slightly turned, shifted, enlarged, mirrored, "
      "with a little noise. The model sees more variants. Test pictures are never altered.",
      "Додає до навчання змінені копії кожної навчальної картинки: трохи повернуті, зсунуті, "
      "збільшені, віддзеркалені, з невеликим шумом. Модель бачить більше варіантів. Тестові "
      "картинки не змінюються."},
     {"More copies usually help a CNN or MLP on photographs, but training takes proportionally "
      "longer. Mirroring can hurt on digits and letters (a mirrored 2 is not a 2).",
      "Більше копій зазвичай допомагає CNN чи MLP на фотографіях, але навчання триває "
      "пропорційно довше. Віддзеркалення може зашкодити на цифрах і літерах (дзеркальна 2 - вже "
      "не 2)."}},
    {"run.cross_validation", "Cross-validate",
     {"Splits the pictures into several parts (folds). Each part in turn is used to test while the "
      "model learns from the rest. The result is the average accuracy and how much it varies.",
      "Ділить картинки на кілька частин (фолдів). Кожна частина по черзі стає перевірочною, а "
      "модель вчиться на решті. Результат - середня точність і наскільки вона коливається."},
     {"A more reliable figure than a single split, but the model is trained once per part, so it "
      "takes that many times longer. 5 parts is the usual choice.",
      "Надійніша оцінка, ніж один поділ, але модель вчиться по разу на кожну частину, тож це в "
      "стільки ж разів довше. Зазвичай беруть 5 частин."}},
    {"run.test_fraction", "Test fraction",
     {"With cross-validation off: the share of the pictures put aside and used only to check the "
      "accuracy.",
      "Коли перехресну перевірку вимкнено: частка картинок, відкладених лише для перевірки "
      "точності."},
     {"A larger share checks more reliably but leaves fewer pictures to learn from. 0.2-0.3 is "
      "usual.",
      "Більша частка перевіряє надійніше, але лишає менше картинок для навчання. Зазвичай "
      "0.2-0.3."}},
    {"run.seed", "Seed",
     {"The number the program's randomness starts from: it decides which pictures go to the test and "
      "what the weights start from.",
      "Число, з якого починається «випадковість» програми: від нього залежить, які картинки "
      "підуть на перевірку і з чого почнуться ваги."},
     {"The same number repeats the same result exactly. Changing it shows how much of a difference "
      "between two runs is just chance.",
      "Те саме число точно повторює результат. Змінивши його, видно, яка частина різниці між "
      "двома прогонами - просто випадковість."}},
    {"run.threads", "Threads",
     {"Into how many parts the processor's work is split; the parts run at the same time on "
      "different cores.",
      "На скільки частин розділити роботу процесора; частини виконуються одночасно на різних "
      "ядрах."},
     {"More threads finish sooner; the answer does not change. Lower it to measure the speed-up.",
      "Більше потоків - швидше; відповідь не змінюється. Зменшуйте, щоб виміряти прискорення."}},
    {"run.live", "Live",
     {"Reruns the experiment as soon as a setting of a fast model (k-NN, centroid, naive Bayes, "
      "tree) is changed.",
      "Перезапускає експеримент одразу після зміни налаштування швидкої моделі (k-NN, центроїд, "
      "наївний Баєс, дерево)."},
     {"Models that train for seconds or minutes are never rerun this way; they wait for Run.",
      "Моделі, що вчаться секунди чи хвилини, так не перезапускаються; вони чекають на Run."}},
    {"run.gpu", "Use GPU",
     {"Runs k-NN, the MLP and the CNN on the graphics card, if there is one.",
      "Виконує k-NN, MLP і CNN на відеокарті, якщо вона є."},
     {"Only the time changes, never the answer. Switch it off to time the same run on the "
      "processor.",
      "Змінюється лише час, відповідь - ніколи. Вимкніть, щоб заміряти той самий прогін на "
      "процесорі."}},
};

const ClassifierInfo kClassifiers[] = {
    {ClassifierKind::kKnn,
     {"k nearest neighbours: the answer is the class most common among the k training pictures most like the new one.",
      "k найближчих сусідів: відповідь - клас, якого найбільше серед k навчальних картинок, найсхожіших на нову."},
     {"1. Learning: the model simply stores the numbers of every training picture together with its class. Nothing is "
      "computed.\n"
      "2. To answer, it measures the distance from the new picture to every stored picture, number by number. Euclidean "
      "(the default): the differences of matching numbers are squared, added up and the square root is taken. Manhattan: "
      "the differences are added up without their signs. Cosine: only the pattern of the numbers is compared, not their "
      "size.\n"
      "3. It sorts the distances and keeps the k smallest: the k neighbours.\n"
      "4. Each neighbour gives one vote to its class (with \"Weight votes by distance\" on, 1 / distance instead). The class "
      "with the most votes is the answer; on a tie, the class that comes first in the list wins.",
      "1. Навчання: модель просто зберігає числа кожної навчальної картинки разом з її класом. Нічого не рахується.\n"
      "2. Щоб відповісти, вона міряє відстань від нової картинки до кожної збереженої, число за числом. Евклідова "
      "(типово): різниці відповідних чисел підносять до квадрата, додають і беруть корінь. Мангеттенська: різниці "
      "просто додають без знаку. Косинусна: порівнюють лише «малюнок» чисел, а не їхню величину.\n"
      "3. Відстані сортує й бере k найменших - це k сусідів.\n"
      "4. Кожен сусід дає один голос своєму класу (з увімкненим «Weight votes by distance» - 1 / відстань). Клас із "
      "найбільшою кількістю голосів - відповідь; при нічиї перемагає клас, що стоїть першим у списку."},
     {"The simplest idea; often accurate; changing k works at once, without retraining.",
      "Найпростіша ідея; часто точна; зміна k діє одразу, без перенавчання."},
     {"The slowest to answer and the largest: both grow with the number of training pictures. "
      "Works poorly when there are many numbers and few of them are useful.",
      "Відповідає найповільніше і займає найбільше місця: усе росте з кількістю навчальних "
      "картинок. Погано працює, коли чисел багато, а корисних серед них мало."},
     kKnnParameters},
    {ClassifierKind::kNearestCentroid,
     {"Nearest centroid: every class is one average picture; the answer is the class whose average is the closest.",
      "Найближчий центроїд: кожен клас - одна середня картинка; відповідь - клас, чия середня найближча."},
     {"1. Learning: for every class, the numbers of all its training pictures are averaged, number by number. That is the "
      "class's average picture (its centroid). 10 classes give 10 averages, and that is the whole model.\n"
      "2. To answer, the distance from the new picture to each of the averages is measured, the same way as in k-NN.\n"
      "3. The class of the nearest average is the answer.",
      "1. Навчання: для кожного класу числа всіх його навчальних картинок усереднюють, число за числом. Це середня "
      "картинка класу (центроїд). 10 класів дають 10 середніх, і це вся модель.\n"
      "2. Щоб відповісти, міряють відстань від нової картинки до кожної середньої - так само, як у k-NN.\n"
      "3. Клас найближчої середньої - відповідь."},
     {"The fastest to learn and to answer, and the smallest. A good starting point to compare "
      "others with.",
      "Найшвидша в навчанні й відповіді і найменша. Добра точка відліку, щоб порівнювати інші."},
     {"One average picture cannot describe a class that looks different from picture to picture "
      "(a 7 with and without a bar), so accuracy is the lowest.",
      "Одна середня картинка не описує клас, який виглядає по-різному (7 з рискою і без), тож "
      "точність найнижча."},
     kCentroidParameters},
    {ClassifierKind::kNaiveBayes,
     {"Naive Bayes: for every class it remembers what each number of a picture is usually like, and picks the class for "
      "which the new picture's numbers are the most typical.",
      "Наївний Баєс: для кожного класу пам'ятає, яким зазвичай буває кожне число картинки, і обирає клас, для якого числа "
      "нової картинки найтиповіші."},
     {"1. Learning, for every class separately: for every number of the picture, its average over the class's training "
      "pictures and how much it varies (its spread; a small amount, Variance smoothing, is added so it is never zero). Also "
      "the share of each class among the training pictures.\n"
      "2. To answer, for every class and every number: how typical is this value for this class? It is judged by a bell "
      "curve with the class's average and spread: near the average the score is high, far from it low, and a number that "
      "hardly varies in the class punishes any deviation hard. The scores are logarithms, so they are added rather than "
      "multiplied.\n"
      "3. A class's total = the logarithm of its share + the scores of all numbers. The highest total is the answer.\n"
      "Every number is judged on its own, as if it had nothing to do with its neighbours: that is why it is called naive.",
      "1. Навчання, для кожного класу окремо: для кожного числа картинки - його середнє по навчальних картинках класу і "
      "наскільки воно змінюється (розкид; додають невелику добавку, Variance smoothing, щоб він не був нулем). А ще "
      "частку кожного класу серед навчальних картинок.\n"
      "2. Щоб відповісти, для кожного класу й кожного числа: наскільки це значення типове для цього класу? Оцінюють за "
      "кривою-дзвоном із середнім і розкидом класу: біля середнього бал високий, далеко - низький, а число, яке в класі "
      "майже не змінюється, різко карає за будь-яке відхилення. Бали - це логарифми, тому їх додають, а не множать.\n"
      "3. Підсумок класу = логарифм його частки + бали всіх чисел. Найбільший підсумок - відповідь.\n"
      "Кожне число оцінюється окремо, ніби воно не пов'язане з сусідами, - тому й «наївний»."},
     {"Very fast, tiny, only one setting. Gains a lot from good features (HOG).",
      "Дуже швидкий, крихітний, лише одне налаштування. Сильно виграє від добрих ознак (HOG)."},
     {"Neighbouring pixels are in fact closely linked, so on raw pixels the assumption is wrong: "
      "the model is overconfident and wrong more often.",
      "Сусідні пікселі насправді тісно пов'язані, тож на сирих пікселях припущення хибне: модель "
      "надто впевнена й частіше помиляється."},
     kNaiveBayesParameters},
    {ClassifierKind::kSoftmax,
     {"Softmax regression: every class has one weight for every number of the picture; the weighted sums become "
      "probabilities.",
      "Softmax-регресія: кожен клас має по вазі на кожне число картинки; зважені суми стають ймовірностями."},
     {"1. Preparation: every number is brought to a common scale (its average over the training pictures is subtracted and "
      "the result divided by its spread), so that no number weighs more just because it is large.\n"
      "2. The model has one weight per number per class and one bias per class, all starting at zero. A class's score = "
      "the sum of number x weight + bias.\n"
      "3. Softmax turns the 10 scores into probabilities: e to the power of each score, divided by the sum of them all.\n"
      "4. Learning: the training pictures are shuffled and taken in small groups (Batch size). For each group the model "
      "sees how far its probabilities are from the right answer (1 for the right class, 0 for the others) and moves every "
      "weight a small step (Learning rate) the way that makes the mistake smaller; a small penalty (L2) keeps the weights "
      "from growing large. One pass through all the pictures is an epoch, repeated Epochs times.\n"
      "5. At the end the scaling of step 1 is built into the weights. The answer is the class with the highest "
      "probability.",
      "1. Підготовка: кожне число зводять до спільного масштабу (віднімають його середнє по навчальних картинках і "
      "ділять на розкид), щоб жодне число не важило більше лише тому, що воно велике.\n"
      "2. Модель має по вазі на кожне число для кожного класу і по зсуву на клас, усі спочатку нулі. Бал класу = сума "
      "«число x вага» + зсув.\n"
      "3. Softmax перетворює 10 балів на ймовірності: e в степені кожного бала, поділене на суму всіх.\n"
      "4. Навчання: навчальні картинки перемішують і беруть невеликими групами (Batch size). Для кожної групи модель "
      "дивиться, наскільки її ймовірності далекі від правильної відповіді (1 для правильного класу, 0 для решти), і "
      "зсуває кожну вагу на малий крок (Learning rate) у той бік, де помилка менша; невеликий штраф (L2) не дає вагам "
      "рости. Один прохід усіма картинками - епоха, повторюється Epochs разів.\n"
      "5. Наприкінці масштаб із кроку 1 вбудовують у ваги. Відповідь - клас із найбільшою ймовірністю."},
     {"Small, quick to answer, gives probabilities, and its weights can be drawn as pictures to see "
      "what it learned.",
      "Мала, швидко відповідає, дає ймовірності, а її ваги можна намалювати й побачити, що вона "
      "вивчила."},
     {"It can only add up evidence, so cases where a combination of features matters are beyond it "
      "(the border between classes is a straight line).",
      "Вміє лише «додавати докази», тож випадки, де важливе поєднання ознак, їй недоступні (межа "
      "між класами - пряма)."},
     kSoftmaxParameters},
    {ClassifierKind::kMlp,
     {"Multilayer perceptron: a neural network of a few layers of neurons; the hidden layers build new features, the last "
      "one gives the probabilities.",
      "Багатошаровий перцептрон: нейронна мережа з кількох шарів нейронів; приховані шари будують нові ознаки, останній "
      "дає ймовірності."},
     {"1. A neuron takes all the numbers of the layer before, multiplies each by its own weight, adds them up with its "
      "bias and passes the result through a switch (ReLU: a negative result becomes 0; or tanh). The first hidden layer (64 "
      "neurons by default) takes the picture's numbers; the last layer has one neuron per class, and softmax turns their "
      "results into probabilities.\n"
      "2. The weights start small and random, the biases at zero. Not all zero: then every neuron would learn the same.\n"
      "3. Learning: the pictures are shuffled and taken in small groups. Forward: the network gives probabilities. The "
      "mistake at the output is probability minus right answer. Backward: the mistake is passed back layer by layer, and "
      "every weight works out how much it was to blame (its gradient). Every weight moves a small step against it "
      "(Learning rate), with a small L2 penalty. Repeated for Epochs passes.\n"
      "4. The answer is the class with the highest probability.",
      "1. Нейрон бере всі числа попереднього шару, множить кожне на свою вагу, додає разом зі зсувом і пропускає "
      "результат крізь «вимикач» (ReLU: від'ємне стає 0; або tanh). Перший прихований шар (типово 64 нейрони) бере "
      "числа картинки; останній шар має по нейрону на клас, і softmax перетворює їхні результати на ймовірності.\n"
      "2. Ваги на початку малі й випадкові, зсуви - нулі. Не всі нулі: інакше всі нейрони вчилися б однакового.\n"
      "3. Навчання: картинки перемішують і беруть невеликими групами. Вперед: мережа дає ймовірності. Помилка на "
      "виході = ймовірність мінус правильна відповідь. Назад: помилку передають шар за шаром, і кожна вага дізнається, "
      "наскільки вона винна (її градієнт). Кожна вага робить малий крок проти нього (Learning rate), з невеликим "
      "штрафом L2. Повторюється Epochs проходів.\n"
      "4. Відповідь - клас із найбільшою ймовірністю."},
     {"Can learn complex rules, not just add up evidence; with HOG it is the strongest of the "
      "classical models here.",
      "Вміє складні правила, а не лише «додавання доказів»; з HOG - найсильніша з класичних "
      "моделей тут."},
     {"Several settings that affect each other, longer training, and it does not know that "
      "neighbouring pixels belong together.",
      "Кілька налаштувань, що впливають одне на одне, довше навчання, і вона не знає, що сусідні "
      "пікселі пов'язані."},
     kMlpParameters},
    {ClassifierKind::kSvm,
     {"Linear SVM: scores every class as a sum of number x weight, like softmax, but learns to make the right class win "
      "with room to spare.",
      "Лінійний SVM: рахує бал кожного класу як суму «число x вага», як softmax, але вчиться, щоб правильний клас "
      "перемагав із запасом."},
     {"1. The same preparation (common scale) and the same scores as softmax: for every class, the sum of number x weight "
      "plus a bias; the weights start at zero.\n"
      "2. The aim is different: for every training picture the right class's score should beat every other class's score "
      "by at least 1 (the margin).\n"
      "3. Learning: the pictures in small groups, many passes (300 by default). Whenever a wrong class comes closer than 1 "
      "to the right one, its weights are pushed down and the right class's pushed up, by that picture's numbers. A penalty "
      "that shrinks all weights a little each step (stronger for smaller C) keeps the border simple.\n"
      "4. The answer is the class with the highest score. There are no probabilities.",
      "1. Та сама підготовка (спільний масштаб) і ті самі бали, що в softmax: для кожного класу сума «число x вага» плюс "
      "зсув; ваги спочатку нулі.\n"
      "2. Мета інша: для кожної навчальної картинки бал правильного класу має перевищувати бал кожного іншого класу "
      "щонайменше на 1 (запас).\n"
      "3. Навчання: картинки невеликими групами, багато проходів (типово 300). Щоразу, коли неправильний клас підходить "
      "до правильного ближче ніж на 1, його ваги трохи зменшують, а ваги правильного - збільшують, на числа цієї "
      "картинки. Штраф, що на кожному кроці трохи зменшує всі ваги (сильніший при меншому C), тримає межу простою.\n"
      "4. Відповідь - клас із найбільшим балом. Ймовірностей немає."},
     {"Small and quick to answer; the room to spare makes it robust when there are very many "
      "numbers.",
      "Мала й швидка у відповіді; запас робить її стійкою, коли чисел дуже багато."},
     {"The same limits as softmax (a straight border), and it learns slowly: hundreds of passes.",
      "Ті самі обмеження, що в softmax (пряма межа), і вчиться повільно: сотні переглядів."},
     kSvmParameters},
    {ClassifierKind::kDecisionTree,
     {"Decision tree: a chain of yes/no questions about single numbers of the picture that ends in an answer.",
      "Дерево рішень: ланцюжок запитань «так чи ні» про окремі числа картинки, що закінчується відповіддю."},
     {"1. Learning starts with all the training pictures in one group.\n"
      "2. For the group, the tree tries every number and every threshold between the values that occur, and asks: if I "
      "split the group into \"not more than the threshold\" and \"more\", how mixed are the classes in the two parts? "
      "(Gini: 1 minus the sum of the squared class shares; entropy is a similar measure.) It keeps the question after which "
      "the parts are least mixed.\n"
      "3. The same is repeated for each part, and so on, until a group holds one class only, the depth limit (Max depth) is "
      "reached, or a part would be smaller than Min samples in leaf. Such a final group is a leaf, and it remembers the "
      "share of each class in it.\n"
      "4. To answer, the picture goes down from the top answering the questions until it reaches a leaf; the class with "
      "the largest share there is the answer.",
      "1. Навчання починається з усіх навчальних картинок в одній групі.\n"
      "2. Для групи дерево перебирає кожне число і кожен поріг між значеннями, що трапляються, і питає: якщо поділити "
      "групу на «не більше за поріг» і «більше», наскільки перемішані класи в двох частинах? (Джині: 1 мінус сума "
      "квадратів часток класів; ентропія - схожа міра.) Лишає запитання, після якого частини найменш перемішані.\n"
      "3. Те саме повторюють для кожної частини і так далі, поки в групі не лишиться один клас, не буде досягнуто "
      "найбільшої глибини (Max depth) або частина не стала б меншою за Min samples in leaf. Така кінцева група - "
      "листок, і він пам'ятає частку кожного класу в ньому.\n"
      "4. Щоб відповісти, картинка йде згори вниз, відповідаючи на запитання, до листка; клас із найбільшою часткою "
      "там - відповідь."},
     {"Its decision can be read and explained to a person; it answers instantly.",
      "Його рішення можна прочитати й пояснити людині; відповідає миттєво."},
     {"Memorises the training pictures easily, and looking at a picture one pixel at a time is a "
      "weak way to see it, so on raw pixels accuracy is modest.",
      "Легко зазубрює навчальні картинки, а дивитися на картинку по одному пікселю - слабкий "
      "спосіб, тож на сирих пікселях точність невисока."},
     kTreeParameters},
    {ClassifierKind::kRandomForest,
     {"Random forest: many decision trees, each grown on its own random selection of pictures; the forest averages what "
      "they say.",
      "Випадковий ліс: багато дерев рішень, кожне вирощене на своїй випадковій вибірці картинок; ліс усереднює те, що "
      "вони кажуть."},
     {"1. Learning: for each of the trees (Trees, 25 by default), a random selection of the training pictures is drawn, as "
      "many as there are, with repeats: some pictures get in twice, some not at all.\n"
      "2. On each selection one decision tree is grown, as in Decision tree, but at every question it may choose only from "
      "a random part of the numbers (Features per split; by default the square root of their count, 18 of 324 for HOG). So "
      "the trees come out different and make different mistakes.\n"
      "3. To answer, every tree takes the picture down to its leaf and gives the class shares of that leaf.\n"
      "4. The forest averages these shares over all the trees; the class with the largest average is the answer.",
      "1. Навчання: для кожного з дерев (Trees, типово 25) випадково вибирають навчальні картинки - стільки, скільки їх "
      "є, з повтореннями: деякі потрапляють двічі, деякі зовсім ні.\n"
      "2. На кожній вибірці вирощують одне дерево рішень, як у Decision tree, але на кожному запитанні воно може вибирати "
      "лише з випадкової частини чисел (Features per split; типово корінь з їхньої кількості - 18 із 324 для HOG). Тому "
      "дерева виходять різними й помиляються по-різному.\n"
      "3. Щоб відповісти, кожне дерево проводить картинку до свого листка й дає частки класів у ньому.\n"
      "4. Ліс усереднює ці частки по всіх деревах; клас із найбільшим середнім - відповідь."},
     {"Much more accurate and steadier than one tree; adding trees does not hurt; works well "
      "without tuning.",
      "Набагато точніший і стабільніший за одне дерево; більше дерев не шкодить; добре працює без "
      "налаштувань."},
     {"Larger and slower than one tree, and its decision is hard to read.",
      "Більший і повільніший за одне дерево, і прочитати його рішення вже важко."},
     kForestParameters},
    {ClassifierKind::kCnn,
     {"Convolutional neural network: small filters slide over the picture and learn by themselves what to look for, from "
      "strokes up to parts of shapes. It always works on raw pixels.",
      "Згорткова нейронна мережа: маленькі фільтри ковзають по картинці й самі вчаться, що шукати, - від рисочок до "
      "частин фігур. Завжди працює на сирих пікселях."},
     {"1. The input is the picture itself, its pixels laid out as a square.\n"
      "2. Layer 1: filters (F1, 16 by default), each a square of weights (Kernel, 3x3 by default). A filter is placed at every dot of the picture: the 9 dots "
      "under it are multiplied by its 9 weights and added up with a bias, and a negative result becomes 0 (ReLU). That gives "
      "a map of where the filter's pattern occurs; each filter gives one map.\n"
      "3. Pooling: every map is cut into 2x2 squares, and only the largest of each 4 numbers is kept. The maps become half "
      "as wide and high.\n"
      "4. Layer 2: filters (F2, 32 by default), each looking at all the maps of layer 1 at once (a 3x3 window on each), then pooling again. For a 32x32 "
      "picture this leaves 32 maps of 8x8 = 2048 numbers.\n"
      "5. These go into ordinary neurons (Hidden, 128 by default; as in an MLP), then one neuron per class, and softmax gives the "
      "probabilities.\n"
      "6. Learning as in the MLP: the weights start small and random, the mistake is passed back through all the layers, "
      "filters included, and every weight takes a small step. With momentum each step also carries 0.9 of the previous one, "
      "like a ball rolling downhill. By default 15 passes in groups of 16 pictures.",
      "1. На вході - сама картинка, її пікселі, розкладені квадратом.\n"
      "2. Шар 1: фільтри (F1, типово 16), кожен - квадрат із ваг (Kernel, типово 3x3). Фільтр прикладають у кожній крапці картинки: 9 крапок під "
      "ним множать на його 9 ваг і додають разом зі зсувом, від'ємний результат стає 0 (ReLU). Виходить карта того, де "
      "трапляється візерунок фільтра; кожен фільтр дає одну карту.\n"
      "3. Зменшення: кожну карту ріжуть на квадрати 2x2 і лишають лише найбільше з кожних 4 чисел. Карти стають удвічі "
      "вужчими й нижчими.\n"
      "4. Шар 2: фільтри (F2, типово 32), кожен дивиться одразу на всі карти шару 1 (вікно 3x3 на кожній), потім знову зменшення. Для "
      "картинки 32x32 лишається 32 карти по 8x8 = 2048 чисел.\n"
      "5. Вони йдуть у звичайні нейрони (Hidden, типово 128; як у MLP), далі по нейрону на клас, і softmax дає ймовірності.\n"
      "6. Навчання як у MLP: ваги на початку малі й випадкові, помилку передають назад крізь усі шари, разом із "
      "фільтрами, і кожна вага робить малий крок. З інерцією (момент) кожен крок несе ще 0.9 попереднього, як м'яч, що "
      "котиться з гори. Типово 15 проходів групами по 16 картинок."},
     {"The most accurate model here, on both MNIST and CIFAR-10, with no hand-made features at all; "
      "small for its accuracy.",
      "Найточніша модель тут і на MNIST, і на CIFAR-10, без жодних ручних ознак; невелика як на "
      "свою точність."},
     {"Takes far longer to train than all the others, is sensitive to the learning rate and needs "
      "many pictures.",
      "Вчиться значно довше за всі інші, чутлива до кроку навчання й потребує багато картинок."},
     kCnnParameters},
};

const FeatureInfo kFeatures[] = {
    {FeatureKind::kRawPixels,
     {"Raw pixels: the picture itself, written down as numbers. Nothing is learned and nothing is thrown away.\n"
      "1. The picture is brought to the chosen size (32x32 by default) and, if Greyscale is on, made grey.\n"
      "2. Every dot is written down as its brightness divided by 255: 0 is black, 1 is white. A grey picture gives one "
      "number per dot, 32x32 = 1024; a colour one three (red, green, blue), 3072.\n"
      "3. The numbers go row by row, left to right, top to bottom. The classifier compares them place by place.",
      "Сирі пікселі: сама картинка, записана числами. Нічого не вчиться і нічого не викидається.\n"
      "1. Картинку зводять до обраного розміру (типово 32x32) і, якщо ввімкнено Greyscale, роблять сірою.\n"
      "2. Кожну крапку записують як її яскравість, поділену на 255: 0 - чорна, 1 - біла. Сіра картинка дає одне число "
      "на крапку, 32x32 = 1024; кольорова - три (червоний, зелений, синій), 3072.\n"
      "3. Числа йдуть рядок за рядком, зліва направо, згори вниз. Класифікатор порівнює їх місце в місце."},
     {"Keeps everything, even what does not matter: moving a digit two pixels to the side changes "
      "almost every number. The only thing a CNN takes; classical models usually do better on HOG.",
      "Зберігає все, навіть неважливе: зсув цифри на два пікселі вбік змінює майже всі числа. "
      "Єдине, що бере CNN; класичні моделі на HOG зазвичай працюють краще."}},
    {FeatureKind::kHog,
     {"HOG (histogram of oriented gradients) describes a picture by its edges: which way they run and where. "
      "Nothing is learned; the same steps are done for every picture.\n"
      "1. Edges. At every dot the program compares the neighbour on the right with the one on the left, and "
      "the one below with the one above. Where they differ a lot, there is an edge (light turns to dark), and "
      "from the two differences it knows the edge's direction and strength. Inside the stroke and on the "
      "background nothing changes, so only the outline of the stroke is left.\n"
      "2. Squares. The picture (32x32 dots) is cut into squares of 8x8 dots: 4 in a row, 16 in all. An edge "
      "can run 9 ways, from upright through slanting to flat. For every square the program adds up how much "
      "edge of each of the 9 directions it has: 9 numbers per square.\n"
      "3. Evening out. The same shape can come out bright or pale (a digit in marker or in pencil, a photo in sun "
      "or in shade); the pale one has "
      "weaker edges and smaller numbers. So the squares are taken in groups of 2x2 (a group, then one square "
      "further on, so groups overlap: 9 groups), and every number is divided by the total strength of its "
      "group. After that a pale and a bright picture of the same shape give the same numbers.\n"
      "4. The result: 9 groups x 4 squares x 9 directions = 324 numbers. The classifier compares these "
      "instead of the pixels.",
      "HOG (гістограма орієнтованих градієнтів) описує картинку через її краї: куди вони йдуть і де. Нічого "
      "не вчиться - для кожної картинки виконуються ті самі кроки.\n"
      "1. Краї. У кожній крапці програма порівнює сусіда праворуч із лівим і нижнього з верхнім. Де вони "
      "сильно різняться - там край (світле переходить у темне), і з цих двох різниць видно напрямок і силу "
      "краю. Усередині риски й на тлі нічого не змінюється, тож лишається тільки обвідка риски.\n"
      "2. Квадрати. Картинку (32x32 крапки) ріжуть на квадрати по 8x8 крапок: 4 в ряд, усього 16. Край може "
      "йти 9 способами - від вертикального через похилі до горизонтального. Для кожного квадрата програма "
      "підсумовує, скільки в ньому краю кожного з 9 напрямків: 9 чисел на квадрат.\n"
      "3. Вирівнювання. Та сама форма буває яскравою або блідою (цифра маркером чи олівцем, фото на сонці чи "
      "в тіні); у блідої краї "
      "слабші, і числа менші. Тому квадрати беруть групами 2x2 (група, потім на один квадрат далі - групи "
      "накладаються, усього 9 груп), і кожне число ділять на загальну силу його групи. Після цього бліда й "
      "яскрава картинка однакової форми дають однакові числа.\n"
      "4. Результат: 9 груп x 4 квадрати x 9 напрямків = 324 числа. Класифікатор порівнює їх замість пікселів."},
     {"Describes the shape and not the brightness or colour, and does not mind small shifts (an edge moved "
      "a dot or two stays in the same square). The best hand-made representation here for digits and objects: "
      "on MNIST k-NN reaches about 95%.",
      "Описує форму, а не яскравість чи колір, і не боїться невеликих зсувів (край, зсунутий на крапку-дві, "
      "лишається в тому самому квадраті). Найкраще ручне подання тут для цифр і предметів: на MNIST k-NN дає "
      "близько 95%."}},
    {FeatureKind::kColorHistogram,
     {"Colour histogram: counts how many dots of each brightness the picture has, forgetting where they are. Nothing is learned.\n"
      "1. Brightness from 0 to 255 is cut into 32 steps of 8 values each (0-7, 8-15, ...).\n"
      "2. Every dot is put on the step its brightness falls on; a colour picture is counted separately for red, green and "
      "blue.\n"
      "3. Every count is divided by the number of dots, so it becomes a share: 0.3 means 30% of the dots. A grey picture "
      "gives 32 numbers, a colour one 96, and they always add up to 1 per colour.\n"
      "4. The classifier compares these shares. Where a dot was in the picture plays no part at all.",
      "Гістограма кольорів: рахує, скільки на картинці крапок кожної яскравості, забуваючи, де вони. Нічого не вчиться.\n"
      "1. Яскравість від 0 до 255 ділять на 32 сходинки по 8 значень (0-7, 8-15, ...).\n"
      "2. Кожну крапку кладуть на сходинку, на яку припадає її яскравість; кольорову картинку рахують окремо для "
      "червоного, зеленого і синього.\n"
      "3. Кожну кількість ділять на кількість крапок, і вона стає часткою: 0.3 - це 30% крапок. Сіра картинка дає 32 "
      "числа, кольорова - 96, і для кожного кольору вони разом дають 1.\n"
      "4. Класифікатор порівнює ці частки. Де крапка була на картинці - не має жодного значення."},
     {"Very short and indifferent to position and turning, but it loses the shape completely: "
      "useful only when classes differ by colour, useless on grey digits.",
      "Дуже коротка й байдужа до положення та повороту, але повністю втрачає форму: корисна лише "
      "тоді, коли класи різняться кольором, і марна на сірих цифрах."}},
    {FeatureKind::kPca,
     {"PCA (principal components) squeezes a picture into 32 numbers. It works in two stages.\n"
      "1. Once, in training. The program takes the training pictures of all classes together (it does not look at "
      "which digit is which) and finds: the average picture, all of them laid on top of one another; and 32 "
      "patterns, the typical ways the pictures differ from that average. Pattern 1 is the biggest difference "
      "(for example ink around a ring, as in 0, against ink down the middle, as in 1), pattern 2 the next biggest, "
      "and so on. A pattern is a picture of the same size with a plus or a minus at every dot.\n"
      "2. For every picture. The average is subtracted from it, so only what is unusual about this digit is left. "
      "Then each pattern is laid over it like a stencil: ink on a plus adds to the score, ink on a minus takes "
      "away, and the total is one number. 32 patterns give 32 numbers; the 1024 brightnesses are replaced by "
      "these 32 scores.\n"
      "PCA itself compares nothing: every picture gets the same 32 questions. Comparing is the classifier's work, "
      "and it compares these 32 numbers instead of the pixels.",
      "PCA (головні компоненти) стискає картинку до 32 чисел. Працює у два етапи.\n"
      "1. Один раз, під час навчання. Програма бере навчальні картинки всіх класів разом (на те, яка де цифра, не "
      "дивиться) і знаходить: середню картинку - усі накладені одна на одну; і 32 шаблони - типові способи, якими "
      "картинки відрізняються від цієї середньої. Шаблон 1 - найбільша відмінність (наприклад, чорнило по колу, як "
      "у 0, проти чорнила посередині, як у 1), шаблон 2 - наступна за величиною, і так далі. Шаблон - це картинка "
      "того самого розміру, де в кожній крапці стоїть плюс або мінус.\n"
      "2. Для кожної картинки. Від неї віднімають середню, тож лишається тільки те, чим ця цифра незвичайна. Потім "
      "кожен шаблон накладають на неї як трафарет: чорнило на плюсі додає до суми, на мінусі - віднімає, і сума - "
      "одне число. 32 шаблони дають 32 числа; 1024 яскравості замінюються цими 32 сумами.\n"
      "Сам PCA нічого не порівнює: кожна картинка отримує ті самі 32 запитання. Порівнює вже класифікатор, і "
      "порівнює він ці 32 числа замість пікселів."},
     {"Any model on 32 numbers instead of 1024 becomes small and fast. Fine details are lost: built back from the "
      "32 numbers, the picture is blurred, so accuracy can be a little lower (on MNIST k-NN still reaches about "
      "95%). The average and the patterns are learned from the training pictures only.",
      "Будь-яка модель на 32 числах замість 1024 стає малою й швидкою. Дрібні деталі втрачаються: складена назад "
      "із 32 чисел картинка розмита, тож точність може бути трохи нижчою (на MNIST k-NN усе одно дає близько 95%). "
      "Середня й шаблони вивчаються лише на навчальних картинках."}},
};

}

const ClassifierInfo& Describe(ClassifierKind kind) {
    for (const ClassifierInfo& info : kClassifiers) {
        if (info.kind == kind) {
            return info;
        }
    }
    return kClassifiers[0];
}

const FeatureInfo& Describe(FeatureKind kind) {
    for (const FeatureInfo& info : kFeatures) {
        if (info.kind == kind) {
            return info;
        }
    }
    return kFeatures[0];
}

std::span<const ParameterInfo> RunParameters() {
    return kRunParameters;
}

const ParameterInfo* FindParameter(const std::string& id) {
    for (const ClassifierInfo& info : kClassifiers) {
        for (const ParameterInfo& parameter : info.parameters) {
            if (id == parameter.id) {
                return &parameter;
            }
        }
    }
    for (const ParameterInfo& parameter : kRunParameters) {
        if (id == parameter.id) {
            return &parameter;
        }
    }
    return nullptr;
}

std::string ReferenceText(ClassifierKind classifier, FeatureKind features, Language language) {
    const ClassifierInfo& model = Describe(classifier);
    const FeatureInfo& representation = Describe(features);

    std::ostringstream out;
    out << ClassifierKindName(classifier) << ": " << model.idea.Get(language) << ' '
        << model.training.Get(language) << "\n  Strengths: " << model.strengths.Get(language)
        << "\n  Weaknesses: " << model.weaknesses.Get(language) << '\n';
    for (const ParameterInfo& parameter : model.parameters) {
        out << "  Parameter \"" << parameter.label << "\": " << parameter.meaning.Get(language)
            << ' ' << parameter.effect.Get(language) << '\n';
    }
    out << FeatureKindName(features) << ": " << representation.idea.Get(language) << ' '
        << representation.when.Get(language) << '\n';
    return out.str();
}

}
