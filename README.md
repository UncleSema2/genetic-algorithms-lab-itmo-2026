# Лабораторная работа № 1. Эволюционные алгоритмы для CVRP

[Итоговый отчёт](experiments/report.pdf) · [Реализации алгоритмов](CVRP/cvrp_solver.py) · [Задание](report/Assignment_26_27.tex)

В активированном окружении Python выполните из корня репозитория следующие команды,
чтобы собрать PDF с таблицами и графиками по [итогам запусков](experiments/results.jsonl.gz). Нужны
`latexmk`, BibTeX, русский Babel, шрифты T2A и пакеты `booktabs`, `geometry`, `placeins`.

```bash
python -m pip install .
python -m experiments.report --output report.pdf
```

Чтобы повторить сами вычисления (Python 3.12.14, расширение C++, 10 экземпляров,
20 повторов и 11 методов), выполните

```bash
python -m experiments.run --workers 10 --output repeat.jsonl.gz
python -m experiments.report --input repeat.jsonl.gz --output repeat.pdf
```

В CVRP нужно найти короткие маршруты доставки с учётом спроса клиентов и вместимости автомобиля. Каждый клиент обслуживается один раз, а каждый маршрут начинается и заканчивается в депо.

<p align="center">
  <img src="report/graph-example.png" alt="Пример маршрутов доставки с возвращением в депо" width="460">
  <br>
  <em>Пример маршрутов доставки с возвращением в депо.</em>
</p>

## Установка и первый запуск

Распакуйте ZIP и откройте терминал в папке с `pyproject.toml`. Нужен Python 3.10 или новее. Для ускорения экспериментов используйте компилятор с поддержкой C++17, например GCC, Clang или MSVC.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[notebook]"
.\.venv\Scripts\python.exe -m CVRP --list-instances
.\.venv\Scripts\python.exe -m CVRP --instance X-n101-k25 --seed 2026 --plot baseline.png
.\.venv\Scripts\python.exe -m CVRP --solver greedy-ea --instance X-n101-k25 --seed 2026
.\.venv\Scripts\python.exe -m notebook examples/baseline.ipynb
```

**Linux и macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[notebook]"
.venv/bin/python -m CVRP --list-instances
.venv/bin/python -m CVRP --instance X-n101-k25 --seed 2026 --plot baseline.png
.venv/bin/python -m CVRP --solver greedy-ea --instance X-n101-k25 --seed 2026
.venv/bin/python -m notebook examples/baseline.ipynb
```

Первый запуск решателя использует `OnePlusOneEA`, прототип для black-box. Аргумент `--solver greedy-ea` выбирает `GreedyInitializedEA`, прототип для gray-box. В выводе команды есть бюджет, число оценок, итоговая метрика, лучшая перестановка и время. В `--instance` можно указать имя из списка или путь к XML.

**Запуск с реализацией на Python**

Для установки без компилятора C++ или после ошибки сборки расширения используйте команду для вашей системы.

```powershell
$env:CVRP_SKIP_CPP = "1"
.\.venv\Scripts\python.exe -m pip install -e ".[notebook]"
Remove-Item Env:CVRP_SKIP_CPP
.\.venv\Scripts\python.exe -m CVRP --instance X-n101-k25 --seed 2026 --backend python
```

```bash
CVRP_SKIP_CPP=1 .venv/bin/python -m pip install -e ".[notebook]"
.venv/bin/python -m CVRP --instance X-n101-k25 --seed 2026 --backend python
```

В CLI добавляйте `--backend python` к каждому запуску решателя, а в коде передавайте `backend="python"` в его конструктор. Обе реализации вычисляют одну и ту же функцию приспособленности. Для больших серий C++ заметно быстрее.

Ноутбук из ZIP сам выбирает C++ при наличии расширения и Python в остальных случаях. Для первого знакомства выполните все ячейки с настройками по умолчанию. Чтобы запустить статистический пример, установите `run_statistical_comparison = True` в первой ячейке с кодом и выполните ячейки заново. Этот пример проводит по 20 запусков двух прототипов на экземпляре с 501 клиентом и занимает значительно больше времени, особенно с Python.

Если вы открыли исходный ноутбук из рабочей папки лабораторной, без C++ задайте `backend = "python"` в первой ячейке с кодом. Для быстрого запуска пропустите ячейку со статистическим сравнением.

## Как использовать код для заданий

- Команда `python -m CVRP --solver student --instance X-n101-k25` запускает реализацию gray-box из лабораторной.
- Передавайте все перестановки в `objective.evaluate(permutation)`. Каждая оценка расходует единицу бюджета, включая начальные решения, повторы, рестарты и локальный поиск. Решение содержит только индексы клиентов от `0` до `instance.n - 1`. Функция приспособленности оптимально разбивает заданный порядок на допустимые маршруты и возвращает их суммарную длину. Число маршрутов сверху не ограничено.
- В black-box используйте число клиентов, перестановки и значения приспособленности, полученные при оценке. Для QD после оценки перестановки можно получить поведенческий признак `len(instance.routes(permutation))` без дополнительного расхода бюджета. В поиске QD используйте из разбиения только число маршрутов. В gray-box дополнительно доступны данные экземпляра, например `instance.dist`, `instance.depot_dist`, `instance.node_q` и `instance.capacity`.
- Сравнивайте результаты с обоими прототипами из `CVRP/baseline.py`. Сохраняйте их исходный код. `GreedyNearestNeighbor` даёт дополнительный ориентир по качеству жадной перестановки. Сравнивайте алгоритмы по `Q_B`, лучшей стоимости за запуск. Меньшее значение лучше. Для независимых повторов задавайте разные `seed`.
- Случайно выберите тестовые экземпляры разных размеров до итогового сравнения и держите их отдельно от экземпляров для настройки. Сохраните список экземпляров, значения `seed`, параметры, результаты и команды, по которым можно воспроизвести таблицы и графики.

## Содержимое архива

| Файл | Что внутри | Когда понадобится |
| --- | --- | --- |
| [`README.md`](README.md) | Инструкции к комплекту. | Начните с этого файла. |
| [`pyproject.toml`](pyproject.toml) | Метаданные пакета и зависимости. | Команда установки читает этот файл. Дополнение `notebook` добавляет Jupyter и SciPy. |
| [`setup.py`](setup.py) | Настройки сборки расширения C++. | Используется автоматически при установке. |
| [`CVRP/__init__.py`](CVRP/__init__.py) | Публичные импорты библиотеки. | Импортируйте функции и классы через `from CVRP import ...`. |
| [`CVRP/__main__.py`](CVRP/__main__.py) | Командный интерфейс для запуска, списка экземпляров и графика. | Запускайте `python -m CVRP` для проверки окружения и отдельных запусков. |
| [`CVRP/problem.py`](CVRP/problem.py) | Чтение XML, свойства экземпляра, функция приспособленности и восстановление маршрутов. | Загружайте данные через `load_instance`, получайте число маршрутов для QD и данные экземпляра для gray-box. |
| [`CVRP/optimization.py`](CVRP/optimization.py) | Базовый решатель, учёт бюджета, история оценок и результат запуска. | Реализуйте алгоритмы через интерфейс `Optimizer` и `BudgetedObjective`. |
| [`CVRP/baseline.py`](CVRP/baseline.py) | Прототипы `OnePlusOneEA` и `GreedyInitializedEA`. | Запускайте оба для сравнения с вашими алгоритмами. |
| [`CVRP/greedy.py`](CVRP/greedy.py) | Ближайший допустимый сосед и жадный решатель. | Используется в gray-box-прототипе. Отдельный жадный запуск даёт дополнительный ориентир. |
| [`CVRP/cvrp_solver.py`](CVRP/cvrp_solver.py) | Решатель `CVRPSolver`. | Запуск gray-box из CLI. |
| [`CVRP/evaluation.py`](CVRP/evaluation.py) | Функция `evaluate_optimizer` и итоговый результат оценки. | Запускайте решатели и получайте их метрики единообразно. |
| [`CVRP/metrics.py`](CVRP/metrics.py) | Расчёт `Q_B` и кривая лучшей стоимости. | Считайте итоговое качество и стройте графики по истории оценок. |
| [`CVRP/cpp/cvrp.cpp`](CVRP/cpp/cvrp.cpp) | Ускоренная реализация функции приспособленности. | Компилируется при установке для больших серий запусков. |
| [`CVRP/dataset/paper.pdf`](CVRP/dataset/paper.pdf) | Препринт Uchoa и соавторов о наборе CVRP. | Обратитесь к нему за описанием данных и соглашений об экземплярах. |
| [`examples/baseline.ipynb`](examples/baseline.ipynb) | Запуск прототипов, графики, повторы и статистическое сравнение. | Выполните для первого запуска и используйте как пример для своих экспериментов. |
| [`report/Assignment_26_27.tex`](report/Assignment_26_27.tex) | Редактируемый LaTeX-шаблон с текстом задания. | Используйте как основу отчёта. |
| [`report/bibliography.bib`](report/bibliography.bib) | Библиография шаблона. | Добавляйте сюда цитируемые источники. |
| [`report/llncs.cls`](report/llncs.cls) | Класс документа LaTeX. | Держите рядом с шаблоном для сборки. |
| [`report/splncs04.bst`](report/splncs04.bst) | Стиль BibTeX для списка литературы. | Держите рядом с шаблоном для сборки. |
| [`report/graph-example.png`](report/graph-example.png) | Иллюстрация маршрутов из задания. | Показана в README и используется при сборке отчёта. |

В `CVRP/dataset/` находятся 100 XML-экземпляров с 100–1000 клиентами. Например, `X-n101-k25` содержит 100 клиентов и депо. Суффикс `k25` указывает минимальное число маршрутов по данным экземпляра.

## Отчёт

LaTeX-шаблон удобно собрать в Overleaf. Загрузите пять файлов из папки `report/` в один проект и выберите `Assignment_26_27.tex` главным файлом.

Для локальной сборки используйте дистрибутив LaTeX с `latexmk`, `pdflatex`, BibTeX и поддержкой русского языка (`babel-russian` и шрифты T2A). Запустите сборку из корня распакованной папки.

```text
cd report
latexmk -pdf Assignment_26_27.tex
```

Отчёт можно подготовить в Microsoft Word или в любой другой программе. Во всех случаях соблюдайте требования из задания и сдавайте отчёт в PDF.
