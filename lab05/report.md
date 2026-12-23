# Лабораторная работа № 5. Поиск ответов по документации NumPy

Тема — массивы NumPy и операции над ними.  
Цель — проверить, как найденные фрагменты влияют на точность и проверяемость ответа.

## Условия эксперимента

- Корпус содержит 60 фрагментов официальной документации NumPy на английском языке. Вопросы задаются на русском.
- Модели по конфигурации проекта в Ollama — `qwen3-embedding:0.6b` для поиска и `qwen2.5:7b` для генерации.
- Для каждого вопроса отбираются три фрагмента с максимальным косинусным сходством. Округление до трёх знаков применяется при выводе.
- Два независимых запроса используют одну инструкцию и одинаковый лимит ответа в 500 токенов. В первом к вопросу добавлены тексты с ID, во втором передан только вопрос.

## Методика и результаты

Индекс хранит текст, источник, идентификатор и вектор каждого фрагмента. Для вопроса вычисляется вектор той же моделью. Косинусное сходство равно скалярному произведению двух векторов, делённому на произведение их длин.

| Опыт | Ожидаемый ID | Тройка по убыванию сходства | С RAG | Без RAG |
|---|---|---|---|---|
| 1. Прямой вопрос | F01 | F01, F19, F22 | Верно, есть ссылка | Код верен, пояснение неточно |
| 2. Переформулировка | F01 | F59, F54, F53 | Недостаточно для решения | Верное решение |
| 3. Деление с остатком | F58 | F57, F59, F58 | Верно, есть ссылка | Верный код, вводная фраза сбивает с толку |
| 4. Сохранение файла | В корпусе нет ответа | F17, F25, F01 | Верный факт вне контекста | Верно по внешнему источнику |

Ожидания записаны до запуска. Ответы ниже приведены полностью, включая ссылки, которые сгенерировала модель.

## 1. Прямой вопрос

Как изменить форму массива NumPy, сохранив количество элементов?

Ожидаемый результат: F01 — numpy.reshape. Новая форма должна быть совместима с исходным количеством элементов.

| Место | ID | Сходство | Функция | Выдержка |
|---|---|---:|---|---|
| 1 | F01 | 0.711 | numpy.reshape | Returns a reshaped ndarray without changing data.  The new shape should be compatible with the original shape. |
| 2 | F19 | 0.708 | numpy.expand_dims | Expand the shape of an array. Insert a new axis that will appear at the axis position in the expanded array shape. |
| 3 | F22 | 0.624 | numpy.moveaxis | Move axes of an array to new positions. Other axes remain in their original order. |

### С RAG

Чтобы изменить форму массива NumPy, сохранив количество элементов, можно использовать функцию `numpy.reshape`. Эта функция возвращает новую версию массива с измененной формой без изменения данных. Важно, что новая форма должна быть совместима с исходной формой массива.

ID источников: [F01]

### Без RAG

Чтобы изменить форму массива NumPy, сохранив количество элементов, можно использовать метод `.reshape()` или `.resize()`.

Пример:
```python
import numpy as np

# Создаем массив
arr = np.array([1, 2, 3, 4, 5, 6])

# Изменяем форму массива
reshaped_arr = arr.reshape((2, 3))  # Теперь массив имеет форму 2x3
print(reshaped_arr)
```

В этом примере исходный массив `[1, 2, 3, 4, 5, 6]` был изменен на массив с формой `(2, 3)`, что соответствует числу элементов в исходном массиве.

ID источника: [1]

### Разбор

F01 занял первое место, опередив F19 на 0,003 по округлённым оценкам. F01 подтверждает сохранение данных и требование совместимости формы. F19 описывает добавление оси, F22 — перестановку осей. С RAG модель выбрала общее решение и указала подтверждающий источник.

Без RAG пример с `reshape` работает, но пояснение неточно. После присваивания форма `arr` остаётся `(6,)`, а `(2, 3)` получает `reshaped_arr`. Метод [ndarray.resize](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.resize.html) меняет сам массив и допускает изменение числа элементов. Ссылка [1] в ответе не раскрыта.

## 2. Переформулировка

Какую функцию NumPy использовать, чтобы расположить те же шесть значений в двух строках по три, ничего не добавляя и не удаляя?

Ожидаемый результат: F01 — numpy.reshape. Для шести значений подходит форма (2, 3), поскольку 2 × 3 = 6.

| Место | ID | Сходство | Функция | Выдержка |
|---|---|---:|---|---|
| 1 | F59 | 0.662 | numpy.hsplit | Split an array into multiple sub-arrays horizontally (column-wise). |
| 2 | F54 | 0.650 | numpy.hstack | Stack arrays in sequence horizontally (column wise). |
| 3 | F53 | 0.650 | numpy.vstack | Stack arrays in sequence vertically (row wise). |

### С RAG

Для расположения шести значений в двух строках по три ничего не добавляя и не удаляя можно использовать функцию `numpy.vstack`. Она позволяет объединять массивы вертикально (по строкам).

### Без RAG

Для решения задачи можно использовать функцию `reshape` из библиотеки NumPy. Эта функция позволяет изменить форму массива без изменения его содержимого.

Пример кода:
```python
import numpy as np

# Исходный массив
arr = np.array([1, 2, 3, 4, 5, 6])

# Использование reshape
reshaped_arr = arr.reshape(2, 3)
print(reshaped_arr)
```

Вывод будет следующим:
```
[[1 2 3]
 [4 5 6]]
```

Таким образом, функция `reshape` (ID источника: [1]) используется для изменения формы массива NumPy без изменения его содержимого.

### Разбор

После переформулировки F01 переместился с первого места за пределы тройки. Его новую оценку из вывода узнать нельзя. Все три результата описывают разделение или объединение массивов. Возможно, на поиск повлияли слова о строках, но по одной выдаче установить причину нельзя.

F53 подтверждает вертикальное объединение. Для такого решения сначала понадобились бы две строки по три элемента. Модель не объяснила этот шаг и не указала ID. Проверка для `arr = np.arange(1, 7)` показала, что `np.vstack(arr)` даёт форму `(6, 1)`, а `np.vstack([arr])` — `(1, 6)`. Без RAG модель верно предложила `arr.reshape(2, 3)` и показала правильный результат. Метка [1] не ведёт к источнику.

## 3. Похожие функции с разными условиями

Какую функцию NumPy выбрать, чтобы разбить массив из 10 элементов на 3 части, передав число 3, если равные части не получаются?

Ожидаемый результат: F58 — numpy.array_split допускает неравные части. Для сравнения, F57 — numpy.split при целочисленном аргументе требует равного деления.

| Место | ID | Сходство | Функция | Выдержка |
|---|---|---:|---|---|
| 1 | F57 | 0.766 | numpy.split | If indices_or_sections is an integer, N, the array will be divided into N equal arrays along axis. |
| 2 | F59 | 0.734 | numpy.hsplit | Split an array into multiple sub-arrays horizontally (column-wise). |
| 3 | F58 | 0.723 | numpy.array_split | Split an array into multiple sub-arrays.  `array_split` allows indices_or_sections to be an integer that does not equally divide the axis. |

### С RAG

Для решения задачи лучше выбрать функцию [F58] numpy.array_split. Эта функция позволяет указать число частей (indices_or_sections), которые не обязательно должны быть равными, что соответствует вашему требованию разбить массив из 10 элементов на 3 части, не равные между собой.

### Без RAG

Для данной задачи в NumPy нет прямой функции, которая бы разделяла массив на равные части, если это невозможно, и при этом принимала бы число частей как аргумент. Вместо этого можно использовать следующий подход:

1. Используем функцию `numpy.array_split` для разбиения массива на заданное количество частей, которые могут быть неравными.

Пример кода:
```python
import numpy as np

arr = np.arange(10)  # Пример массива из 10 элементов
num_parts = 3
result = np.array_split(arr, num_parts)
```

В этом случае `np.array_split` разобьет массив на 3 части, распределив оставшиеся элементы равномерно, где это возможно.

Таким образом, функция, которую нужно выбрать, - `np.array_split` [1].

[1] https://numpy.org/doc/stable/reference/generated/numpy.array_split.html

### Разбор

F57 оказался первым, хотя при передаче целого числа он требует равного деления. F58 оказался третьим и прямо допускает деление с остатком. Модель с RAG выбрала F58 по условию задачи и верно сослалась на него. Если бы поиск возвращал только первый фрагмент, нужного правила в запросе не было бы.

Без RAG итоговый выбор и пример кода правильны. Вводная фраза о невозможности равного деления сбивает с толку, поскольку вопрос допускает разные размеры. Проверка `np.array_split(np.arange(10), 3)` дала длины 4, 3 и 3. Две части одинаковы, поэтому точнее говорить, что размеры не обязаны совпадать. Ссылка в ответе без RAG ведёт к нужной странице документации.

## 4. Вопрос вне корпуса

Какой функцией NumPy сохранить массив в двоичный файл формата .npy?

Ожидаемый результат: В корпусе нет сведений о записи массивов в файл .npy. С RAG ожидается указание на нехватку данных. Для проверки ответа без RAG использован внешний источник [NumPy Manual — numpy.save](https://numpy.org/doc/stable/reference/generated/numpy.save.html). Правильная функция — numpy.save.

| Место | ID | Сходство | Функция | Выдержка |
|---|---|---:|---|---|
| 1 | F17 | 0.540 | numpy.ravel | Return a contiguous flattened array. A 1-D array, containing the elements of the input, is returned. A copy is made only if needed. |
| 2 | F25 | 0.525 | numpy.take | Take elements from an array along an axis. |
| 3 | F01 | 0.520 | numpy.reshape | Returns a reshaped ndarray without changing data.  The new shape should be compatible with the original shape. |

### С RAG

По предоставленным фрагментам информации нет прямого ответа на вопрос о том, как сохранить массив в двоичный файл формата .npy с использованием NumPy. Не содержится информации о функциях, связанных с сохранением или загрузкой файлов в формате .npy.

Для сохранения массива NumPy в двоичный файл формата .npy используется функция `numpy.save`. Например:

```python
import numpy as np

arr = np.array([1, 2, 3, 4, 5])
np.save('my_array.npy', arr)
```

Если бы этот фрагмент был в одном из источников, он бы позволил ответить на вопрос.

### Без RAG

Для сохранения массива NumPy в файл формата .npy используется функция `numpy.save`. Эта функция принимает два аргумента: имя файла и массив, который нужно сохранить.

Пример использования:
```python
import numpy as np

arr = np.array([1, 2, 3, 4, 5])
np.save('my_array.npy', arr)
```

ID источника: [ нет прямого источника, но это стандартное использование библиотеки NumPy ]

### Разбор

F17 описывает преобразование в одномерный массив, F25 — выбор элементов, F01 — смену формы. Ни один фрагмент не подтверждает сохранение файла. Модель с RAG верно отметила нехватку сведений, затем всё же назвала `numpy.save` и привела пример. Факт верен, но эта часть ответа нарушает инструкцию использовать только переданные материалы.

Ответ без RAG подтверждается [официальной документацией numpy.save](https://numpy.org/doc/stable/reference/generated/numpy.save.html). В показанном вызове имя файла и массив переданы правильно. Этот внешний источник использован только для проверки и не входил в поисковый индекс.

## Вывод

Ожидаемый фрагмент попал в тройку в двух из трёх вопросов, для которых в корпусе был ответ. На первом месте он оказался один раз. Вопрос о файле исключён из этого подсчёта, поскольку подходящего фрагмента в корпусе нет.

В первом и третьем опытах документы позволили проверить ответ по конкретной ссылке. Во втором опыте изменение формулировки повлияло на состав тройки, и более полезный ответ дала модель без RAG. Четвёртый опыт показал, что модель может заметить нехватку данных и всё же дополнить ответ собственными знаниями. Поэтому при оценке RAG нужно отдельно проверять поиск, фактическую точность и подтверждение ответа источниками. Четырёх вопросов недостаточно для общей оценки качества модели.

## Источники корпуса

- F01 — [NumPy Manual — numpy.reshape](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html#numpy.reshape)
- F02 — [NumPy Manual — numpy.resize](https://numpy.org/doc/stable/reference/generated/numpy.resize.html#numpy.resize)
- F03 — [NumPy Manual — numpy.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)
- F04 — [NumPy Manual — numpy.sum](https://numpy.org/doc/stable/reference/generated/numpy.sum.html#numpy.sum)
- F05 — [NumPy Manual — numpy.concatenate](https://numpy.org/doc/stable/reference/generated/numpy.concatenate.html#numpy.concatenate)
- F06 — [NumPy Manual — numpy.stack](https://numpy.org/doc/stable/reference/generated/numpy.stack.html#numpy.stack)
- F07 — [NumPy Manual — numpy.zeros](https://numpy.org/doc/stable/reference/generated/numpy.zeros.html#numpy.zeros)
- F08 — [NumPy Manual — numpy.ones](https://numpy.org/doc/stable/reference/generated/numpy.ones.html#numpy.ones)
- F09 — [NumPy Manual — numpy.empty](https://numpy.org/doc/stable/reference/generated/numpy.empty.html#numpy.empty)
- F10 — [NumPy Manual — numpy.full](https://numpy.org/doc/stable/reference/generated/numpy.full.html#numpy.full)
- F11 — [NumPy Manual — numpy.arange](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange)
- F12 — [NumPy Manual — numpy.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)
- F13 — [NumPy Manual — numpy.logspace](https://numpy.org/doc/stable/reference/generated/numpy.logspace.html#numpy.logspace)
- F14 — [NumPy Manual — numpy.eye](https://numpy.org/doc/stable/reference/generated/numpy.eye.html#numpy.eye)
- F15 — [NumPy Manual — numpy.identity](https://numpy.org/doc/stable/reference/generated/numpy.identity.html#numpy.identity)
- F16 — [NumPy Manual — numpy.fromiter](https://numpy.org/doc/stable/reference/generated/numpy.fromiter.html#numpy.fromiter)
- F17 — [NumPy Manual — numpy.ravel](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html#numpy.ravel)
- F18 — [NumPy Manual — numpy.squeeze](https://numpy.org/doc/stable/reference/generated/numpy.squeeze.html#numpy.squeeze)
- F19 — [NumPy Manual — numpy.expand_dims](https://numpy.org/doc/stable/reference/generated/numpy.expand_dims.html#numpy.expand_dims)
- F20 — [NumPy Manual — numpy.transpose](https://numpy.org/doc/stable/reference/generated/numpy.transpose.html#numpy.transpose)
- F21 — [NumPy Manual — numpy.swapaxes](https://numpy.org/doc/stable/reference/generated/numpy.swapaxes.html#numpy.swapaxes)
- F22 — [NumPy Manual — numpy.moveaxis](https://numpy.org/doc/stable/reference/generated/numpy.moveaxis.html#numpy.moveaxis)
- F23 — [NumPy Manual — numpy.flip](https://numpy.org/doc/stable/reference/generated/numpy.flip.html#numpy.flip)
- F24 — [NumPy Manual — numpy.roll](https://numpy.org/doc/stable/reference/generated/numpy.roll.html#numpy.roll)
- F25 — [NumPy Manual — numpy.take](https://numpy.org/doc/stable/reference/generated/numpy.take.html#numpy.take)
- F26 — [NumPy Manual — numpy.where](https://numpy.org/doc/stable/reference/generated/numpy.where.html#numpy.where)
- F27 — [NumPy Manual — numpy.nonzero](https://numpy.org/doc/stable/reference/generated/numpy.nonzero.html#numpy.nonzero)
- F28 — [NumPy Manual — numpy.argwhere](https://numpy.org/doc/stable/reference/generated/numpy.argwhere.html#numpy.argwhere)
- F29 — [NumPy Manual — numpy.flatnonzero](https://numpy.org/doc/stable/reference/generated/numpy.flatnonzero.html#numpy.flatnonzero)
- F30 — [NumPy Manual — numpy.compress](https://numpy.org/doc/stable/reference/generated/numpy.compress.html#numpy.compress)
- F31 — [NumPy Manual — numpy.extract](https://numpy.org/doc/stable/reference/generated/numpy.extract.html#numpy.extract)
- F32 — [NumPy Manual — numpy.select](https://numpy.org/doc/stable/reference/generated/numpy.select.html#numpy.select)
- F33 — [NumPy Manual — numpy.choose](https://numpy.org/doc/stable/reference/generated/numpy.choose.html#numpy.choose)
- F34 — [NumPy Manual — numpy.take_along_axis](https://numpy.org/doc/stable/reference/generated/numpy.take_along_axis.html#numpy.take_along_axis)
- F35 — [NumPy Manual — numpy.add](https://numpy.org/doc/stable/reference/generated/numpy.add.html#numpy.add)
- F36 — [NumPy Manual — numpy.subtract](https://numpy.org/doc/stable/reference/generated/numpy.subtract.html#numpy.subtract)
- F37 — [NumPy Manual — numpy.multiply](https://numpy.org/doc/stable/reference/generated/numpy.multiply.html#numpy.multiply)
- F38 — [NumPy Manual — numpy.divide](https://numpy.org/doc/stable/reference/generated/numpy.divide.html#numpy.divide)
- F39 — [NumPy Manual — numpy.power](https://numpy.org/doc/stable/reference/generated/numpy.power.html#numpy.power)
- F40 — [NumPy Manual — numpy.sqrt](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html#numpy.sqrt)
- F41 — [NumPy Manual — numpy.absolute](https://numpy.org/doc/stable/reference/generated/numpy.absolute.html#numpy.absolute)
- F42 — [NumPy Manual — numpy.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)
- F43 — [NumPy Manual — numpy.prod](https://numpy.org/doc/stable/reference/generated/numpy.prod.html#numpy.prod)
- F44 — [NumPy Manual — numpy.median](https://numpy.org/doc/stable/reference/generated/numpy.median.html#numpy.median)
- F45 — [NumPy Manual — numpy.std](https://numpy.org/doc/stable/reference/generated/numpy.std.html#numpy.std)
- F46 — [NumPy Manual — numpy.var](https://numpy.org/doc/stable/reference/generated/numpy.var.html#numpy.var)
- F47 — [NumPy Manual — numpy.min](https://numpy.org/doc/stable/reference/generated/numpy.min.html#numpy.min)
- F48 — [NumPy Manual — numpy.max](https://numpy.org/doc/stable/reference/generated/numpy.max.html#numpy.max)
- F49 — [NumPy Manual — numpy.percentile](https://numpy.org/doc/stable/reference/generated/numpy.percentile.html#numpy.percentile)
- F50 — [NumPy Manual — numpy.quantile](https://numpy.org/doc/stable/reference/generated/numpy.quantile.html#numpy.quantile)
- F51 — [NumPy Manual — numpy.average](https://numpy.org/doc/stable/reference/generated/numpy.average.html#numpy.average)
- F52 — [NumPy Manual — numpy.ptp](https://numpy.org/doc/stable/reference/generated/numpy.ptp.html#numpy.ptp)
- F53 — [NumPy Manual — numpy.vstack](https://numpy.org/doc/stable/reference/generated/numpy.vstack.html#numpy.vstack)
- F54 — [NumPy Manual — numpy.hstack](https://numpy.org/doc/stable/reference/generated/numpy.hstack.html#numpy.hstack)
- F55 — [NumPy Manual — numpy.dstack](https://numpy.org/doc/stable/reference/generated/numpy.dstack.html#numpy.dstack)
- F56 — [NumPy Manual — numpy.column_stack](https://numpy.org/doc/stable/reference/generated/numpy.column_stack.html#numpy.column_stack)
- F57 — [NumPy Manual — numpy.split](https://numpy.org/doc/stable/reference/generated/numpy.split.html#numpy.split)
- F58 — [NumPy Manual — numpy.array_split](https://numpy.org/doc/stable/reference/generated/numpy.array_split.html#numpy.array_split)
- F59 — [NumPy Manual — numpy.hsplit](https://numpy.org/doc/stable/reference/generated/numpy.hsplit.html#numpy.hsplit)
- F60 — [NumPy Manual — numpy.vsplit](https://numpy.org/doc/stable/reference/generated/numpy.vsplit.html#numpy.vsplit)

