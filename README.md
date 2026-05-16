# Генерация текста с RNN и LSTM

Учебный NLP-проект по символьной генерации текста. Я сравнивала две рекуррентные архитектуры: обычную `RNN` и `LSTM`.

Модели обучались на тексте романа Л. Н. Толстого "Анна Каренина". Задача модели: по последовательности символов предсказывать следующий символ, а затем использовать это для генерации текста.

## Что сделано

- разобран FB2-файл с текстом книги;
- текст очищен и приведен к единому виду;
- построен словарь символов;
- текст закодирован в числовую последовательность;
- реализованы две модели на PyTorch: `RNN` и `LSTM`;
- добавлен training loop с gradient clipping;
- сохранены чекпоинты моделей;
- построен график сравнения loss;
- сделан отдельный ноутбук для генерации текста из готовых моделей.

## Результат

Модели обучались на первых 500 000 символах после очистки текста.

| Модель | Финальный loss | Количество параметров |
| --- | ---: | ---: |
| RNN | 1.9491 | 126,536 |
| LSTM | 1.3450 | 422,984 |

LSTM показала меньший loss. Это ожидаемо: в отличие от простой RNN, у LSTM есть отдельное состояние памяти, поэтому она лучше работает с более длинным контекстом.

График обучения:

![Сравнение loss RNN и LSTM](outputs/comparison_loss.png)

## Структура

```text
character-level-rnn-lstm-text-generation/
  README.md
  notebooks/
    train_rnn_lstm_text_generation.ipynb
    demo_generation.ipynb
  docs/
    rnn_lstm_explanation.md
  data/
    tolstoj_lew_nikolaewich-text_0080.fb2
  models/
    rnn_model.pth
    lstm_model.pth
  outputs/
    comparison_loss.png
  requirements.txt
  .gitignore
```

`notebooks/train_rnn_lstm_text_generation.ipynb` обучает обе модели и сохраняет результаты.

`notebooks/demo_generation.ipynb` загружает готовые чекпоинты и генерирует текст по начальной подсказке.

`docs/rnn_lstm_explanation.md` содержит более подробное объяснение, как устроены RNN и LSTM в этой работе.

## Данные и модели

Для локального запуска используются файлы:

```text
data/tolstoj_lew_nikolaewich-text_0080.fb2
models/rnn_model.pth
models/lstm_model.pth
```

Они не добавляются в GitHub. Если запускать проект на другой машине, нужно положить исходный текст и чекпоинты в такие же папки или заново обучить модели.

Ноутбуки уже настроены на такие пути:

- текст: `../data/`;
- модели: `../models/`;
- графики и TensorBoard logs: `../outputs/`.

## Запуск

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

После этого можно открыть ноутбуки из папки `notebooks/`.
