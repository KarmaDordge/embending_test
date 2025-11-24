# Скрипт для создания эмбеддингов чанков

Скрипт `embed_chunks.py` создает эмбеддинги для текстовых чанков с помощью Ollama (модель nomic-embed-text) и сохраняет их в векторную таблицу PostgreSQL с поддержкой pgvector.

## Требования

1. **PostgreSQL** с установленным расширением **pgvector**
   - Установка: https://github.com/pgvector/pgvector
   
2. **Ollama** с установленной моделью `nomic-embed-text`
   ```bash
   ollama pull nomic-embed-text
   ```

3. **Python зависимости**:
   ```bash
   pip install -r requirements.txt
   ```

## Установка pgvector в PostgreSQL

### macOS (через Homebrew):
```bash
brew install pgvector
```

### Linux:
```bash
# Скачайте и установите из https://github.com/pgvector/pgvector
```

После установки подключитесь к PostgreSQL и создайте расширение:
```sql
CREATE EXTENSION vector;
```

## Использование

### Базовое использование:

```bash
python3 embed_chunks.py \
  --chunks-dir ./chunks \
  --db-host localhost \
  --db-name mydb \
  --db-user postgres \
  --db-password your_password
```

### С очисткой существующих данных:

```bash
python3 embed_chunks.py \
  --chunks-dir ./chunks \
  --db-host localhost \
  --db-name mydb \
  --db-user postgres \
  --db-password your_password \
  --clear-existing
```

### С кастомными параметрами:

```bash
python3 embed_chunks.py \
  --chunks-dir ./chunks \
  --db-host localhost \
  --db-port 5432 \
  --db-name mydb \
  --db-user postgres \
  --db-password your_password \
  --table-name my_chunks \
  --model nomic-embed-text \
  --batch-size 5
```

## Параметры

- `--chunks-dir` - Директория с JSON файлами чанков (обязательно)
- `--db-host` - Хост PostgreSQL (по умолчанию: localhost)
- `--db-port` - Порт PostgreSQL (по умолчанию: 5432)
- `--db-name` - Имя базы данных (обязательно)
- `--db-user` - Пользователь PostgreSQL (обязательно)
- `--db-password` - Пароль PostgreSQL (обязательно)
- `--table-name` - Имя таблицы (по умолчанию: chunk_embeddings)
- `--model` - Модель Ollama для эмбеддингов (по умолчанию: nomic-embed-text)
- `--batch-size` - Размер батча для обработки (по умолчанию: 10)
- `--clear-existing` - Очистить существующие данные перед добавлением

## Структура таблицы

Таблица создается автоматически со следующей структурой:

```sql
CREATE TABLE chunk_embeddings (
    id SERIAL PRIMARY KEY,
    text TEXT NOT NULL,
    embedding vector(768),  -- nomic-embed-text создает векторы размерности 768
    tokens INTEGER,
    source_file VARCHAR(255),
    chunk_index INTEGER,
    metadata JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

## Поиск похожих чанков

После создания эмбеддингов можно искать похожие чанки с помощью векторного поиска:

```sql
-- Поиск похожих чанков по тексту запроса
-- Сначала создаем эмбеддинг для запроса (нужно сделать это в приложении)
-- Затем ищем похожие:

SELECT 
    text,
    source_file,
    chunk_index,
    1 - (embedding <=> '[ваш_вектор_запроса]') AS similarity
FROM chunk_embeddings
ORDER BY embedding <=> '[ваш_вектор_запроса]'
LIMIT 10;
```

Оператор `<=>` - это оператор косинусного расстояния в pgvector.

## Пример полного workflow

1. Создать чанки из MD файлов:
```bash
python3 test.py --input-dir ./DWH --chunk-size 512 --overlap 100 --output-dir ./chunks
```

2. Создать эмбеддинги и сохранить в БД:
```bash
python3 embed_chunks.py \
  --chunks-dir ./chunks \
  --db-host localhost \
  --db-name dwh_db \
  --db-user postgres \
  --db-password password
```

3. Использовать для RAG поиска в вашем приложении!

