"""
Скрипт для создания эмбеддингов чанков с помощью Ollama nomic-embed-text
и сохранения их в векторную таблицу PostgreSQL
"""

import json
import os
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
import psycopg2
from psycopg2.extras import execute_values
import ollama


class ChunkEmbedder:
    """Класс для создания эмбеддингов и сохранения в PostgreSQL"""
    
    def __init__(
        self,
        db_host: str,
        db_port: int,
        db_name: str,
        db_user: str,
        db_password: str,
        table_name: str = "chunk_embeddings",
        model_name: str = "nomic-embed-text",
        batch_size: int = 10
    ):
        self.db_host = db_host
        self.db_port = db_port
        self.db_name = db_name
        self.db_user = db_user
        self.db_password = db_password
        self.table_name = table_name
        self.model_name = model_name
        self.batch_size = batch_size
        self.conn = None
    
    def connect_db(self):
        """Подключение к PostgreSQL"""
        try:
            self.conn = psycopg2.connect(
                host=self.db_host,
                port=self.db_port,
                database=self.db_name,
                user=self.db_user,
                password=self.db_password
            )
            print(f"✓ Подключено к PostgreSQL: {self.db_host}:{self.db_port}/{self.db_name}")
        except Exception as e:
            print(f"✗ Ошибка подключения к БД: {e}")
            raise
    
    def create_table(self):
        """Создает таблицу для хранения эмбеддингов с поддержкой pgvector"""
        cursor = self.conn.cursor()
        
        # Проверяем наличие расширения pgvector
        cursor.execute("""
            SELECT EXISTS(
                SELECT 1 FROM pg_extension WHERE extname = 'vector'
            );
        """)
        has_vector = cursor.fetchone()[0]
        
        if not has_vector:
            print("Создание расширения pgvector...")
            try:
                cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                self.conn.commit()
                print("✓ Расширение pgvector создано")
            except Exception as e:
                print(f"✗ Ошибка создания расширения pgvector: {e}")
                print("Установите pgvector: https://github.com/pgvector/pgvector")
                raise
        
        # Создаем таблицу
        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS {self.table_name} (
                id SERIAL PRIMARY KEY,
                text TEXT NOT NULL,
                embedding vector(768),  -- nomic-embed-text создает векторы размерности 768
                tokens INTEGER,
                source_file VARCHAR(255),
                chunk_index INTEGER,
                metadata JSONB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        
        # Создаем индекс для векторного поиска (используем HNSW для производительности)
        try:
            cursor.execute(f"""
                CREATE INDEX IF NOT EXISTS {self.table_name}_embedding_idx 
                ON {self.table_name} 
                USING hnsw (embedding vector_cosine_ops);
            """)
            print(f"✓ Индекс HNSW создан")
        except Exception as e:
            # Если HNSW не поддерживается, используем ivfflat
            print(f"⚠ HNSW не поддерживается, пробуем ivfflat...")
            try:
                cursor.execute(f"""
                    CREATE INDEX IF NOT EXISTS {self.table_name}_embedding_idx 
                    ON {self.table_name} 
                    USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = 100);
                """)
                print(f"✓ Индекс ivfflat создан")
            except Exception as e2:
                print(f"⚠ Не удалось создать векторный индекс: {e2}")
                print("Таблица создана, но без индекса (поиск будет медленнее)")
        
        # Создаем индексы для метаданных
        cursor.execute(f"""
            CREATE INDEX IF NOT EXISTS {self.table_name}_source_file_idx 
            ON {self.table_name} (source_file);
        """)
        
        cursor.execute(f"""
            CREATE INDEX IF NOT EXISTS {self.table_name}_chunk_index_idx 
            ON {self.table_name} (chunk_index);
        """)
        
        self.conn.commit()
        cursor.close()
        print(f"✓ Таблица {self.table_name} готова")
    
    def load_chunks_from_directory(self, chunks_dir: str) -> List[Dict[str, Any]]:
        """Загружает все чанки из JSON файлов в директории"""
        chunks = []
        chunks_path = Path(chunks_dir)
        
        if not chunks_path.exists():
            raise ValueError(f"Директория не найдена: {chunks_dir}")
        
        json_files = list(chunks_path.glob("*.json"))
        
        if not json_files:
            print(f"⚠ В директории {chunks_dir} не найдено JSON файлов")
            return chunks
        
        print(f"Найдено {len(json_files)} JSON файлов")
        
        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    file_chunks = json.load(f)
                    
                    # Добавляем имя файла к каждому чанку, если его нет
                    for chunk in file_chunks:
                        if 'metadata' not in chunk:
                            chunk['metadata'] = {}
                        if 'source_file' not in chunk['metadata']:
                            # Извлекаем имя исходного файла из имени JSON файла
                            source_name = json_file.stem.replace('_chunks', '')
                            chunk['metadata']['source_file'] = source_name
                    
                    chunks.extend(file_chunks)
                    print(f"  ✓ Загружено {len(file_chunks)} чанков из {json_file.name}")
            except Exception as e:
                print(f"  ✗ Ошибка при загрузке {json_file.name}: {e}")
        
        print(f"Всего загружено {len(chunks)} чанков")
        return chunks
    
    def create_embedding(self, text: str) -> List[float]:
        """Создает эмбеддинг для текста с помощью Ollama"""
        try:
            response = ollama.embeddings(model=self.model_name, prompt=text)
            if 'embedding' not in response:
                raise ValueError(f"Ответ от Ollama не содержит 'embedding': {response}")
            return response['embedding']
        except ConnectionError as e:
            print(f"\n✗ Ошибка подключения к Ollama: {e}")
            print("Убедитесь, что Ollama запущен: ollama serve")
            raise
        except Exception as e:
            print(f"\n✗ Ошибка создания эмбеддинга: {e}")
            print(f"Проверьте, что модель {self.model_name} установлена: ollama pull {self.model_name}")
            raise
    
    def create_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Создает эмбеддинги для батча текстов"""
        embeddings = []
        for i, text in enumerate(texts):
            print(f"  Создание эмбеддинга {i+1}/{len(texts)}...", end='\r')
            embedding = self.create_embedding(text)
            embeddings.append(embedding)
        print(f"  ✓ Создано {len(embeddings)} эмбеддингов" + " " * 20)
        return embeddings
    
    def save_chunks_to_db(
        self,
        chunks: List[Dict[str, Any]],
        clear_existing: bool = False
    ):
        """Сохраняет чанки с эмбеддингами в БД"""
        cursor = self.conn.cursor()
        
        # Очищаем таблицу, если нужно
        if clear_existing:
            cursor.execute(f"TRUNCATE TABLE {self.table_name};")
            self.conn.commit()
            print("✓ Существующие данные очищены")
        
        # Проверяем, какие чанки уже есть в БД (по source_file и chunk_index)
        cursor.execute(f"""
            SELECT source_file, chunk_index 
            FROM {self.table_name};
        """)
        existing = set(cursor.fetchall())
        
        # Фильтруем чанки, которые еще не сохранены
        new_chunks = []
        for chunk in chunks:
            source_file = chunk.get('metadata', {}).get('source_file', '')
            chunk_index = chunk.get('metadata', {}).get('chunk_index', -1)
            if (source_file, chunk_index) not in existing:
                new_chunks.append(chunk)
        
        if not new_chunks:
            print("✓ Все чанки уже сохранены в БД")
            cursor.close()
            return
        
        print(f"Обработка {len(new_chunks)} новых чанков...")
        
        # Обрабатываем чанки батчами
        total_saved = 0
        for i in range(0, len(new_chunks), self.batch_size):
            batch = new_chunks[i:i + self.batch_size]
            batch_texts = [chunk['text'] for chunk in batch]
            
            print(f"\nБатч {i//self.batch_size + 1}/{(len(new_chunks)-1)//self.batch_size + 1}:")
            print(f"  Создание эмбеддингов для {len(batch)} чанков...")
            
            # Создаем эмбеддинги
            embeddings = self.create_embeddings_batch(batch_texts)
            
            # Подготавливаем данные для вставки
            values = []
            for chunk, embedding in zip(batch, embeddings):
                source_file = chunk.get('metadata', {}).get('source_file', '')
                chunk_index = chunk.get('metadata', {}).get('chunk_index', None)
                tokens = chunk.get('tokens', None)
                metadata = chunk.get('metadata', {})
                
                # pgvector ожидает формат массива: '[0.1, 0.2, ...]'
                embedding_str = '[' + ','.join(map(str, embedding)) + ']'
                
                values.append((
                    chunk['text'],
                    embedding_str,
                    tokens,
                    source_file,
                    chunk_index,
                    json.dumps(metadata, ensure_ascii=False)
                ))
            
            # Вставляем в БД
            insert_query = f"""
                INSERT INTO {self.table_name} 
                (text, embedding, tokens, source_file, chunk_index, metadata)
                VALUES %s
            """
            
            execute_values(cursor, insert_query, values)
            self.conn.commit()
            
            total_saved += len(batch)
            print(f"  ✓ Сохранено {total_saved}/{len(new_chunks)} чанков")
        
        cursor.close()
        print(f"\n✓ Всего сохранено {total_saved} чанков в таблицу {self.table_name}")
    
    def process_directory(
        self,
        chunks_dir: str,
        clear_existing: bool = False
    ):
        """Основной метод: загружает чанки, создает эмбеддинги и сохраняет в БД"""
        # Загружаем чанки
        chunks = self.load_chunks_from_directory(chunks_dir)
        
        if not chunks:
            print("Нет чанков для обработки")
            return
        
        # Сохраняем в БД
        self.save_chunks_to_db(chunks, clear_existing=clear_existing)
    
    def close(self):
        """Закрывает соединение с БД"""
        if self.conn:
            self.conn.close()
            print("✓ Соединение с БД закрыто")


def main():
    """Основная функция с поддержкой аргументов командной строки"""
    parser = argparse.ArgumentParser(
        description="Создание эмбеддингов для чанков и сохранение в PostgreSQL",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:
  # Базовое использование
  python embed_chunks.py --chunks-dir ./chunks \\
    --db-host localhost --db-name mydb --db-user postgres --db-password pass
  
  # С очисткой существующих данных
  python embed_chunks.py --chunks-dir ./chunks \\
    --db-host localhost --db-name mydb --db-user postgres --db-password pass \\
    --clear-existing
  
  # С кастомной таблицей и моделью
  python embed_chunks.py --chunks-dir ./chunks \\
    --db-host localhost --db-name mydb --db-user postgres --db-password pass \\
    --table-name my_chunks --model nomic-embed-text --batch-size 5
        """
    )
    
    parser.add_argument(
        '--chunks-dir',
        type=str,
        required=True,
        help='Директория с JSON файлами чанков'
    )
    
    parser.add_argument(
        '--db-host',
        type=str,
        default='localhost',
        help='Хост PostgreSQL (по умолчанию: localhost)'
    )
    
    parser.add_argument(
        '--db-port',
        type=int,
        default=5432,
        help='Порт PostgreSQL (по умолчанию: 5432)'
    )
    
    parser.add_argument(
        '--db-name',
        type=str,
        required=True,
        help='Имя базы данных PostgreSQL'
    )
    
    parser.add_argument(
        '--db-user',
        type=str,
        required=True,
        help='Пользователь PostgreSQL'
    )
    
    parser.add_argument(
        '--db-password',
        type=str,
        required=True,
        help='Пароль PostgreSQL'
    )
    
    parser.add_argument(
        '--table-name',
        type=str,
        default='chunk_embeddings',
        help='Имя таблицы для сохранения (по умолчанию: chunk_embeddings)'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default='nomic-embed-text',
        help='Название модели Ollama для эмбеддингов (по умолчанию: nomic-embed-text)'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=10,
        help='Размер батча для обработки (по умолчанию: 10)'
    )
    
    parser.add_argument(
        '--clear-existing',
        action='store_true',
        help='Очистить существующие данные в таблице перед добавлением новых'
    )
    
    args = parser.parse_args()
    
    # Создаем embedder
    embedder = ChunkEmbedder(
        db_host=args.db_host,
        db_port=args.db_port,
        db_name=args.db_name,
        db_user=args.db_user,
        db_password=args.db_password,
        table_name=args.table_name,
        model_name=args.model,
        batch_size=args.batch_size
    )
    
    try:
        # Подключаемся к БД
        embedder.connect_db()
        
        # Создаем таблицу
        embedder.create_table()
        
        # Обрабатываем чанки
        embedder.process_directory(
            chunks_dir=args.chunks_dir,
            clear_existing=args.clear_existing
        )
        
    except Exception as e:
        print(f"\n✗ Ошибка: {e}")
        return 1
    finally:
        embedder.close()
    
    return 0


if __name__ == "__main__":
    exit(main())

