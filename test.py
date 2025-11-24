"""
Тестовый скрипт для чанкинга текста с поддержкой Markdown структуры
"""

import re
import os
import argparse
import json
from pathlib import Path
import tiktoken
from typing import List, Dict, Optional
from dataclasses import dataclass


@dataclass
class ChunkConfig:
    """Конфигурация для чанкинга"""
    chunk_size: int = 512  # Размер чанка в токенах
    overlap: int = 50  # Перекрытие между чанками в токенах
    mode: str = "factual"  # "factual" (256-512) или "analytical" (1k+)
    preserve_markdown: bool = True  # Сохранять структуру Markdown


class MarkdownChunker:
    """Класс для интеллектуального чанкинга текста с учетом Markdown структуры"""
    
    def __init__(self, config: Optional[ChunkConfig] = None):
        self.config = config or ChunkConfig()
        self.encoding = tiktoken.get_encoding("cl100k_base")  # Для GPT моделей
        
        # УБРАНО принудительное изменение размера чанка
        # Теперь используется размер, указанный пользователем
        # Режим "factual" и "analytical" теперь только для информации, не меняют размер
    
    def count_tokens(self, text: str) -> int:
        """Подсчет количества токенов в тексте"""
        return len(self.encoding.encode(text))
    
    def normalize_chunk_text(self, text: str) -> str:
        """
        Нормализует текст чанка:
        - Убирает все табуляции и заменяет на пробелы
        - Заменяет все множественные переносы строк (\n\n, \n\n\n и т.д.) на одинарные пробелы
        - Нормализует множественные пробелы на одинарные
        - Убирает пробелы в начале и конце строк
        """
        if not text:
            return text
        
        # Заменяем табуляции на пробелы
        text = text.replace('\t', ' ')
        
        # Заменяем все множественные переносы строк на одинарные пробелы
        # Это убирает \n\n, \n\n\n и т.д.
        text = re.sub(r'\n\s*\n+', ' ', text)  # Множественные переносы -> пробел
        text = re.sub(r'\n+', ' ', text)  # Оставшиеся одинарные переносы -> пробел
        
        # Нормализуем множественные пробелы (заменяем на одинарные)
        text = re.sub(r' +', ' ', text)
        
        # Убираем пробелы в начале и конце
        text = text.strip()
        
        return text
    
    def _create_chunk(self, text: str, tokens: int, metadata: Dict[str, any]) -> Dict[str, any]:
        """
        Создает чанк с нормализованным текстом
        Пересчитывает токены после нормализации для точности
        ВАЖНО: Гарантирует, что чанк не превышает chunk_size
        """
        normalized_text = self.normalize_chunk_text(text)
        # Пересчитываем токены после нормализации
        normalized_tokens = self.count_tokens(normalized_text)
        
        # КРИТИЧЕСКАЯ ПРОВЕРКА: если чанк превышает размер, обрезаем его
        if normalized_tokens > self.config.chunk_size:
            # Обрезаем текст до нужного размера по токенам
            tokens_list = self.encoding.encode(normalized_text)
            if len(tokens_list) > self.config.chunk_size:
                # Берем только первые chunk_size токенов
                tokens_list = tokens_list[:self.config.chunk_size]
                normalized_text = self.encoding.decode(tokens_list)
                normalized_tokens = len(tokens_list)
        
        return {
            'text': normalized_text,
            'tokens': normalized_tokens,
            'metadata': metadata
        }
    
    def _get_indent_level(self, line: str) -> int:
        """Определяет уровень отступа строки (количество пробелов/табов до первого непробельного символа)"""
        indent = 0
        for char in line:
            if char == ' ':
                indent += 1
            elif char == '\t':
                indent += 4  # Таб считаем как 4 пробела
            else:
                break
        return indent
    
    def _is_top_level_list_item(self, line: str, min_indent: Optional[int] = None) -> bool:
        """Проверяет, является ли строка элементом списка верхнего уровня"""
        stripped = line.strip()
        if not stripped:
            return False
        
        # Проверяем, начинается ли строка с маркера списка
        list_pattern = r'^[-*+]\s+'
        if not re.match(list_pattern, stripped):
            return False
        
        # Если указан минимальный отступ, проверяем его
        if min_indent is not None:
            indent = self._get_indent_level(line)
            return indent == min_indent
        
        return True
    
    def split_by_markdown_structure(self, text: str) -> List[Dict[str, any]]:
        """
        Разбивает текст на структурные элементы Markdown
        Разбивает по заголовкам и элементам списка верхнего уровня для сохранения семантической целостности
        """
        elements = []
        lines = text.split('\n')
        
        # Определяем минимальный отступ для элементов списка верхнего уровня
        min_list_indent = None
        for line in lines:
            stripped = line.strip()
            if stripped and re.match(r'^[-*+]\s+', stripped):
                indent = self._get_indent_level(line)
                if min_list_indent is None or indent < min_list_indent:
                    min_list_indent = indent
        
        current_element = {'type': 'paragraph', 'content': [], 'indent_level': None}
        in_code_block = False
        
        for i, line in enumerate(lines):
            line_stripped = line.strip()
            
            # Обработка блоков кода
            if line_stripped.startswith('```'):
                in_code_block = not in_code_block
                if current_element['content']:
                    elements.append({
                        'type': current_element['type'],
                        'content': '\n'.join(current_element['content']),
                        'indent_level': current_element['indent_level']
                    })
                current_element = {'type': 'code_block', 'content': [line], 'indent_level': None}
                continue
            
            if in_code_block:
                current_element['content'].append(line)
                continue
            
            # Проверка на заголовок
            heading_match = re.match(r'^(#{1,6})\s+(.+)$', line_stripped)
            if heading_match:
                if current_element['content']:
                    elements.append({
                        'type': current_element['type'],
                        'content': '\n'.join(current_element['content']),
                        'indent_level': current_element['indent_level']
                    })
                current_element = {'type': 'heading', 'content': [line], 'indent_level': None}
                continue
            
            # Проверка на элемент списка верхнего уровня
            if min_list_indent is not None and self._is_top_level_list_item(line, min_list_indent):
                # Сохраняем предыдущий элемент
                if current_element['content']:
                    elements.append({
                        'type': current_element['type'],
                        'content': '\n'.join(current_element['content']),
                        'indent_level': current_element['indent_level']
                    })
                # Начинаем новый раздел списка верхнего уровня
                current_element = {
                    'type': 'top_level_list_section',
                    'content': [line],
                    'indent_level': min_list_indent
                }
                continue
            
            # Проверка на таблицу
            if '|' in line_stripped and line_stripped.startswith('|') and line_stripped.endswith('|'):
                if current_element['type'] != 'table':
                    if current_element['content']:
                        elements.append({
                            'type': current_element['type'],
                            'content': '\n'.join(current_element['content']),
                            'indent_level': current_element['indent_level']
                        })
                    current_element = {'type': 'table', 'content': [line], 'indent_level': None}
                else:
                    current_element['content'].append(line)
                continue
            
            # Если текущий элемент - раздел списка верхнего уровня, добавляем вложенные элементы
            if current_element['type'] == 'top_level_list_section':
                # Проверяем, не является ли это новым элементом верхнего уровня
                if not self._is_top_level_list_item(line, min_list_indent):
                    # Это вложенный элемент или продолжение - добавляем к текущему разделу
                    current_element['content'].append(line)
                else:
                    # Это новый элемент верхнего уровня - сохраняем предыдущий и начинаем новый
                    elements.append({
                        'type': current_element['type'],
                        'content': '\n'.join(current_element['content']),
                        'indent_level': current_element['indent_level']
                    })
                    current_element = {
                        'type': 'top_level_list_section',
                        'content': [line],
                        'indent_level': min_list_indent
                    }
            else:
                # Обычный текст или параграф
                if not line_stripped and current_element['type'] == 'paragraph':
                    # Пустая строка завершает параграф
                    if current_element['content']:
                        elements.append({
                            'type': current_element['type'],
                            'content': '\n'.join(current_element['content']),
                            'indent_level': current_element['indent_level']
                        })
                        current_element = {'type': 'paragraph', 'content': [], 'indent_level': None}
                else:
                    # Продолжаем текущий элемент
                    if current_element['type'] == 'paragraph' and not current_element['content']:
                        # Начинаем новый параграф
                        current_element = {'type': 'paragraph', 'content': [line], 'indent_level': None}
                    else:
                        current_element['content'].append(line)
        
        # Добавляем последний элемент
        if current_element['content']:
            elements.append({
                'type': current_element['type'],
                'content': '\n'.join(current_element['content']),
                'indent_level': current_element['indent_level']
            })
        
        return elements
    
    def chunk_with_markdown_structure(self, text: str) -> List[Dict[str, any]]:
        """
        Чанкинг с сохранением структуры Markdown
        Режет по заголовкам/спискам/таблицам, избегая чисто символьного сплита
        Элементы верхнего уровня списка (top_level_list_section) стараются быть отдельными чанками
        """
        if not self.config.preserve_markdown:
            return self.fixed_chunking(text)
        
        elements = self.split_by_markdown_structure(text)
        chunks = []
        current_chunk = []
        current_tokens = 0
        
        for element in elements:
            element_tokens = self.count_tokens(element['content'])
            element_type = element.get('type', 'paragraph')
            
            # Если элемент сам по себе больше чанка, разбиваем его отдельно
            if element_tokens > self.config.chunk_size:
                # Сохраняем текущий чанк перед большим элементом
                if current_chunk:
                    chunk_text = ' '.join([e['content'] for e in current_chunk])
                    chunks.append(self._create_chunk(
                        chunk_text,
                        current_tokens,
                        {
                            'elements': [e.get('type', 'unknown') for e in current_chunk],
                            'chunk_index': len(chunks)
                        }
                    ))
                    current_chunk = []
                    current_tokens = 0
                
                # Разбиваем большой элемент на части
                large_chunks = self._split_large_element(element)
                chunks.extend(large_chunks)
                continue
            
            # Для элементов верхнего уровня списка стараемся делать отдельные чанки
            # Это сохраняет семантическую целостность каждого раздела
            if element_type == 'top_level_list_section':
                # Если текущий чанк не пустой, сохраняем его
                if current_chunk:
                    chunk_text = ' '.join([e['content'] for e in current_chunk])
                    chunks.append(self._create_chunk(
                        chunk_text,
                        current_tokens,
                        {
                            'elements': [e.get('type', 'unknown') for e in current_chunk],
                            'chunk_index': len(chunks)
                        }
                    ))
                    current_chunk = []
                    current_tokens = 0
                
                # ВСЕГДА разбиваем элементы верхнего уровня через _split_large_element
                # чтобы гарантировать соблюдение размера чанка
                large_chunks = self._split_large_element(element)
                # КРИТИЧЕСКАЯ ПРОВЕРКА: проверяем каждый чанк и разбиваем если превышает размер
                for chunk in large_chunks:
                    # Пересчитываем токены для точности
                    actual_tokens = self.count_tokens(chunk['text'])
                    if actual_tokens > self.config.chunk_size:
                        # Если чанк превышает размер, разбиваем принудительно
                        forced_chunks = self._force_split_by_tokens(chunk['text'])
                        for fchunk in forced_chunks:
                            fchunk['metadata'].update(chunk['metadata'])
                        chunks.extend(forced_chunks)
                    else:
                        # Обновляем токены в чанке
                        chunk['tokens'] = actual_tokens
                        chunks.append(chunk)
                continue
            
            # Если добавление элемента превысит размер чанка
            if current_tokens + element_tokens > self.config.chunk_size and current_chunk:
                # Сохраняем текущий чанк
                chunk_text = ' '.join([e['content'] for e in current_chunk])
                chunks.append(self._create_chunk(
                    chunk_text,
                    current_tokens,
                    {
                        'elements': [e.get('type', 'unknown') for e in current_chunk],
                        'chunk_index': len(chunks)
                    }
                ))
                
                # Начинаем новый чанк с overlap (берем последний элемент предыдущего чанка)
                if self.config.overlap > 0 and current_chunk:
                    overlap_element = current_chunk[-1]
                    overlap_tokens = self.count_tokens(overlap_element['content'])
                    if overlap_tokens <= self.config.overlap:
                        current_chunk = [overlap_element]
                        current_tokens = overlap_tokens
                    else:
                        current_chunk = []
                        current_tokens = 0
                else:
                    current_chunk = []
                    current_tokens = 0
            
            # Добавляем элемент к текущему чанку
            current_chunk.append(element)
            current_tokens += element_tokens
        
        # Добавляем последний чанк
        if current_chunk:
            chunk_text = ' '.join([e['content'] for e in current_chunk])
            chunks.append(self._create_chunk(
                chunk_text,
                current_tokens,
                {
                    'elements': [e.get('type', 'unknown') for e in current_chunk],
                    'chunk_index': len(chunks)
                }
            ))
        
        return chunks
    
    def _split_large_element(self, element: Dict[str, any]) -> List[Dict[str, any]]:
        """Разбивает большой элемент на части"""
        content = element['content']
        element_type = element.get('type', 'paragraph')
        chunks = []
        
        # Для разделов верхнего уровня списка - ПРОСТО разбиваем по предложениям
        if element_type == 'top_level_list_section':
            # Нормализуем текст: заменяем табуляции и переносы на пробелы
            normalized_content = content.replace('\t', ' ').replace('\n', ' ')
            
            # КРИТИЧЕСКАЯ ПРОВЕРКА: если весь текст больше чанка, сразу разбиваем принудительно
            total_tokens = self.count_tokens(normalized_content)
            print(f"  [DEBUG] top_level_list_section: исходный размер = {total_tokens} токенов, chunk_size = {self.config.chunk_size}")
            
            if total_tokens > self.config.chunk_size:
                print(f"  [DEBUG] Текст превышает размер чанка, разбиваем принудительно по токенам...")
                # Сразу разбиваем принудительно по токенам - не пытаемся разбивать по предложениям
                forced_chunks = self._force_split_by_tokens(normalized_content)
                print(f"  [DEBUG] Создано {len(forced_chunks)} чанков принудительным разбиением")
                for i, fchunk in enumerate(forced_chunks):
                    fchunk['metadata']['element_type'] = element_type
                    print(f"    Чанк {i+1}: {fchunk['tokens']} токенов")
                return forced_chunks
            
            # Если текст меньше чанка, возвращаем как есть
            print(f"  [DEBUG] Текст помещается в один чанк, возвращаем как есть")
            chunks.append(self._create_chunk(
                normalized_content,
                total_tokens,
                {
                    'element_type': element_type,
                    'chunk_index': len(chunks)
                }
            ))
            return chunks
            
            # ПРОСТО разбиваем весь текст на предложения
            # Разбиваем по точкам/восклицательным/вопросительным с пробелом после
            sentences = re.split(r'([.!?]+\s+)', normalized_content)
            
            # Объединяем предложения с разделителями
            all_sentences = []
            current_sentence = ""
            
            for part in sentences:
                if not part.strip():
                    continue
                if re.match(r'^[.!?]+\s+$', part):
                    current_sentence += part
                    if current_sentence.strip():
                        all_sentences.append(current_sentence.strip())
                        current_sentence = ""
                else:
                    current_sentence += part
            
            if current_sentence.strip():
                all_sentences.append(current_sentence.strip())
            
            print(f"  [DEBUG] Найдено предложений: {len(all_sentences)}")
            
            # Если нет предложений - разбиваем принудительно
            if not all_sentences:
                print(f"  [DEBUG] Предложения не найдены, разбиваем принудительно...")
                forced = self._force_split_by_tokens(normalized_content)
                for fchunk in forced:
                    fchunk['metadata']['element_type'] = element_type
                chunks.extend(forced)
                print(f"  [DEBUG] Создано {len(forced)} чанков")
                return chunks
            
            # ПРОСТАЯ логика: добавляем предложения пока не превысим размер
            current_chunk_sentences = []
            current_tokens = 0
            chunk_num = 0
            
            for sentence_idx, sentence in enumerate(all_sentences):
                sentence = sentence.strip()
                if not sentence:
                    continue
                
                sentence_tokens = self.count_tokens(sentence)
                print(f"  [DEBUG] Предложение {sentence_idx+1}/{len(all_sentences)}: {sentence_tokens} токенов (первые 50 символов: {sentence[:50]}...)")
                
                # Если предложение больше чанка - разбиваем принудительно
                if sentence_tokens > self.config.chunk_size:
                    print(f"  [DEBUG] Предложение превышает размер чанка, разбиваем принудительно...")
                    # Сохраняем текущий чанк
                    if current_chunk_sentences:
                        chunk_text = ' '.join(current_chunk_sentences)
                        chunks.append(self._create_chunk(
                            chunk_text,
                            current_tokens,
                            {
                                'element_type': element_type,
                                'chunk_index': len(chunks)
                            }
                        ))
                        current_chunk_sentences = []
                        current_tokens = 0
                    
                    # Разбиваем большое предложение
                    forced = self._force_split_by_tokens(sentence)
                    for fchunk in forced:
                        fchunk['metadata']['element_type'] = element_type
                    chunks.extend(forced)
                    continue
                
                # ВАЖНО: Проверяем размер ПЕРЕД добавлением предложения
                # Если добавление превысит размер - сохраняем текущий чанк СЕЙЧАС
                if current_tokens + sentence_tokens > self.config.chunk_size:
                    # Сохраняем текущий чанк если он есть
                    if current_chunk_sentences:
                        chunk_text = ' '.join(current_chunk_sentences)
                        print(f"  [DEBUG] Сохраняем чанк {chunk_num+1}: текущий размер = {current_tokens} токенов, добавление предложения превысит лимит")
                        created_chunk = self._create_chunk(
                            chunk_text,
                            current_tokens,
                            {
                                'element_type': element_type,
                                'chunk_index': len(chunks)
                            }
                        )
                        
                        print(f"  [DEBUG] Создан чанк {chunk_num+1}: {created_chunk['tokens']} токенов")
                        
                        # КРИТИЧЕСКАЯ ПРОВЕРКА: если чанк все еще большой, разбиваем принудительно
                        if created_chunk['tokens'] > self.config.chunk_size:
                            print(f"  [DEBUG] Чанк {chunk_num+1} все еще превышает размер ({created_chunk['tokens']} > {self.config.chunk_size}), разбиваем принудительно...")
                            forced = self._force_split_by_tokens(created_chunk['text'])
                            print(f"  [DEBUG] Разбито на {len(forced)} чанков")
                            for fchunk in forced:
                                fchunk['metadata'].update(created_chunk['metadata'])
                            chunks.extend(forced)
                            chunk_num += len(forced)
                        else:
                            chunks.append(created_chunk)
                            chunk_num += 1
                        
                        # Overlap
                        if self.config.overlap > 0:
                            overlap_sentence = current_chunk_sentences[-1]
                            overlap_tokens = self.count_tokens(overlap_sentence)
                            if overlap_tokens <= self.config.overlap:
                                current_chunk_sentences = [overlap_sentence]
                                current_tokens = overlap_tokens
                            else:
                                current_chunk_sentences = []
                                current_tokens = 0
                        else:
                            current_chunk_sentences = []
                            current_tokens = 0
                
                # Добавляем предложение
                current_chunk_sentences.append(sentence)
                current_tokens += sentence_tokens
                
                # КРИТИЧЕСКАЯ ПРОВЕРКА: если превысили размер - сохраняем БЕЗ последнего
                if current_tokens > self.config.chunk_size:
                    print(f"  [DEBUG] ПРЕВЫШЕН РАЗМЕР! Текущий чанк: {current_tokens} токенов (лимит: {self.config.chunk_size})")
                    if len(current_chunk_sentences) > 1:
                        last_sentence = current_chunk_sentences.pop()
                        current_tokens -= self.count_tokens(last_sentence)
                        
                        chunk_text = ' '.join(current_chunk_sentences)
                        created_chunk = self._create_chunk(
                            chunk_text,
                            current_tokens,
                            {
                                'element_type': element_type,
                                'chunk_index': len(chunks)
                            }
                        )
                        
                        print(f"  [DEBUG] Сохранен чанк {chunk_num+1}: {created_chunk['tokens']} токенов")
                        
                        # Проверяем размер созданного чанка
                        if created_chunk['tokens'] > self.config.chunk_size:
                            print(f"  [DEBUG] Чанк {chunk_num+1} все еще превышает размер, разбиваем принудительно...")
                            forced = self._force_split_by_tokens(created_chunk['text'])
                            for fchunk in forced:
                                fchunk['metadata'].update(created_chunk['metadata'])
                            chunks.extend(forced)
                            chunk_num += len(forced)
                        else:
                            chunks.append(created_chunk)
                            chunk_num += 1
                        
                        current_chunk_sentences = [last_sentence]
                        current_tokens = self.count_tokens(last_sentence)
                    else:
                        # Одно предложение больше чанка - разбиваем принудительно
                        print(f"  [DEBUG] Одно предложение превышает размер, разбиваем принудительно...")
                        chunk_text = ' '.join(current_chunk_sentences)
                        forced = self._force_split_by_tokens(chunk_text)
                        print(f"  [DEBUG] Разбито на {len(forced)} чанков")
                        for fchunk in forced:
                            fchunk['metadata']['element_type'] = element_type
                        chunks.extend(forced)
                        chunk_num += len(forced)
                        current_chunk_sentences = []
                        current_tokens = 0
            
            # Сохраняем последний чанк с ПРИНУДИТЕЛЬНОЙ проверкой
            if current_chunk_sentences:
                chunk_text = ' '.join(current_chunk_sentences)
                print(f"  [DEBUG] Сохраняем последний чанк: {current_tokens} токенов")
                created_chunk = self._create_chunk(
                    chunk_text,
                    current_tokens,
                    {
                        'element_type': element_type,
                        'chunk_index': len(chunks)
                    }
                )
                
                print(f"  [DEBUG] Последний чанк после создания: {created_chunk['tokens']} токенов")
                
                # КРИТИЧЕСКАЯ ПРОВЕРКА: если превышает размер - разбиваем принудительно
                if created_chunk['tokens'] > self.config.chunk_size:
                    print(f"  [DEBUG] Последний чанк превышает размер, разбиваем принудительно...")
                    forced = self._force_split_by_tokens(created_chunk['text'])
                    print(f"  [DEBUG] Разбито на {len(forced)} чанков")
                    for fchunk in forced:
                        fchunk['metadata'].update(created_chunk['metadata'])
                    chunks.extend(forced)
                else:
                    chunks.append(created_chunk)
            
            # ФИНАЛЬНАЯ ПРОВЕРКА: проверяем ВСЕ чанки и разбиваем те, что превышают размер
            print(f"  [DEBUG] Финальная проверка: проверяем {len(chunks)} чанков...")
            final_chunks = []
            for i, chunk in enumerate(chunks):
                actual_tokens = self.count_tokens(chunk['text'])
                if actual_tokens > self.config.chunk_size:
                    print(f"  [DEBUG] Чанк {i+1} превышает размер ({actual_tokens} > {self.config.chunk_size}), разбиваем принудительно...")
                    # Разбиваем принудительно
                    forced = self._force_split_by_tokens(chunk['text'])
                    print(f"  [DEBUG] Разбито на {len(forced)} чанков")
                    for fchunk in forced:
                        fchunk['metadata'].update(chunk['metadata'])
                    final_chunks.extend(forced)
                else:
                    chunk['tokens'] = actual_tokens
                    final_chunks.append(chunk)
                    print(f"  [DEBUG] Чанк {i+1}: {actual_tokens} токенов - OK")
            
            print(f"  [DEBUG] Итого создано {len(final_chunks)} чанков")
            return final_chunks
        # Для таблиц и списков стараемся сохранять целостность строк
        elif element_type in ['table', 'table_row', 'list_item', 'numbered_list']:
            lines = content.split('\n')
            current_chunk_lines = []
            current_tokens = 0
            
            for line in lines:
                line_tokens = self.count_tokens(line)
                if current_tokens + line_tokens > self.config.chunk_size and current_chunk_lines:
                    chunk_text = '\n'.join(current_chunk_lines)
                    chunks.append(self._create_chunk(
                        chunk_text,
                        current_tokens,
                        {
                            'element_type': element_type,
                            'chunk_index': len(chunks)
                        }
                    ))
                    # Overlap для больших элементов
                    if self.config.overlap > 0 and current_chunk_lines:
                        overlap_lines = [current_chunk_lines[-1]]
                        current_chunk_lines = overlap_lines
                        current_tokens = self.count_tokens(overlap_lines[0])
                    else:
                        current_chunk_lines = []
                        current_tokens = 0
                
                current_chunk_lines.append(line)
                current_tokens += line_tokens
            
            if current_chunk_lines:
                chunk_text = ' '.join(current_chunk_lines)
                chunks.append(self._create_chunk(
                    chunk_text,
                    current_tokens,
                    {
                        'element_type': element_type,
                        'chunk_index': len(chunks)
                    }
                ))
        else:
            # Для обычного текста используем фиксированный чанкинг
            text_chunks = self.fixed_chunking(content)
            chunks.extend(text_chunks)
        
        return chunks
    
    def _force_split_by_tokens(self, text: str) -> List[Dict[str, any]]:
        """
        Принудительно разбивает текст по токенам, строго соблюдая размер чанка
        Используется как последняя мера, когда другие методы не справились
        """
        print(f"    [DEBUG] _force_split_by_tokens: начинаем разбиение текста длиной {len(text)} символов")
        chunks = []
        tokens = self.encoding.encode(text)
        total_tokens = len(tokens)
        print(f"    [DEBUG] _force_split_by_tokens: всего токенов = {total_tokens}, chunk_size = {self.config.chunk_size}")
        
        start_idx = 0
        chunk_index = 0
        
        while start_idx < len(tokens):
            # Определяем конец текущего чанка
            end_idx = min(start_idx + self.config.chunk_size, len(tokens))
            
            print(f"    [DEBUG] _force_split_by_tokens: создаем чанк {chunk_index+1}, токены {start_idx}-{end_idx} (всего {end_idx-start_idx} токенов)")
            
            # Декодируем чанк
            chunk_tokens = tokens[start_idx:end_idx]
            chunk_text = self.encoding.decode(chunk_tokens)
            
            created_chunk = self._create_chunk(
                chunk_text,
                len(chunk_tokens),
                {
                    'chunk_index': chunk_index,
                    'start_token': start_idx,
                    'end_token': end_idx,
                    'forced_split': True
                }
            )
            
            print(f"    [DEBUG] _force_split_by_tokens: чанк {chunk_index+1} создан, размер = {created_chunk['tokens']} токенов")
            chunks.append(created_chunk)
            
            # Переходим к следующему чанку с overlap
            if end_idx >= len(tokens):
                # Достигли конца текста
                break
            
            new_start_idx = end_idx - self.config.overlap
            # Защита: overlap не должен быть больше размера чанка
            if self.config.overlap >= self.config.chunk_size:
                new_start_idx = end_idx  # Без overlap если он слишком большой
            elif new_start_idx <= start_idx:
                # Защита от бесконечного цикла - overlap не должен возвращать нас назад
                new_start_idx = end_idx
            
            start_idx = new_start_idx
            chunk_index += 1
            
            # Защита от бесконечного цикла
            if chunk_index > (total_tokens // self.config.chunk_size) + 10:
                print(f"    [DEBUG] _force_split_by_tokens: ПРЕРЫВАЕМ - создано слишком много чанков (возможен бесконечный цикл)")
                print(f"    [DEBUG] start_idx={start_idx}, end_idx={end_idx}, total_tokens={total_tokens}")
                break
        
        print(f"    [DEBUG] _force_split_by_tokens: завершено, создано {len(chunks)} чанков")
        return chunks
    
    def fixed_chunking(self, text: str) -> List[Dict[str, any]]:
        """
        Фиксированный чанкинг: 400-512 токенов, overlap 50-100
        Стабильная база под RAG, легко сравнивать варианты
        """
        chunks = []
        tokens = self.encoding.encode(text)
        
        start_idx = 0
        chunk_index = 0
        
        while start_idx < len(tokens):
            # Определяем конец текущего чанка
            end_idx = min(start_idx + self.config.chunk_size, len(tokens))
            
            # Декодируем чанк
            chunk_tokens = tokens[start_idx:end_idx]
            chunk_text = self.encoding.decode(chunk_tokens)
            
            chunks.append(self._create_chunk(
                chunk_text,
                len(chunk_tokens),
                {
                    'chunk_index': chunk_index,
                    'start_token': start_idx,
                    'end_token': end_idx
                }
            ))
            
            # Переходим к следующему чанку с overlap
            start_idx = end_idx - self.config.overlap
            chunk_index += 1
        
        return chunks
    
    def chunk(self, text: str) -> List[Dict[str, any]]:
        """
        Основной метод чанкинга
        Использует структурированный подход если включен preserve_markdown
        """
        if self.config.preserve_markdown:
            return self.chunk_with_markdown_structure(text)
        else:
            return self.fixed_chunking(text)


def normalize_markdown_text(text: str) -> str:
    """
    Нормализует текст Markdown:
    - Убирает лишние табуляции и пробелы
    - Нормализует переносы строк (множественные -> одинарные)
    - Сохраняет структуру списков и заголовков
    - Заменяет табуляции на пробелы для единообразия
    """
    if not text:
        return text
    
    lines = text.split('\n')
    normalized_lines = []
    
    for line in lines:
        # Заменяем табуляции на пробелы (сохраняем структуру отступов)
        # Но заменяем только ведущие табуляции, чтобы не сломать код в блоках
        if line.strip():  # Если строка не пустая
            # Заменяем табуляции на 4 пробела (стандарт Markdown)
            line = line.replace('\t', '    ')
            # Нормализуем множественные пробелы (но сохраняем отступы)
            # Разделяем на ведущие пробелы и содержимое
            leading_spaces = len(line) - len(line.lstrip())
            content = line.lstrip()
            # Нормализуем пробелы в содержимом (множественные -> одинарные)
            content = ' '.join(content.split())
            # Восстанавливаем отступы
            normalized_line = ' ' * leading_spaces + content
        else:
            # Пустая строка остается пустой
            normalized_line = ''
        
        normalized_lines.append(normalized_line)
    
    # Объединяем строки, убирая множественные пустые строки
    result_lines = []
    prev_empty = False
    
    for line in normalized_lines:
        is_empty = not line.strip()
        
        if is_empty:
            # Добавляем максимум одну пустую строку подряд
            if not prev_empty:
                result_lines.append('')
            prev_empty = True
        else:
            result_lines.append(line)
            prev_empty = False
    
    # Убираем пустые строки в начале и конце
    while result_lines and not result_lines[0].strip():
        result_lines.pop(0)
    while result_lines and not result_lines[-1].strip():
        result_lines.pop()
    
    return '\n'.join(result_lines)


def read_markdown_files(directory: str) -> Dict[str, str]:
    """
    Читает все Markdown файлы из указанной директории
    Возвращает словарь: {имя_файла: содержимое}
    Текст нормализуется (убираются лишние пробелы, табуляции, переносы строк)
    """
    md_files = {}
    directory_path = Path(directory)
    
    if not directory_path.exists():
        raise ValueError(f"Директория не найдена: {directory}")
    
    if not directory_path.is_dir():
        raise ValueError(f"Указанный путь не является директорией: {directory}")
    
    # Ищем все .md и .markdown файлы
    for md_file in directory_path.glob("*.md"):
        try:
            with open(md_file, 'r', encoding='utf-8') as f:
                raw_content = f.read()
                # Нормализуем текст
                normalized_content = normalize_markdown_text(raw_content)
                md_files[md_file.name] = normalized_content
        except Exception as e:
            print(f"Ошибка при чтении файла {md_file.name}: {e}")
    
    for md_file in directory_path.glob("*.markdown"):
        try:
            with open(md_file, 'r', encoding='utf-8') as f:
                raw_content = f.read()
                # Нормализуем текст
                normalized_content = normalize_markdown_text(raw_content)
                md_files[md_file.name] = normalized_content
        except Exception as e:
            print(f"Ошибка при чтении файла {md_file.name}: {e}")
    
    return md_files


def process_directory(
    directory: str,
    config: ChunkConfig,
    output_dir: Optional[str] = None,
    verbose: bool = True
) -> Dict[str, List[Dict[str, any]]]:
    """
    Обрабатывает все MD файлы из директории
    
    Args:
        directory: Путь к директории с MD файлами
        config: Конфигурация чанкинга
        output_dir: Директория для сохранения результатов (опционально)
        verbose: Выводить ли подробную информацию
    
    Returns:
        Словарь: {имя_файла: список_чанков}
    """
    md_files = read_markdown_files(directory)
    
    if not md_files:
        print(f"В директории {directory} не найдено MD файлов")
        return {}
    
    chunker = MarkdownChunker(config)
    all_chunks = {}
    
    if verbose:
        print(f"Найдено {len(md_files)} MD файлов в директории: {directory}")
        print("=" * 80)
    
    for filename, content in md_files.items():
        if verbose:
            print(f"\nОбработка файла: {filename}")
            print(f"Исходный размер: {chunker.count_tokens(content)} токенов")
        
        chunks = chunker.chunk(content)
        
        # Добавляем информацию о файле в метаданные каждого чанка
        for chunk in chunks:
            chunk['metadata']['source_file'] = filename
        
        all_chunks[filename] = chunks
        
        if verbose:
            print(f"Создано чанков: {len(chunks)}")
            print(f"Средний размер чанка: {sum(c['tokens'] for c in chunks) / len(chunks):.1f} токенов")
    
    # Сохранение результатов, если указана выходная директория
    if output_dir:
        save_chunks(all_chunks, output_dir, verbose)
    
    return all_chunks


def save_chunks(
    all_chunks: Dict[str, List[Dict[str, any]]],
    output_dir: str,
    verbose: bool = True
):
    """Сохраняет результаты чанкинга в JSON файлы"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for filename, chunks in all_chunks.items():
        output_file = output_path / f"{Path(filename).stem}_chunks.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        
        if verbose:
            print(f"Сохранено: {output_file}")


def test_chunking():
    """Тестовые примеры использования"""
    
    # Пример Markdown текста для тестирования
    sample_markdown = """
# Введение в машинное обучение

Машинное обучение — это подраздел искусственного интеллекта, который фокусируется на создании алгоритмов, способных обучаться на данных.

## Основные типы обучения

### Обучение с учителем
Обучение с учителем использует размеченные данные для обучения модели.

### Обучение без учителя
Обучение без учителя работает с неразмеченными данными.

## Примеры алгоритмов

| Алгоритм | Тип | Применение |
|----------|-----|------------|
| Линейная регрессия | С учителем | Прогнозирование |
| K-means | Без учителя | Кластеризация |
| Нейронные сети | С учителем | Распознавание образов |

## Список преимуществ

- Автоматизация процессов
- Улучшение точности прогнозов
- Масштабируемость решений

## Заключение

Машинное обучение продолжает развиваться и находить новые применения в различных областях.
"""
    
    print("=" * 80)
    print("ТЕСТ 1: Фиксированный чанкинг (400 токенов, overlap 50)")
    print("=" * 80)
    
    config1 = ChunkConfig(
        chunk_size=400,
        overlap=50,
        mode="factual",
        preserve_markdown=False
    )
    chunker1 = MarkdownChunker(config1)
    chunks1 = chunker1.chunk(sample_markdown)
    
    for i, chunk in enumerate(chunks1):
        print(f"\nЧанк {i + 1}:")
        print(f"Токенов: {chunk['tokens']}")
        print(f"Текст (первые 200 символов): {chunk['text'][:200]}...")
    
    print("\n" + "=" * 80)
    print("ТЕСТ 2: Чанкинг с сохранением структуры Markdown (512 токенов, overlap 100)")
    print("=" * 80)
    
    config2 = ChunkConfig(
        chunk_size=512,
        overlap=100,
        mode="factual",
        preserve_markdown=True
    )
    chunker2 = MarkdownChunker(config2)
    chunks2 = chunker2.chunk(sample_markdown)
    
    for i, chunk in enumerate(chunks2):
        print(f"\nЧанк {i + 1}:")
        print(f"Токенов: {chunk['tokens']}")
        print(f"Элементы: {chunk['metadata'].get('elements', ['N/A'])}")
        print(f"Текст (первые 200 символов): {chunk['text'][:200]}...")
    
    print("\n" + "=" * 80)
    print("ТЕСТ 3: Аналитический режим (1k+ токенов)")
    print("=" * 80)
    
    config3 = ChunkConfig(
        chunk_size=1200,
        overlap=100,
        mode="analytical",
        preserve_markdown=True
    )
    chunker3 = MarkdownChunker(config3)
    chunks3 = chunker3.chunk(sample_markdown)
    
    for i, chunk in enumerate(chunks3):
        print(f"\nЧанк {i + 1}:")
        print(f"Токенов: {chunk['tokens']}")
        print(f"Элементы: {chunk['metadata'].get('elements', ['N/A'])}")
        print(f"Текст (первые 200 символов): {chunk['text'][:200]}...")
    
    print("\n" + "=" * 80)
    print("СТАТИСТИКА")
    print("=" * 80)
    print(f"Исходный текст: {chunker1.count_tokens(sample_markdown)} токенов")
    print(f"Фиксированный чанкинг: {len(chunks1)} чанков")
    print(f"Структурированный чанкинг: {len(chunks2)} чанков")
    print(f"Аналитический режим: {len(chunks3)} чанков")


def main():
    """Основная функция с поддержкой аргументов командной строки"""
    parser = argparse.ArgumentParser(
        description="Чанкинг Markdown файлов для RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:
  # Обработать все MD файлы из папки
  python test.py --input-dir ./docs
  
  # С настройками чанкинга
  python test.py --input-dir ./docs --chunk-size 512 --overlap 100
  
  # Аналитический режим с сохранением результатов
  python test.py --input-dir ./docs --mode analytical --output-dir ./chunks
        """
    )
    
    parser.add_argument(
        '--input-dir',
        type=str,
        help='Путь к директории с MD файлами'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Директория для сохранения результатов чанкинга (JSON файлы)'
    )
    
    parser.add_argument(
        '--chunk-size',
        type=int,
        default=512,
        help='Размер чанка в токенах (по умолчанию: 512)'
    )
    
    parser.add_argument(
        '--overlap',
        type=int,
        default=50,
        help='Перекрытие между чанками в токенах (по умолчанию: 50)'
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        choices=['factual', 'analytical'],
        default='factual',
        help='Режим работы: factual (256-512 токенов) или analytical (1k+)'
    )
    
    parser.add_argument(
        '--no-markdown-structure',
        action='store_true',
        help='Отключить сохранение структуры Markdown (использовать фиксированный чанкинг)'
    )
    
    parser.add_argument(
        '--test',
        action='store_true',
        help='Запустить тестовые примеры вместо обработки файлов'
    )
    
    args = parser.parse_args()
    
    # Если указан флаг --test, запускаем тесты
    if args.test:
        test_chunking()
        return
    
    # Если не указана директория, показываем помощь
    if not args.input_dir:
        parser.print_help()
        print("\n" + "=" * 80)
        print("ОШИБКА: Не указана директория с MD файлами")
        print("Используйте --input-dir для указания папки с файлами")
        print("Или --test для запуска тестовых примеров")
        return
    
    # Создаем конфигурацию
    config = ChunkConfig(
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        mode=args.mode,
        preserve_markdown=not args.no_markdown_structure
    )
    
    # Обрабатываем директорию
    try:
        all_chunks = process_directory(
            directory=args.input_dir,
            config=config,
            output_dir=args.output_dir,
            verbose=True
        )
        
        # Итоговая статистика
        total_chunks = sum(len(chunks) for chunks in all_chunks.values())
        print("\n" + "=" * 80)
        print("ИТОГОВАЯ СТАТИСТИКА")
        print("=" * 80)
        print(f"Обработано файлов: {len(all_chunks)}")
        print(f"Всего создано чанков: {total_chunks}")
        if total_chunks > 0:
            avg_chunks = total_chunks / len(all_chunks)
            print(f"Среднее чанков на файл: {avg_chunks:.1f}")
        
    except Exception as e:
        print(f"Ошибка: {e}")
        return 1


if __name__ == "__main__":
    main()

