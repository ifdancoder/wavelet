"""
Модуль для загрузки и предобработки пульсовых сигналов.
"""

import numpy as np
import struct
import os
from typing import List, Tuple, Dict, Optional
from pathlib import Path


class SignalLoader:
    """
    Класс для загрузки двоичных файлов с пульсовыми сигналами.
    """

    def __init__(self, config):
        """
        Инициализация загрузчика сигналов.

        Parameters:
        -----------
        config : Config
            Конфигурация программы
        """
        self.config = config
        self.sampling_rate = config.SAMPLING_RATE

    def load_binary_file(self, file_path: str) -> np.ndarray:
        """
        Загрузка сигнала из двоичного двухбайтового файла.

        Parameters:
        -----------
        file_path : str
            Путь к файлу

        Returns:
        --------
        np.ndarray
            Массив значений сигнала
        """
        try:
            signal = open(file_path,'br')
            signal = np.array(struct.unpack('10000H', signal.read()))

            # Нормализация сигнала (опционально)
            if self.config.NORMALIZE_SIGNALS:
                signal = (signal - np.mean(signal)) / np.std(signal)

            return signal

        except Exception as e:
            print(f"Ошибка при чтении файла {file_path}: {str(e)}")
            raise

    def load_all_signals(self) -> Tuple[List[np.ndarray], List[str]]:
        """
        Загрузка всех сигналов выборки.

        Returns:
        --------
        Tuple[List[np.ndarray], List[str], List[Dict]]
            Список сигналов, список полов, список метаданных
        """
        signals = []
        genders = []

        for root, dirs, files in os.walk(self.config.INPUT_DIR):
            for file in files:
                signal = self.load_binary_file(os.path.join(root, file))
                signals.append(signal)
                gender = 'male' if (str(file).startswith('m') or str(file).startswith('M')) else 'female'
                genders.append(gender)

        return signals, genders