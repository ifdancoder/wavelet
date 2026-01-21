"""
Модуль для загрузки и предобработки пульсовых сигналов.
"""

import numpy as np
import struct
import os
from typing import List

from config import Config


class SignalLoader:
    """
    Класс для загрузки двоичных файлов с пульсовыми сигналами.
    """

    def __init__(self, config: Config):
        """
        Инициализация загрузчика сигналов.

        Parameters:
        -----------
        config : Config
            Конфигурация программы
        """
        self.config = config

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
            F = open(file_path, 'br')
            signal = np.array(struct.unpack('10000H', F.read()))
            return signal

        except Exception as e:
            print(f"Ошибка при чтении файла {file_path}: {str(e)}")
            raise

    def load_all_signals(self) -> List[np.ndarray]:
        """
        Загрузка всех сигналов выборки.

        Returns:
        --------
        Tuple[List[np.ndarray], List[str], List[Dict]]
            Список сигналов, список полов, список метаданных
        """
        signals = []
        for root, dirs, files in os.walk(self.config.INPUT_DIR):
            for file in files:
                signal = self.load_binary_file(os.path.join(root, file))
                signals.append(signal)

        return signals