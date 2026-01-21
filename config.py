"""
Модуль конфигурации программы.
"""

import os
from pathlib import Path


class Config:
    """
    Класс конфигурации программы.
    """

    def __init__(self):
        """
        Инициализация конфигурации.
        """

        # Базисные вейвлеты (K различных)
        self.WAVELETS = [
            'db1',  # Вейвлет Добеши 1 (Haar)
            'db4',  # Вейвлет Добеши 4
            'sym5',  # Симлет 5
            'coif3',  # Койфлет 3
            'bior2.4',  # Биортогональный вейвлет 2.4
            'rbio3.5',  # Обратный биортогональный вейвлет
            'dmey'  # Дискретный вейвлет Мейера
        ]

        # Параметры ДВП
        self.SAMPLING_RATE = 100

        # Пути
        self.INPUT_DIR = 'test_signals'
        self.OUTPUT_DIR = 'wavelet_spectrograms'

    def _create_directories(self) -> None:
        """
        Создание необходимых каталогов.
        """
        os.makedirs(self.INPUT_DIR, exist_ok=True)
        os.makedirs(self.OUTPUT_DIR, exist_ok=True)

    def get_wavelet_families(self) -> list:
        """
        Получение списка семейств вейвлетов, доступных в PyWavelets.

        Returns:
        --------
        list
            Список семейств вейвлетов
        """
        import pywt
        return pywt.families()

    def validate_config(self) -> bool:
        """
        Проверка корректности конфигурации.

        Returns:
        --------
        bool
            True если конфигурация корректна
        """
        try:
            import pywt

            # Проверка наличия всех указанных вейвлетов
            available_wavelets = []
            for family in pywt.families():
                available_wavelets.extend(pywt.wavelist(family))

            for wavelet in self.WAVELETS:
                if wavelet not in available_wavelets:
                    print(f"Предупреждение: вейвлет {wavelet} не найден в PyWavelets")
                    return False

            # Проверка параметров
            if self.N <= 0:
                print("Ошибка: N должно быть положительным")
                return False

            if self.SAMPLING_RATE <= 0:
                print("Ошибка: частота дискретизации должна быть положительной")
                return False

            if self.SIGNAL_LENGTH <= 0:
                print("Ошибка: длина сигнала должна быть положительной")
                return False

            return True

        except ImportError:
            print("Ошибка: PyWavelets не установлена")
            return False