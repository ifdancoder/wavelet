"""
Основной модуль программы для построения вейвлет-спектров пульсовых сигналов.
Автор: [Ваше имя]
Дата: [Дата]
"""

import os
import sys
import numpy as np
import pywt
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import struct

# Импорт собственных модулей
from signal_loader import SignalLoader
from wavelet_processor import WaveletProcessor
from visualizer import SpectrogramVisualizer
from config import Config


class WaveletSpectrogramGenerator:
    """
    Основной класс для генерации вейвлет-спектрограмм пульсовых сигналов.
    """

    def __init__(self, config: Config):
        """
        Инициализация генератора спектрограмм.

        Parameters:
        -----------
        config : Config
            Конфигурация программы
        """
        self.config = config
        self.signal_loader = SignalLoader(config)
        self.wavelet_processor = WaveletProcessor(config)
        self.visualizer = SpectrogramVisualizer(config)

        # Создание выходных каталогов
        self._create_output_directories()

    def _create_output_directories(self) -> None:
        """
        Создание структуры выходных каталогов.
        """
        for wavelet in self.config.WAVELETS:
            wavelet_dir = os.path.join(self.config.OUTPUT_DIR, wavelet)
            os.makedirs(wavelet_dir, exist_ok=True)

            # Подкаталоги по полу
            os.makedirs(os.path.join(wavelet_dir, 'male'), exist_ok=True)
            os.makedirs(os.path.join(wavelet_dir, 'female'), exist_ok=True)

    def process_all_signals(self) -> None:
        """
        Обработка всех сигналов в выборке.
        """
        print(f"Начало обработки сигналов...")

        # Загрузка сигналов и метаданных
        signals, genders = self.signal_loader.load_all_signals()

        # Обработка каждого сигнала
        for i in range(len(signals)):
            signal = signals[i]
            gender = genders[i] if i < len(genders) else 'unknown'

            print(f"Обработка сигнала {i+1}/{len(signals)} "
                  f"(пол: {gender})...")

            self.process_single_signal(signal, gender, i)

        print("Обработка всех сигналов завершена!")

    def process_single_signal(self, signal: np.ndarray, gender: str,
                             signal_id: int) -> None:
        """
        Обработка одного сигнала.

        Parameters:
        -----------
        signal : np.ndarray
            Пульсовой сигнал
        gender : str
            Пол носителя сигнала ('male' или 'female')
        signal_id : int
            Идентификатор сигнала
        """
        # Вычисление вейвлет-спектрограмм для каждого базисного вейвлета
        for wavelet in self.config.WAVELETS:
            # Вычисление коэффициентов ДВП
            coeffs = self.wavelet_processor.compute_wavelet_transform(signal, wavelet)

            # Построение спектрограммы
            fig = self.visualizer.create_spectrogram(signal, coeffs, wavelet, signal_id, gender)

            # Сохранение спектрограммы
            output_path = os.path.join(
                self.config.OUTPUT_DIR,
                wavelet,
                gender,
                f'signal_{signal_id:04d}_{wavelet}.png'
            )
            fig.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close(fig)

            # Сохранение коэффициентов (опционально)
            if self.config.SAVE_COEFFICIENTS:
                coeffs_path = os.path.join(
                    self.config.OUTPUT_DIR,
                    wavelet,
                    gender,
                    f'signal_{signal_id:04d}_{wavelet}_coeffs.npy'
                )
                np.save(coeffs_path, coeffs)


def main():
    """
    Основная функция программы.
    """
    try:
        # Загрузка конфигурации
        config = Config()

        # Проверка доступности библиотек
        try:
            import pywt
            print("PyWavelets успешно импортирована")
        except ImportError:
            print("Ошибка: Библиотека PyWavelets не установлена!")
            print("Установите её командой: pip install PyWavelets")
            sys.exit(1)

        # Создание и запуск генератора спектрограмм
        generator = WaveletSpectrogramGenerator(config)
        generator.process_all_signals()

        print(f"\nРезультаты сохранены в каталоге: {config.OUTPUT_DIR}")

    except Exception as e:
        print(f"Произошла ошибка: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()