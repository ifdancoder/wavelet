"""
Модуль для выполнения дискретного вейвлет-преобразования.
"""

import numpy as np
import pywt
from typing import List, Tuple, Dict


class WaveletProcessor:
    """
    Класс для выполнения дискретного вейвлет-преобразования.
    """

    def __init__(self, config):
        """
        Инициализация процессора вейвлетов.

        Parameters:
        -----------
        config : Config
            Конфигурация программы
        """
        self.config = config

    def compute_wavelet_transform(self, signal: np.ndarray,
                                  wavelet: str) -> List[np.ndarray]:
        """
        Вычисление дискретного вейвлет-преобразования.

        Parameters:
        -----------
        signal : np.ndarray
            Входной сигнал
        wavelet : str
            Имя базисного вейвлета

        Returns:
        --------
        List[np.ndarray]
            Список коэффициентов ДВП
        """
        try:
            # Определение максимально возможного уровня декомпозиции
            max_possible_level = pywt.dwt_max_level(len(signal),
                                                    pywt.Wavelet(wavelet).dec_len)

            # Используем минимальный из заданного и возможного уровней
            level = max_possible_level

            if level <= 0:
                level = 1  # минимальный уровень

            # Выполнение многоуровневой декомпозиции
            coeffs = pywt.wavedec(signal, wavelet, level=level)

            return coeffs

        except Exception as e:
            print(f"Ошибка при вычислении ДВП с вейвлетом {wavelet}: {str(e)}")
            # Возвращаем простую декомпозицию с минимальным уровнем
            return pywt.wavedec(signal, wavelet, level=1)

    def compute_spectrogram_matrix(self, coeffs: List[np.ndarray]) -> np.ndarray:
        """
        Построение матрицы спектрограммы из коэффициентов ДВП.

        Parameters:
        -----------
        coeffs : List[np.ndarray]
            Коэффициенты ДВП

        Returns:
        --------
        np.ndarray
            Матрица спектрограммы
        """
        # Определение размеров матрицы
        max_len = max(len(c) for c in coeffs)
        n_levels = len(coeffs)

        # Создание матрицы
        spectrogram = np.zeros((n_levels, max_len))

        # Заполнение матрицы (дополнение нулями при необходимости)
        for i, c in enumerate(coeffs):
            spectrogram[i, :len(c)] = c

        return spectrogram

    def get_wavelet_family_info(self) -> Dict:
        """
        Получение информации о доступных вейвлетах в PyWavelets.

        Returns:
        --------
        Dict
            Информация о вейвлетах
        """
        families = pywt.families()
        wavelet_info = {}

        for family in families:
            wavelet_info[family] = pywt.wavelist(family)

        return wavelet_info

    def analyze_wavelet_properties(self, wavelet_name: str) -> Dict:
        """
        Анализ свойств указанного вейвлета.

        Parameters:
        -----------
        wavelet_name : str
            Имя вейвлета

        Returns:
        --------
        Dict
            Свойства вейвлета
        """
        try:
            wavelet = pywt.Wavelet(wavelet_name)

            properties = {
                'name': wavelet_name,
                'family': wavelet.family_name,
                'orthogonal': wavelet.orthogonal,
                'biorthogonal': wavelet.biorthogonal,
                'symmetry': wavelet.symmetry,
                'vanishing_moments': wavelet.vanishing_moments,
                'support_width': wavelet.dec_len,
                'dec_lo': wavelet.dec_lo,
                'dec_hi': wavelet.dec_hi
            }

            return properties

        except Exception as e:
            print(f"Ошибка при анализе вейвлета {wavelet_name}: {str(e)}")
            return {}