"""
Модуль для визуализации вейвлет-спектрограмм.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import matplotlib.cm as cm
from typing import List, Dict
import pywt


class SpectrogramVisualizer:
    """
    Класс для создания визуализаций вейвлет-спектрограмм.
    """

    def __init__(self, config):
        """
        Инициализация визуализатора.

        Parameters:
        -----------
        config : Config
            Конфигурация программы
        """
        self.config = config
        self.sampling_rate = config.SAMPLING_RATE

        # Настройка стиля графиков
        plt.style.use('seaborn-v0_8-darkgrid')

    def create_spectrogram(self, signal: np.ndarray, coeffs: List[np.ndarray],
                          wavelet: str, signal_id: int, gender: str) -> Figure:
        """
        Создание вейвлет-спектрограммы.

        Parameters:
        -----------
        signal : np.ndarray
            Исходный сигнал
        coeffs : List[np.ndarray]
            Коэффициенты ДВП
        wavelet : str
            Имя базисного вейвлета
        signal_id : int
            Идентификатор сигнала
        gender : str
            Пол носителя сигнала

        Returns:
        --------
        Figure
            Объект рисунка matplotlib
        """
        # Создание фигуры с несколькими субплогами
        fig = plt.figure(figsize=(14, 10))

        # 1. Исходный сигнал
        ax1 = plt.subplot(3, 1, 1)
        self._plot_original_signal(signal, ax1, signal_id)

        # 2. Вейвлет-спектрограмма
        ax2 = plt.subplot(3, 1, (2, 3))
        self._plot_wavelet_spectrogram(coeffs, wavelet, ax2)

        # Настройка общего вида
        title = (f'Вейвлет-спектрограмма сигнала {signal_id} | '
                f'Вейвлет: {wavelet} | Пол: {gender}')

        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()

        return fig

    def _plot_original_signal(self, signal: np.ndarray,
                             ax: plt.Axes, signal_id: int) -> None:
        """
        Построение исходного сигнала.

        Parameters:
        -----------
        signal : np.ndarray
            Исходный сигнал
        ax : plt.Axes
            Ось для построения
        signal_id : int
            Идентификатор сигнала
        """
        # Построение временного ряда
        time = np.arange(len(signal)) / self.sampling_rate
        ax.plot(time, signal, linewidth=1.5, color='blue', alpha=0.7)

        ax.set_xlabel('Время, с', fontsize=10)
        ax.set_ylabel('Амплитуда', fontsize=10)
        ax.set_title(f'Исходный сигнал {signal_id}', fontsize=12)
        ax.grid(True, alpha=0.3)

        # Добавление метаданных
        info_text = f"Длина: {len(signal)} отсчетов\n"
        info_text += f"Частота дискретизации: {self.sampling_rate} Гц\n"
        info_text += f"Длительность: {len(signal)/self.sampling_rate:.2f} с"

        ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
                verticalalignment='top', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # Установка пределов по оси X
        ax.set_xlim(0, time[-1])

        # Автоматическое масштабирование по оси Y с небольшим запасом
        y_min, y_max = np.min(signal), np.max(signal)
        y_range = y_max - y_min
        if y_range > 0:
            ax.set_ylim(y_min - 0.1*y_range, y_max + 0.1*y_range)

    def _plot_wavelet_spectrogram(self, coeffs: List[np.ndarray],
                                 wavelet: str, ax: plt.Axes) -> None:
        """
        Построение вейвлет-спектрограммы.

        Parameters:
        -----------
        coeffs : List[np.ndarray]
            Коэффициенты ДВП
        wavelet : str
            Имя базисного вейвлета
        ax : plt.Axes
            Ось для построения
        """
        if not coeffs:
            ax.text(0.5, 0.5, 'Нет данных для отображения',
                   horizontalalignment='center', verticalalignment='center',
                   transform=ax.transAxes, fontsize=12)
            return

        # Подготовка матрицы для спектрограммы
        n_levels = len(coeffs)
        max_len = max(len(c) for c in coeffs)

        # Создание матрицы спектрограммы
        spectrogram = np.zeros((n_levels, max_len))
        for i, c in enumerate(coeffs):
            # Используем абсолютные значения и логарифмическую шкалу для лучшей визуализации
            abs_coeff = np.abs(c)
            # Добавляем небольшое значение чтобы избежать log(0)
            spectrogram[i, :len(c)] = np.log1p(abs_coeff)

        # Построение спектрограммы
        im = ax.imshow(spectrogram, aspect='auto', cmap='viridis',
                      interpolation='bilinear', origin='lower',
                      extent=[0, max_len, 0, n_levels])

        # Настройка осей
        ax.set_xlabel('Время (отсчеты)', fontsize=10)
        ax.set_ylabel('Уровень декомпозиции', fontsize=10)
        ax.set_title(f'Вейвлет-спектрограмма (вейвлет: {wavelet})', fontsize=12)

        # Добавление цветовой шкалы
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('log(1 + |коэффициент|)', fontsize=10)

        # Подписи уровней декомпозиции
        level_labels = []
        for i in range(n_levels):
            if i == 0:
                level_labels.append(f'A{n_levels-1}')
            else:
                level_labels.append(f'D{n_levels-i}')

        ax.set_yticks(np.arange(n_levels) + 0.5)
        ax.set_yticklabels(level_labels)

        # Добавление сетки
        ax.grid(True, alpha=0.3, which='both', linestyle='--')

    def plot_coefficients_details(self, coeffs: List[np.ndarray],
                                 wavelet: str, signal_id: int) -> Figure:
        """
        Детализированное отображение коэффициентов ДВП.

        Parameters:
        -----------
        coeffs : List[np.ndarray]
            Коэффициенты ДВП
        wavelet : str
            Имя базисного вейвлета
        signal_id : int
            Идентификатор сигнала

        Returns:
        --------
        Figure
            Объект рисунка matplotlib
        """
        fig, axes = plt.subplots(len(coeffs), 1, figsize=(12, 3*len(coeffs)))

        if len(coeffs) == 1:
            axes = [axes]

        for i, (coeff, ax) in enumerate(zip(coeffs, axes)):
            ax.plot(coeff, linewidth=1.5, color='darkblue')
            level_name = 'Приближение' if i == 0 else f'Детализация {len(coeffs)-i}'
            ax.set_title(f'{level_name} (уровень {i}), длина: {len(coeff)}', fontsize=11)
            ax.set_xlabel('Отсчеты', fontsize=9)
            ax.set_ylabel('Амплитуда', fontsize=9)
            ax.grid(True, alpha=0.3)

            # Добавление статистики
            stats_text = f"Мин: {coeff.min():.4f}, Макс: {coeff.max():.4f}\n"
            stats_text += f"Среднее: {coeff.mean():.4f}, СКО: {coeff.std():.4f}"
            ax.text(0.02, 0.95, stats_text, transform=ax.transAxes,
                   verticalalignment='top', fontsize=8,
                   bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))

        plt.suptitle(f'Детализация коэффициентов ДВП | Сигнал {signal_id} | '
                    f'Вейвлет: {wavelet}', fontsize=14, fontweight='bold')
        plt.tight_layout()

        return fig