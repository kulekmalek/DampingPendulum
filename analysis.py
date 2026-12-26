import numpy as np
import matplotlib.pyplot as plt
import re
from pathlib import Path

FILES = {
    "Свободные колебания": "free.txt",
    "Мыло 100%": "damper1.txt",
    "Мыльный раствор 50%": "damper2.txt",
    "Вода": "damper3.txt",
}

OMEGA0 = 3.21
OUTPUT = Path("results")


def load_data(filename):
    t, x = [], []

    with open(filename, "r", encoding="utf-8-sig") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            parts = re.split(r"[;\s]+", line)
            if len(parts) < 2:
                continue

            try:
                t.append(float(parts[0].replace(",", ".")))
                x.append(float(parts[1].replace(",", ".")))
            except ValueError:
                continue

    t = np.array(t)
    x = np.array(x)
    order = np.argsort(t)
    return t[order], x[order] * 100


def fit_envelope(t, x):
    center = np.mean(x[-max(5, len(x) // 5):])
    amplitude = np.abs(x - center)

    peaks = np.where(
        (amplitude[1:-1] > amplitude[:-2]) &
        (amplitude[1:-1] >= amplitude[2:])
    )[0] + 1

    peaks = peaks[amplitude[peaks] >= 0.05 * np.max(amplitude)]

    min_distance = 0.7 * np.pi / OMEGA0
    selected = []
    for peak in peaks:
        if not selected or t[peak] - t[selected[-1]] >= min_distance:
            selected.append(peak)
        elif amplitude[peak] > amplitude[selected[-1]]:
            selected[-1] = peak

    peaks = np.array(selected, dtype=int)
    if len(peaks) < 2:
        raise ValueError("Недостаточно пиков для расчёта коэффициента затухания")

    peak_time = t[peaks]
    peak_amplitude = amplitude[peaks]
    slope, intercept = np.polyfit(
        peak_time - peak_time[0], np.log(peak_amplitude), 1
    )
    beta = -slope

    if len(peak_time) >= 2:
        T = float(np.mean(np.diff(peak_time)))
    else:
        T = 2 * np.pi / OMEGA0
    delta = beta * T

    fitted_amplitude = np.exp(intercept - beta * (t - peak_time[0]))
    mask = t >= peak_time[0]
    upper = center + fitted_amplitude
    lower = center - fitted_amplitude

    return center, beta, T, delta, upper, lower, mask


data = {}
results = {}

for name, filename in FILES.items():
    t, x = load_data(filename)
    mask = (t >= 0) & (t <= 10)
    t, x = t[mask], x[mask]

    center, beta, T, delta, upper, lower, envelope_mask = fit_envelope(t, x)
    data[name] = (t, x, upper, lower, envelope_mask)
    results[name] = {"beta": beta, "T": T, "delta": delta}


def make_plot(names, title, filename, xlim=(0, 7), figsize=(13, 6), zoom_y=False):
    fig, ax = plt.subplots(figsize=figsize)
    visible_values = []

    for name in names:
        t, x, upper, lower, envelope_mask = data[name]
        line, = ax.plot(t, x, linewidth=1.3, label=name)
        ax.plot(
            t[envelope_mask], upper[envelope_mask], "--",
            color=line.get_color(), linewidth=1,
            label=f"Огибающая: {name}"
        )
        ax.plot(
            t[envelope_mask], lower[envelope_mask], "--",
            color=line.get_color(), linewidth=1,
            label="_nolegend_"
        )

        if zoom_y:
            visible = (t >= xlim[0]) & (t <= xlim[1])
            visible_envelope = visible & envelope_mask
            visible_values.extend(x[visible].tolist())
            visible_values.extend(upper[visible_envelope].tolist())
            visible_values.extend(lower[visible_envelope].tolist())

    ax.set_title(title)
    ax.set_xlabel("Время, с")
    ax.set_ylabel("Смещение по горизонтальной оси, см")
    ax.set_xlim(*xlim)
    ax.grid(True, alpha=0.3)
    ax.legend()

    if zoom_y and visible_values:
        y_min = min(visible_values)
        y_max = max(visible_values)
        padding = 0.12 * (y_max - y_min)
        if padding == 0:
            padding = 0.01
        ax.set_ylim(y_min - padding, y_max + padding)

    fig.tight_layout()
    fig.savefig(OUTPUT / filename, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)


OUTPUT.mkdir(exist_ok=True)

make_plot(
    ["Свободные колебания", "Мыло 100%"],
    "Свободные колебания и демпфер с жидким мылом, их огибающие",
    "01_free_vs_damper1.png",
)

make_plot(
    ["Мыло 100%", "Мыльный раствор 50%", "Вода"],
    "Сравнение эффективности трех демпферов разной вязкости",
    "02_dampers_comparison.png",
)

make_plot(
    ["Свободные колебания", "Мыло 100%", "Мыльный раствор 50%", "Вода"],
    "Все эксперименты",
    "03_all_experiments.png",
)

make_plot(
    ["Мыло 100%", "Мыльный раствор 50%", "Вода"],
    "Поздняя стадия затухания (7-8 период)",
    "04_dampers_zoom_3.5_5.5.png",
    xlim=(3.5, 5.5),
    figsize=(16, 8),
    zoom_y=True,
)

with open(OUTPUT / "damping_coefficients.txt", "w", encoding="utf-8") as file:
    file.write("Огибающая: A(t) = A0 * exp(-beta * (t - t0))\n")
    file.write("Логарифмический декремент: delta = beta * T\n\n")
    file.write(f"{'Режим':<25} {'beta, 1/s':>10} {'T, s':>8} {'delta':>8}\n")
    for name, r in results.items():
        file.write(
            f"{name:<25} {r['beta']:>10.4f} {r['T']:>8.4f} {r['delta']:>8.4f}\n"
        )

    file.write("\nExperimental parameters:\n")
    file.write("Fрез = 0.566 N\n")
    file.write("gэфф = (8.71 ± 0.02) m/s^2\n")
    file.write("ω = (8.51 ± 0.06) rad/s\n")
    file.write("L = (0.121 ± 0.002) m\n")
    file.write("k = (4.72 ± 0.04) N/m\n")
    file.write("ω0 = (3.21 ± 0.01) rad/s\n")

print("Four graphs and the coefficient file were saved in the results/ folder.")