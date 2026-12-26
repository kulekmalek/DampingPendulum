import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

M = 0.4579
m = 0.065
k1 = 33.2
k2 = 4.72
c1 = 0.484


def read_data(filename):
    t, x = [], []

    with open(filename, encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.replace(",", ".").split()

            try:
                t.append(float(parts[0]))
                x.append(float(parts[1]))
            except (ValueError, IndexError):
                continue

    return np.array(t), np.array(x)


def model(t, y, c2):
    x1, v1, x2, v2 = y

    a1 = (-k1*x1 - c1*v1 + k2*(x2-x1)) / M
    a2 = (-k2*(x2-x1) - c2*v2) / m

    return [v1, a1, v2, a2]


def fit_damper(t, x):
    t = t - t[0]

    def calculate(params):
        c2, x10, v10, x20, v20, offset = params

        sol = solve_ivp(
            model,
            (0, t[-1]),
            [x10, v10, x20, v20],
            args=(c2,),
            t_eval=t,
            rtol=1e-7,
            atol=1e-9
        )

        return sol.y[0] + offset

    def residuals(params):
        return calculate(params) - x

    offset = np.mean(x[-10:])

    results = [
        least_squares(
            residuals,
            [guess, x[0]-offset, 0, 0, 0, offset],
            bounds=(
                [0, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf],
                [np.inf]*6
            )
        )
        for guess in [0.01, 0.1, 0.5, 1.0]
    ]

    result = min(results, key=lambda r: r.cost)

    return result.x[0], calculate(result.x)


fig, axes = plt.subplots(3, 1, figsize=(10, 10))

for i, ax in enumerate(axes, start=1):
    filename = f"damper{i}.txt"

    t, x = read_data(filename)
    t = t - t[0]

    c2, x_model = fit_damper(t, x)

    rmse = np.sqrt(np.mean((x_model - x)**2))

    print(f"{filename}: c2 = {c2:.4f} кг/с")
    print(f"Среднеквадратичное отклонение: {rmse*1000:.2f} мм")

    ax.plot(t, x, label="Эксперимент")
    ax.plot(t, x_model, "--", label="Теория")

    ax.set_title(f"Демпфер {i}: c2 = {c2:.4f} кг/с")
    ax.set_xlabel("Время, с")
    ax.set_ylabel("Смещение, м")
    ax.grid()
    ax.legend()

plt.tight_layout()
plt.show()