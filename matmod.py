import argparse
from pathlib import Path
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp

G = Path(__file__).resolve().parent / "results"
B, A, T, K, P = "#245886", "#bb512d", "#167b72", "#2d3441", "#796197"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.grid": True, "grid.alpha": 0.18, "axes.axisbelow": True})

def fig(n=1, m=1, size=(7.6, 3), **kwargs):
    return plt.subplots(n, m, figsize=size, layout="constrained", **kwargs)

def save(figure, key):
    figure.savefig(G / (key + ".png"), dpi=260)
    plt.close(figure)

def out(key, values):
    path = G / (key + ".json")
    path.write_text(json.dumps(values, default=lambda x: x.tolist(),
                               ensure_ascii=False, indent=2), encoding="utf-8")
    print("Результаты:", path)

def leg(ax, **kwargs):
    return ax.legend(framealpha=0.9, edgecolor="none", **kwargs)


# ========================================================================
# Лабораторная № 1. Частично упругое столкновение. Вариант 4.
# Массы 2 и 1 кг, начальная скорость второго шара −1 м/с. Из энергии относительного движения вычитаем выделившееся тепло.

def lab1():
    def velocities(u):
        """Возвращает скорости шаров после удара при заданной начальной скорости первого шара."""
        p = 2 * u - 1
        v = p / 3
        energy = u * u + 0.5
        g = np.sqrt((u + 1) ** 2 - 0.3 * energy)
        return (v - g / 3, v + 2 * g / 3)
    u = np.linspace(0.5, 4, 300)
    v, w = velocities(u)
    f, ax = fig(size=(7.65, 3.2))
    for ys, color, style, label in [(u * u, B, '--', 'Шар 1, до'), (v * v, B, '-', 'Шар 1, после'), (np.full_like(u, 0.5), A, '--', 'Шар 2, до'), (0.5 * w * w, A, '-', 'Шар 2, после')]:
        ax.plot(u, ys, style, color=color, label=label)
    ax.set(xlabel='Начальная скорость первого шара, м/с', ylabel='Кинетическая энергия, Дж',
            title='Распределение энергии между шарами')
    leg(ax, ncol=2)
    save(f, '1')
    v1, v2 = velocities(2.0)
    out('1', dict(v1=v1, v2=v2, energy_before=4.5, energy_after=v1 ** 2 + 0.5 * v2 ** 2))
    print('Скорости после удара (м/с):', v1, v2)


# ========================================================================
# Лабораторная № 2. Динамические системы. Вариант 26.
# Строим ветви бифуркации, исследуем якобиан в точках равновесия и вычисляем множители дискретного отображения.

def lab2():
    f, ax = fig(size=(7.6, 2.8))
    p = np.linspace(1, 5, 450)
    ax.plot(p, -2 - np.sqrt(p - 1), color=T, label='Устойчивое равновесие')
    ax.plot(p, -2 + np.sqrt(p - 1), '--', color=A, label='Неустойчивое равновесие')
    ax.scatter([1], [-2], marker='D', color=K, label='Седло-узел', zorder=4)
    ax.set(xlim=(-0.1, 5), xlabel='Параметр p', ylabel='Равновесное значение y',
            title='Ветви равновесий непрерывной системы')
    leg(ax)
    save(f, '2a')
    f = plt.figure(figsize=(7.5, 3.6))
    f.subplots_adjust(left=0.05, right=0.93, bottom=0.24, top=0.92, wspace=0.21)
    ax = f.add_subplot(121, projection='3d')
    pts = np.array([[-1, -1, -1], [-1, 1, 1], [1, -1, 1], [1, 1, -1], [0, 0, 0]])
    for xyz, marker, col in zip([pts[:1], pts[1:4], pts[4:]], ['o', '^', 's'], [T, A, B]):
        ax.scatter(*xyz.T, marker=marker, color=col, s=37, depthshade=False)
    ax.set(xlabel='x', ylabel='y', zlabel='z', title='a = 1')
    ax.view_init(19, 33)
    ax.set_box_aspect((1, 1, 1))
    ax.set(xticks=[-1, 0, 1], yticks=[-1, 0, 1], zticks=[-1, 0, 1])
    ax.tick_params(pad=0)
    ax.xaxis.labelpad = -3
    ax.yaxis.labelpad = -3
    ax.zaxis.labelpad = -4
    ax.legend(handles=[Line2D([], [], color=T, marker='o', ls='', label='Сток'), Line2D([], [],
            color=A, marker='^', ls='', label='Седло-фокус'), Line2D([], [], color=B, marker='s',
            ls='', label='Седло-фокус в O')], fontsize=6.9, ncol=2, loc='upper center',
            bbox_to_anchor=(0.49, -0.11), frameon=False)
    ax = f.add_subplot(122, projection='3d')
    for v, col in zip(np.eye(3), [B, T, A]):
        xx = np.outer(np.linspace(-1.25, 1.25), v)
        ax.plot(*xx.T, color=col, lw=2)
    ax.set(xlabel='x', ylabel='y', zlabel='z', title='a = 0')
    ax.view_init(19, 33)
    ax.set_box_aspect((1, 1, 1))
    ax.set(xticks=[-1, 0, 1], yticks=[-1, 0, 1], zticks=[-1, 0, 1])
    ax.tick_params(pad=0)
    ax.xaxis.labelpad = -3
    ax.yaxis.labelpad = -3
    ax.zaxis.labelpad = -4
    ax.legend(handles=[Line2D([], [], color=K, label='Оси равновесий')], fontsize=7,
            loc='upper center', bbox_to_anchor=(0.5, -0.11), frameon=False)
    save(f, '2b')
    f, ax = fig(size=(7.6, 2.9))
    xx = np.linspace(-1.17, 1.22, 350)
    ax.plot(xx, 1 + xx - 2 * xx ** 2, color=B, label='Отображение F(x)')
    ax.plot(xx, xx, '--', color=K, label='Диагональ')
    fixed = np.array([-1, 1]) / np.sqrt(2)
    ax.scatter(fixed, fixed, marker='D', color=A, label='Неустойчивые точки', zorder=3)
    ax.set(xlabel='Текущее значение xₙ', ylabel='Следующее значение xₙ₊₁',
            title='Неподвижные точки квадратичного отображения')
    leg(ax)
    save(f, '2c')
    spectra = {}
    for point in pts:
        x, y, z = point
        jacobian = [[z, 1, x], [y, x, 1], [1, z, y]]
        spectra[str(tuple(map(int, point)))] = [[ev.real, ev.imag] for ev in np.linalg.eigvals(jacobian)]
    out('2', dict(bifurcation={'p': 1, 'y': -2}, equilibria_a1=spectra,
            equilibria_a0='Координатные оси, все точки неустойчивы', fixed_points=fixed,
            multipliers=1 - 4 * fixed))


# ========================================================================
# Лабораторная № 3. Метод Монте-Карло. Вариант 23.
# Четыре витка: r от φ/(2π) до φ/(2π)+0,5. Проверяем случайные оценки полярной квадратурой.

def lab3():
    from scipy.integrate import quad
    L = 4.5
    area_box = (2 * L) ** 2
    tw = 2 * np.pi

    def inside(x, y):
        """Проверяет, лежит ли точка в полосе одного из четырёх витков."""
        radius = np.hypot(x, y)
        q = np.mod(np.arctan2(y, x), tw) / tw
        j = np.floor(radius - q)
        return (j >= 0) & (j < 4) & (radius - q - j <= 0.5)

    def radial(phi):
        """Подынтегральная функция после точного интегрирования по радиусу."""
        s = phi / tw
        return (np.cos(phi) * np.sin(phi)) ** 2 * ((s + 0.5) ** 6 - s ** 6) / 6
    I = quad(radial, 0, 8 * np.pi, epsabs=1e-09, limit=150)[0]
    S = 9 * np.pi
    rng = np.random.default_rng(2303)
    xy = rng.uniform(-L, L, (1000000, 2))
    x, y = xy.T
    hit = inside(x, y)
    weights = hit * x * x * y * y
    rows = []
    for n in [1000, 5000, 20000, 100000, 1000000]:
        h = hit[:n]
        v = weights[:n]
        sh = area_box * h.mean()
        ii = area_box * v.mean()
        rows.append([n, int(h.sum()), sh, abs(sh - S), area_box * h.std(ddof=1) / np.sqrt(n),
                ii, abs(ii - I), area_box * v.std(ddof=1) / np.sqrt(n)])
    out('3', dict(I=I, S=S, columns=['N', 'Попадания', 'Площадь', 'Ошибка площади',
            'SE площади', 'Интеграл', 'Ошибка интеграла', 'SE интеграла'], rows=rows))
    f, axs = fig(1, 2, (7.6, 3.4))
    ax = axs[0]
    take = 2300
    ax.scatter(x[:take][~hit[:take]], y[:take][~hit[:take]], s=2, c='#c1c9ce', label='Вне области')
    ax.scatter(x[:take][hit[:take]], y[:take][hit[:take]], s=3, c=T, label='В области')
    p = np.linspace(0, 8 * np.pi, 1600)
    for off in [0, 0.5]:
        ax.plot((p / tw + off) * np.cos(p), (p / tw + off) * np.sin(p), c=B, lw=0.8)
    ax.plot([0, 0.5], [0, 0], c=B, lw=0.8)
    ax.plot([4, 4.5], [0, 0], c=B, lw=0.8)
    ax.set(title='Четыре витка', xlabel='x', ylabel='y', aspect='equal')
    leg(ax, fontsize=7)
    ax = axs[1]
    d = np.array(rows)
    for j, ref, c, name in [(2, S, B, 'Площадь'), (5, I, A, 'Интеграл')]:
        ax.loglog(d[:, 0], d[:, j + 2] / ref, 'o-', color=c, label=name)
    ax.set(title='Относительная стандартная ошибка', xlabel='Число случайных точек N',
            ylabel='Стандартная ошибка / точное значение')
    leg(ax)
    save(f, '3')


# ========================================================================
# Лабораторная № 4. Блуждания с прилипанием и аффинный аттрактор. Вариант 14.
# Сначала выращиваем кластер на решётке, затем итерируем три аффинных отображения. Размерность оцениваем по числу занятых квадратов.

def lab4():
    from math import cos, sin, pi, ceil
    from matplotlib.colors import ListedColormap
    rng = np.random.default_rng(1404)
    stride = 1601
    mid = stride // 2
    center = mid * stride + mid
    neighbor = np.zeros(stride * stride, dtype=bool)
    taken = np.zeros_like(neighbor)
    offset = np.array([-1, 1, -stride, stride])
    taken[center] = True
    neighbor[center + offset] = True
    walk = np.array([-1, -1, 1, 1, -stride, stride])
    points = [(0, 0)]
    radius = 0.0
    s = 0
    index = None

    def gridcount(pts, scales):
        """Усредняет число занятых ячеек по четырём сдвигам сетки; возвращает также наклон и R²."""
        lo = pts.min(0)
        ns = []
        for eps in scales:
            counts = []
            for dx, dy in [(0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5)]:
                cell = np.floor((pts - lo) / eps + [dx, dy]).astype(np.int64)
                counts.append(len(np.unique(cell[:, 0] * 1000003 + cell[:, 1])))
            ns.append(np.mean(counts))
        xx = np.log(1.0 / np.array(scales))
        yy = np.log(ns)
        m, c = np.polyfit(xx, yy, 1)
        r2 = 1 - np.sum((yy - m * xx - c) ** 2) / np.sum((yy - yy.mean()) ** 2)
        return (ns, m, r2)
    db = []
    plots = []
    for target in [200000, 1200000, 6000000]:
        while s < target:
            steps = walk[rng.integers(6, size=min(100000, target - s))].tolist()
            for delta in steps:
                if index is None:
                    phi = rng.uniform(0, 2 * pi)
                    R = ceil(radius) + 5
                    i = round(R * cos(phi))
                    j = round(R * sin(phi))
                    index = center + i + stride * j
                    kill = (2 * R + 10) ** 2
                index += delta
                if neighbor[index] and (not taken[index]):
                    yy, xx = divmod(index, stride)
                    i = xx - mid
                    j = yy - mid
                    points.append((i, j))
                    taken[index] = True
                    neighbor[index + offset] = True
                    radius = max(radius, (i * i + j * j) ** 0.5)
                    index = None
                else:
                    yy, xx = divmod(index, stride)
                    if (xx - mid) ** 2 + (yy - mid) ** 2 > kill:
                        index = None
            s += len(steps)
        pts = np.array(points)
        scales = [2, 4, 8, 16]
        ns, dim, r2 = gridcount(pts, scales)
        db.append([target, len(pts), radius, scales, ns, dim, r2])
        plots.append(pts)

    def compactnum(v):
        return f'{v:,}'.replace(',', ' ')

    def views(points, labels, name):
        f, axs = fig(1, 3, (7.8, 3.0))
        for i, (ax, p, lab) in enumerate(zip(axs, points, labels)):
            if name == '4a':
                x0, y0 = p.min(0)
                x1, y1 = p.max(0)
                state = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
                state[p[:, 1] - y0, p[:, 0] - x0] = 1
                ax.grid(False)
                ax.imshow(state, extent=(x0 - 0.5, x1 + 0.5, y0 - 0.5, y1 + 0.5),
                        origin='lower', interpolation='nearest', cmap=ListedColormap(['white', T]),
                        vmin=0, vmax=1)
                ax.set_xlim(x0 - 2, x1 + 2)
                ax.set_ylim(y0 - 2, y1 + 2)
                label = 'Занятые узлы'
                color = T
            else:
                ax.scatter(*p.T, s=0.43, c=B, linewidths=0, marker='o')
                ax.set_xlim(pool[:, 0].min() - 7, pool[:, 0].max() + 7)
                ax.set_ylim(pool[:, 1].min() - 7, pool[:, 1].max() + 7)
                label = 'Точки аттрактора'
                color = B
            ax.set(aspect='equal', xlabel='x', ylabel='y', title=lab)
            ax.legend(handles=[Line2D([], [], ls='', marker='s', ms=4, color=color,
                    label=label)], loc='lower right', fontsize=6, edgecolor='none')
        save(f, name)
    views(plots, [compactnum(r[0]) + ' шагов' for r in db], '4a')
    mats = np.array([[[0.8, 0.472], [-0.276, 0.488]], [[0.829, -0.188], [-0.028, -0.692]],
            [[0.489, 0.132], [0.656, -0.288]]])
    vec = np.array([[11.597, -63.817], [35.781, 48.52], [-48.341, 31.238]])
    rng = np.random.default_rng(1414)
    seq = rng.integers(3, size=320100)
    p = np.zeros(2)
    pool = np.empty((len(seq), 2))
    for i, k in enumerate(seq):
        p = mats[k] @ p + vec[k]
        pool[i] = p
    pool = pool[100:]
    width = np.ptp(pool, axis=0).max()
    ifs = []
    plots = []
    for n in [5000, 40000, 320000]:
        pts = pool[:n]
        scales = width / np.array([8, 12, 16, 24, 32, 48, 64])
        ns, dim, r2 = gridcount(pts, scales)
        ifs.append([n, scales, ns, dim, r2])
        plots.append(pts)
    views(plots, [compactnum(r[0]) + ' точек' for r in ifs], '4b')
    out('4', dict(dla=db, ifs=ifs, norms=np.linalg.svd(mats, compute_uv=False)[:, 0], width=width))


# ========================================================================
# Лабораторная № 5. Уравнение переноса. Вариант 23.
# Пять сеток. Явный и неявный уголок сравниваются с решением по характеристикам.

def lab5():
    T5 = np.log(6)

    def g(t):
        return t * (t - 20) * (t - 50) / 20000

    def u0(x):
        return np.maximum(0, (4 - x) * (x - 9))

    def exact(t, x):
        """Выбирает начальное или граничное значение по обратной характеристике."""
        theta = np.log1p(x / 2)
        return np.where(t <= theta, u0((x + 2) * np.exp(-t) - 2) - 20.9 * t, g(t - theta) - 20.9 * theta)

    def rms(v):
        return np.sqrt(np.mean(v * v))
    rows = []
    curves = {}
    for n in [25, 50, 100, 200, 400]:
        h = 10 / n
        m = int(np.ceil(12 * T5 / (0.8 * h) / 2)) * 2
        tau = T5 / m
        x = np.linspace(0, 10, n + 1)
        c = (x + 2) * tau / h
        e = u0(x)
        i = e.copy()
        errs = np.zeros(2)
        for j in range(1, m + 1):
            t = j * tau
            e[1:] += c[1:] * (e[:-1] - e[1:]) - 20.9 * tau
            e[0] = g(t)
            i[0] = g(t)
            for k in range(1, n + 1):
                i[k] = (i[k] + c[k] * i[k - 1] - 20.9 * tau) / (1 + c[k])
            if j in [m // 2, m]:
                if n == 50:
                    curves[j == m] = (x.copy(), e.copy(), i.copy())
                if j == m // 2:
                    half = [rms(e - exact(t, x)), rms(i - exact(t, x))]
            errs += np.array([rms(e - exact(t, x)) ** 2, rms(i - exact(t, x)) ** 2])
        rows.append([n, h, m, tau, *half, rms(e - exact(T5, x)), rms(i - exact(T5, x)),
                *np.sqrt(errs / (m + 1))])
    out('5', dict(columns=['N', 'h', 'M', 'tau', 'СКО явной T/2', 'СКО неявной T/2',
            'СКО явной T', 'СКО неявной T', 'СКО явной по всей сетке', 'СКО неявной по всей сетке'],
            rows=rows))
    f, axs = fig(1, 2, (7.7, 3.1))
    for ax, last in zip(axs, [False, True]):
        t = T5 if last else T5 / 2
        xf = np.linspace(0, 10, 800)
        ax.plot(xf, exact(t, xf), color=K, label='Характеристики')
        x, e, i = curves[last]
        ax.plot(x, e, '--', color=B, label='Явная схема')
        ax.plot(x, i, ':', color=A, lw=2, label='Неявная схема')
        ax.set(title=f't = {t:.3f}'.replace('.', ','), xlabel='Координата x', ylabel='U(t, x)')
        leg(ax, fontsize=7)
    save(f, '5')


# ========================================================================
# Лабораторная № 6. Диффузия. Вариант 12.
# Обе схемы вычисляются в собственном базисе дискретного оператора. Возведение множителя в степень даёт результат всех временных шагов.

def lab6():
    from scipy.linalg import eigh_tridiagonal

    def rms(v):
        return np.sqrt(np.mean(v * v))
    T6 = 100 / np.sqrt(21)
    tcheck = T6 / 128

    class Grid:

        def __init__(self, n):
            self.n = n
            self.h = 10 / n
            self.x = np.linspace(0, 10, n + 1)
            xi = self.x[1:-1]
            D = 1 + 2 * xi
            self.s = D ** 0.5
            diag = -2 * D / self.h ** 2 - 2 * xi
            off = np.sqrt(D[:-1] * D[1:]) / self.h ** 2
            self.lam, self.Q = eigh_tridiagonal(diag, off)
            self.u0 = xi ** 2 * (10 - xi)
            c = self.Q.T @ (5 / self.s * np.ones_like(xi))
            self.steady = -c / self.lam
            self.dev = self.Q.T @ (self.u0 / self.s) - self.steady

        def sol(self, t, tau=0, typ='exact'):
            """В базисе собственных векторов применяет точную экспоненту либо множитель схемы Эйлера."""
            lam = self.lam
            if typ == 'exact':
                power = np.exp(t * lam)
            elif typ == 'E':
                power = (1 + tau * lam) ** int(round(t / tau))
            else:
                power = np.exp(-round(t / tau) * np.log1p(-tau * lam))
            return np.r_[0, self.s * (self.Q @ (self.steady + self.dev * power)), 0]
    ref = Grid(1280)
    ref2 = Grid(640)
    refearly = ref.sol(tcheck)
    reflast = ref.sol(T6)
    tab = []
    prs = {}
    for n in [10, 20, 40, 80, 160]:
        grid = Grid(n)
        h = 10 / n
        lim = 0.8 / (42 / h ** 2 + 20)
        m = 128 * int(np.ceil(T6 / lim / 128))
        tau = T6 / m
        sli = 1280 // n
        ev = grid.sol(tcheck, tau, 'E')
        iv = grid.sol(tcheck, tau, 'I')
        ef = grid.sol(T6, tau, 'E')
        iff = grid.sol(T6, tau, 'I')
        tab.append([n, h, m, tau, rms(ev - refearly[::sli]), rms(iv - refearly[::sli]),
                rms(ef - reflast[::sli]), rms(iff - reflast[::sli])])
        if n == 40:
            prs = (grid.x, ev, iv, ef, iff)
    tg = Grid(40)
    tt = 0.1
    time_tab = []
    for m in [100, 200, 400, 800, 1600]:
        tau = tt / m
        time_tab.append([m, tau, rms(tg.sol(tt, tau, 'E') - tg.sol(tt)), rms(tg.sol(tt, tau,
                'I') - tg.sol(tt))])
    out('6', dict(t=T6, tc=tcheck, rows=tab, time=time_tab,
            refdiff=rms(refearly[::2] - ref2.sol(tcheck)), refdiffT=rms(reflast[::2] - ref2.sol(T6)),
            maxU=reflast.max(), xmax=ref.x[reflast.argmax()]))
    f, axs = fig(1, 2, (7.7, 3.0))
    x, ev, iv, ef, iff = prs
    for ax, t, e, i, rr in zip(axs, [tcheck, T6], [ev, ef], [iv, iff], [refearly, reflast]):
        ax.plot(ref.x, rr, color=K, label='Опорное решение')
        ax.plot(x, e, 'o', ms=2.8, markevery=2, fillstyle='none', color=B, label='Явная схема')
        ax.plot(x, i, '+', ms=4, markevery=2, color=A, label='Неявная схема')
        ax.set(xlabel='Координата x', ylabel='U(t, x)', title=f't = {t:.3f}'.replace('.', ','))
        leg(ax, fontsize=6.8)
    save(f, '6a')
    f, axs = fig(1, 2, (7.7, 3.0))
    for ax, d, xidx, ei, ii, order, title, xlab in [(axs[0], np.array(tab), 1, 4, 5, 2, 'Сгущение пространственной сетки', 'Шаг h'), (axs[1], np.array(time_tab), 1, 2, 3, 1, 'Сгущение временной сетки', 'Шаг τ')]:
        ax.loglog(d[:, xidx], d[:, ei], 'o-', color=B, label='Явная')
        ax.loglog(d[:, xidx], d[:, ii], 's--', color=A, ms=4, label='Неявная')
        xx = d[:, xidx]
        ax.loglog(xx, 0.65 * d[-1, ei] * (xx / xx[-1]) ** order, ':', color=K, label=f'Наклон {order}')
        ax.set(title=title, xlabel=xlab, ylabel='СКО')
        leg(ax, fontsize=7)
    save(f, '6b')


# ========================================================================
# Лабораторная № 7. Межвидовая конкуренция. Вариант 23.
# Интегрируем систему для шести пар коэффициентов и строим временные и фазовые диаграммы.

def lab7():
    cases = [(0.45, 0.7), (0.5, 1.5), (1.5, 0.5), (1.4, 1.8), (1.5, 1.5), (1.0, 1.0)]

    def solve(a, b, start, time=30):

        def field(t, v):
            x, y = v
            return [2 * x * (1 - (x + a * y) / 200), 2 * y * (1 - (b * x + y) / 200)]
        return solve_ivp(field, (0, time), start, t_eval=np.linspace(0, time, 901),
                method='DOP853', rtol=1e-10, atol=1e-11, max_step=0.15)

    def draw_arrow(ax, xy, color, at):
        steps = np.linalg.norm(np.diff(xy, axis=1), axis=0)
        l = np.r_[0, steps.cumsum()]
        if l[-1] < 0.5:
            return
        idx = np.searchsorted(l, at * l[-1])
        idx2 = np.searchsorted(l, min(at * l[-1] + 6, l[-1]))
        ax.annotate('', xy[:, idx2], xy[:, idx], arrowprops=dict(arrowstyle='-|>', color=color,
                mutation_scale=10, lw=0.9))
    tab = []
    for page in range(3):
        f, axs = fig(2, 2, (7.6, 5.95))
        for row, (a, b) in enumerate(cases[page * 2:page * 2 + 2]):
            sol = solve(a, b, [100, 100])
            x, y = sol.y
            tab.append([a, b, *sol.y[:, -1]])
            ax = axs[row, 0]
            ax.plot(sol.t, x, c=B, label='Первый вид')
            ax.plot(sol.t, y, '--', c=A, label='Второй вид')
            tag = f'α₁₂ = {a:g}, α₂₁ = {b:g}'.replace('.', ',')
            ax.set(xlabel='Время t', ylabel='Численность', title=tag, ylim=(-5, 210))
            leg(ax, fontsize=7)
            ax = axs[row, 1]
            xx = np.linspace(0, 218, 401)
            if a != 1 or b != 1:
                ax.plot(xx, (200 - xx) / a, ':', color=B, label='dN₁/dt = 0', lw=1.7)
                ax.plot(xx, 200 - b * xx, '--', color=A, label='dN₂/dt = 0', lw=1.3)
            else:
                ax.plot(xx, 200 - xx, '--', c=P, label='Линия равновесий')
            for start in [[42, 155], [153, 47], [180, 175], [46, 35]]:
                q = solve(a, b, start).y
                ax.plot(*q, color='#8b9799', lw=0.7)
                draw_arrow(ax, q, '#68777b', 0.46)
            ax.plot(x, y, c=T, lw=1.7, label='Из (100, 100)')
            draw_arrow(ax, sol.y, T, 0.42)
            ax.scatter([100], [100], color=T, s=13, zorder=4)
            ex = [0, 200, 0]
            ey = [0, 0, 200]
            if a * b != 1:
                v, w = (200 * (1 - a) / (1 - a * b), 200 * (1 - b) / (1 - a * b))
                if v > 0 and w > 0:
                    ex.append(v)
                    ey.append(w)
            ax.scatter(ex, ey, marker='D', facecolor='white', edgecolor=K, s=19,
                    label='Равновесия', zorder=4, clip_on=False)
            ax.set(xlim=(-4, 216), ylim=(-4, 216), title='Фазовая плоскость',
                    xlabel='Численность N₁', ylabel='Численность N₂')
            leg(ax, fontsize=6.1, ncol=2, loc='upper right', handlelength=1.4, columnspacing=0.5)
        save(f, '7' + str(page + 1))
    out('7', dict(columns=['alpha12', 'alpha21', 'N1(30)', 'N2(30)'], rows=tab))


# ========================================================================
# Лабораторная № 8. Аттрактор Лоренца. Вариант 10.
# Равновесия, поиск циклов методом пристрелки, множители Флоке, показатели Ляпунова и две оценки размерности.

def lorenz_dimension():
    """Оценивает корреляционную размерность при r = 28 и тип бифуркации Хопфа."""
    from scipy.spatial import cKDTree
    from scipy.linalg import eig
    from scipy.integrate import odeint

    def f(u, t, r):
        x, y, z = u
        return [10 * (y - x), r * x - y - x * z, x * y - 3 * z]
    ts = np.arange(0, 540, 0.025)
    u = odeint(f, [1.0, 1.0, 1.0], ts, args=(28.0,), rtol=1e-10, atol=1e-12)
    pts = u[ts >= 40]
    tree = cKDTree(pts)
    sc = np.array([0.4, 0.55, 0.75, 1.0, 1.35, 1.8, 2.4])
    n = len(pts)
    W = 40
    counts = (tree.count_neighbors(tree, sc) - n) // 2
    for d in range(1, W + 1):
        dist = np.linalg.norm(pts[d:] - pts[:-d], axis=1)
        counts -= np.searchsorted(np.sort(dist), sc, side='right')
    cs = counts / ((n - W) * (n - W - 1) / 2)
    slope, inter = np.polyfit(np.log(sc), np.log(cs), 1)
    rr = 1 - np.sum((np.log(cs) - np.log(sc) * slope - inter) ** 2) / np.sum((np.log(cs) - np.log(cs).mean()) ** 2)
    r = 80 / 3
    s = (3 * (r - 1)) ** 0.5
    A = np.array([[-10, 10, 0], [1, -1, -s], [s, s, -3.0]])
    vals, L, V = eig(A, left=True, right=True)
    j = np.argmax(vals.imag)
    om = vals[j].imag
    q = V[:, j]
    p = L[:, j]
    p = p / np.conjugate(np.vdot(p, q))

    def Bf(u, v):
        return np.array([0, -u[0] * v[2] - v[0] * u[2], u[0] * v[1] + v[0] * u[1]])
    h11 = np.linalg.solve(A, Bf(q, q.conj()))
    h20 = np.linalg.solve(2j * om * np.eye(3) - A, Bf(q, q))
    l1 = np.vdot(p, -2 * Bf(q, h11) + Bf(q.conj(), h20)).real / (2 * om)
    out('8extra', dict(eps=sc, C=cs, D=slope, R2=rr, l1=l1, om=om))
    print(slope, rr, l1, om, cs)


def lab8():
    from scipy.optimize import root
    from numpy.linalg import eigvals, norm, qr

    def rhs(t, u, r):
        x, y, z = u
        return np.array([10 * (y - x), r * x - y - x * z, x * y - 3 * z])

    def jac(u, r):
        x, y, z = u
        return np.array([[-10, 10, 0], [r - z, -1, -x], [y, x, -3.0]])

    def aug(t, u, r):
        return np.r_[rhs(t, u[:3], r), (jac(u[:3], r) @ u[3:].reshape(3, 3)).ravel()]

    def ode(fn, u, end, r, **kw):
        return solve_ivp(fn, (0, end), u, args=(r,), method='DOP853', rtol=1e-10, atol=1e-12, **kw)

    def getorbit(r):
        """Находит замкнутую орбиту, уточняет её период и вычисляет множители Флоке."""

        def section(t, u, r):
            return u[2] - (r - 1)
        section.direction = 1
        sol = ode(rhs, [1, 1, 1], 95, r, events=section)
        ii = sol.t_events[0] > 35
        ts = sol.t_events[0][ii]
        pts = sol.y_events[0][ii]
        for k in range(1, 10):
            d = np.linalg.norm(pts[k:, :2] - pts[:-k, :2], axis=1)
            for j in np.argsort(d)[:4]:
                if d[j] > (0.9 if r == 28 else 0.001):
                    continue
                start = pts[j]
                per = ts[j + k] - ts[j]

                def closure(v):
                    u = np.r_[v[:2], r - 1.0]
                    return ode(rhs, u, v[2], r).y[:, -1] - u
                solr = root(closure, [*start[:2], per], tol=1e-10)
                x, y, tt = solr.x
                u = np.r_[x, y, r - 1.0]
                if not solr.success or abs(tt - per) > 0.2 * per or norm(rhs(0, u, r)) < 3 or (norm(closure(solr.x)) > 1e-06):
                    continue
                mon = ode(aug, np.r_[u, np.eye(3).ravel()], tt, r).y[:, -1]
                mus = np.array(sorted(eigvals(mon[3:].reshape(3, 3)).real, key=lambda q: -abs(q)))
                t = np.linspace(0, tt, 1200)
                orbital = ode(rhs, u, tt, r, t_eval=t).y
                print('orbit', r, u, tt, mus, norm(closure(solr.x)), flush=True)
                return (dict(u=u, T=tt, mus=mus, res=norm(closure(solr.x))), orbital)
        raise ValueError(('orbit', r))

    def spectrum(r, end):
        """Усредняет логарифмы диагонали R при повторной ортогонализации касательных векторов."""
        u = ode(rhs, [1, 1, 1], 40, r).y[:, -1]
        Q = np.eye(3)
        acc = np.zeros(3)
        samples = []
        for i in range(4 * end):
            raw = ode(aug, np.r_[u, Q.ravel()], 0.25, r).y[:, -1]
            u = raw[:3]
            Q, R = qr(raw[3:].reshape(3, 3))
            acc += np.log(abs(np.diag(R)))
            if (i + 1) % (end * 2) == 0:
                samples.append(acc.copy() / (0.25 * (i + 1)))
        return samples
    res = {}
    orb = {}
    for r in [28, 150]:
        res[str(r)], orb[r] = getorbit(r)
    tab = []
    f, axs = fig(2, 3, (8, 5.0))
    for j, r in enumerate([0.5, 5, 20, 26, 28, 150]):
        start = [1, 1, 1]
        stop = 100 if r == 26 else 70
        ts = np.linspace(0, stop, int(stop * 200) + 1)
        tr = ode(rhs, start, stop, r, t_eval=ts).y
        ax = axs.flat[j]
        trplot = tr[:, ts >= 30] if r >= 28 else tr[:, ts <= min(35, stop)]
        ax.plot(trplot[0], trplot[2], color=T if r >= 28 else B, lw=0.55, label='Траектория')
        ex = np.sqrt(3 * (r - 1)) if r > 1 else 0.0
        ax.scatter([0], [0], marker='+', s=36, color=K, label='Равновесия', zorder=4)
        if r > 1:
            ax.scatter([-ex, ex], [r - 1, r - 1], marker='+', s=36, color=K, zorder=4)
        ax.set(xlabel='x', ylabel='z', title=f'r = {r:g}'.replace('.', ','))
        leg(ax, fontsize=5.8, loc='best', handlelength=1)
        A0 = jac([0, 0, 0], r)
        Ep = jac([ex, ex, r - 1], r) if r > 1 else None
        tail = tr[:, ts >= stop - 10]
        tab.append([r, max(eigvals(A0).real), max(eigvals(Ep).real) if Ep is not None else None,
                float(tail[0].min()), float(tail[0].max())])
    save(f, '8a')
    f, axs = fig(1, 2, (7.6, 3.05))
    for ax, r in zip(axs, [28, 150]):
        ax.plot(orb[r][0], orb[r][2], color=A if r == 28 else T, lw=1.3, label='Периодическая орбита')
        u = res[str(r)]['u']
        ax.scatter([u[0]], [u[2]], marker='o', s=23, color=K, label='Точка сечения', zorder=3)
        ax.set(xlabel='x', ylabel='z', title=f'r = {r}')
        leg(ax, fontsize=7)
    save(f, '8b')
    res['table'] = tab
    res['lyap'] = spectrum(28, 400)
    exponents = res['lyap'][-1]
    res['D_KY'] = 2 + sum(exponents[:2]) / abs(exponents[2])
    res['long_runs'] = []
    for r in [24, 25, 26, 27, 28]:
        times = np.linspace(550, 600, 1001)
        trace = ode(rhs, [1.0, 1.0, 1.0], 600, r, t_eval=times).y[0]
        res['long_runs'].append(dict(r=r, span=np.ptp(trace),
                switches=int(np.count_nonzero(np.diff(np.signbit(trace))))))
    out('8', res)
    lorenz_dimension()
    print(res['lyap'], flush=True)


LABS = {
    "1": (lab1, "Частично упругое столкновение"),
    "2": (lab2, "Динамические системы"),
    "3": (lab3, "Метод Монте-Карло"),
    "4": (lab4, "Блуждания с прилипанием и аффинный аттрактор"),
    "5": (lab5, "Уравнение переноса"),
    "6": (lab6, "Диффузия"),
    "7": (lab7, "Межвидовая конкуренция"),
    "8": (lab8, "Аттрактор Лоренца"),
}

if __name__ == "__main__":
    catalog = "\n".join(f"{key}. {name}" for key, (_, name) in LABS.items())
    parser = argparse.ArgumentParser(description=catalog,
             formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("number", choices=[*LABS, "all"], help="номер работы или all")
    choice = parser.parse_args().number
    G.mkdir(exist_ok=True)
    for key in (LABS if choice == "all" else [choice]):
        run, name = LABS[key]
        print(f"Лабораторная № {key}. {name}", flush=True)
        run()
