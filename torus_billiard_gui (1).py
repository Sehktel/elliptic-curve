#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# БИЛЬЯРД НА БУБЛИКЕ — три панели + независимый мяч + намотка под углом.
#
# Панели (переключаются галочками):
#   1. Схема над R  — геометрия удара: секущая/касательная через мяч P и клюшку G,
#                     третий корень R, отражение R' = P + G (как в учебнике).
#   2. Поле F_p     — квадрат с приклеенными краями: трассер ударов, витки видны.
#   3. Бублик (3D)  — та же траектория, намотанная на тор.
#
# Режимы:
#   shortest — каждый удар идёт по кратчайшей хорде;
#   angle    — нить наматывается на бублик под заданным углом: для каждого удара
#              выбирается тот виток (копия точки), чьё направление ближе к углу;
#              крутится до попадания в цель или n ударов.
#
# Второй мяч: G2 = d*G, играет тем же правилом (клюшка — он сам).
# Встречи мячей подсвечиваются золотыми ромбами.
#
# Запуск:
#   python torus_billiard_gui.py -p 97 -a 2 -b 2 -G 0 14 -n 60 --mode angle --autoangle --second 6
#   python torus_billiard_gui.py -p 17 -a 2 -b 2 -G 5 1 -n 18
#   python torus_billiard_gui.py -p 97 --mode angle --autoangle --second 6 --preview shot.png --step 30
#
# Зависимости: PyQt5 или PySide6, matplotlib, numpy.

import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.figure as mfig

C_A_PT   = "#1c4e9c"   # точки мяча A
C_A_WRAP = "#e8721c"   # удары мяча A с витками
C_A_PLAIN= "#3f6fb5"   # удары мяча A без витков
C_B_PT   = "#2e7d32"   # точки мяча B
C_B_WRAP = "#c2185b"   # удары мяча B с витками
C_B_PLAIN= "#66bb6a"   # удары мяча B без витков
C_MEET   = "#f9a825"   # встречи
C_CURVE  = "#c62828"   # кривая на схеме

# ---------------------- арифметика кривой ------------------------------

def on_curve(P, a, b, p):
    if P is None:
        return True
    x, y = P
    return (y*y - (x*x*x + a*x + b)) % p == 0

def add(P, Q, a, p):
    # Сложение точек; None — точка на бесконечности O (ноль группы).
    if P is None: return Q
    if Q is None: return P
    x1, y1 = P; x2, y2 = Q
    if x1 == x2 and (y1 + y2) % p == 0:
        return None                                    # P + (-P) = O
    if P == Q:
        lam = (3*x1*x1 + a) * pow(2*y1, -1, p) % p     # касательная
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, p) % p      # секущая
    x3 = (lam*lam - x1 - x2) % p                       # Виет: третий корень
    y3 = (lam*(x1 - x3) - y1) % p                      # отражение от борта
    return (x3, y3)

def order_of(G, a, p, limit=None):
    # Порядок точки: наименьшее k, при котором k*G = O.
    limit = limit or 4*p
    P, k = G, 1
    while k <= limit:
        P = add(P, G, a, p)      # теперь P = (k+1)*G
        if P is None:            # (k+1)*G = O  =>  порядок = k+1
            return k + 1
        k += 1
    return None

def sqrt_mod(c, p):
    # Квадратный корень по модулю простого p (None, если не существует).
    c %= p
    if c == 0: return 0
    if pow(c, (p-1)//2, p) != 1: return None
    if p % 4 == 3:
        return pow(c, (p+1)//4, p)
    # алгоритм Тонелли-Шенкса
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2; s += 1
    z = 2
    while pow(z, (p-1)//2, p) != p - 1:
        z += 1
    m, cc, t, r = s, pow(z, q, p), pow(c, q, p), pow(c, (q+1)//2, p)
    while t != 1:
        i, t2 = 0, t
        while t2 != 1:
            t2 = t2*t2 % p; i += 1
        bb = pow(cc, 1 << (m - i - 1), p)
        m, cc, t, r = i, bb*bb % p, t*bb*bb % p, r*bb % p
    return r

def curve_points(a, b, p):
    # Все точки кривой (mod p). O(p log p) через символ Лежандра.
    pts = []
    for x in range(p):
        c = (x*x*x + a*x + b) % p
        if c == 0:
            pts.append((x, 0))
        else:
            y = sqrt_mod(c, p)
            if y is not None:
                pts.append((x, y)); pts.append((x, (p - y) % p))
    return pts

def nearest_delta(d, p):
    d = d % p
    return d - p if d > p/2 else d

# ------------------- бильярд с подъёмом на накрывающую ------------------

def billiard(G, a, b, p, n, target=None, mode="shortest", theta=None):
    # Игра ударами P -> P+G. Записи по ударам:
    #   k  — номер удара; после k ударов мяч в (k+1)*G (старт в G, клюшка G);
    #   P  — позиция mod p (или None = O);
    #   L  — поднятые координаты на накрывающей (непрерывная нить);
    #   cx/cy — пересечения кромки за этот удар (со знаком: сторона обхода);
    #   tx/ty — накопленные пересечения.
    if not on_curve(G, a, b, p):
        raise ValueError(f"точка {G} не лежит на кривой mod {p}")
    rows = [dict(k=0, P=G, L=(float(G[0]), float(G[1])), cx=0, cy=0, tx=0, ty=0)]
    P = G; Lx, Ly = float(G[0]), float(G[1])
    tx = ty = 0
    hit_at = None
    th = np.deg2rad(theta) if theta is not None else None
    cos_t, sin_t = (np.cos(th), np.sin(th)) if th is not None else (None, None)
    for k in range(1, n + 1):
        Pn = add(P, G, a, p)
        if P is None:
            # мяч был в O; удар возвращает его в G: переносим нить
            # к ближайшей копии G, витков нет, разрыв пути — честный
            kx = int(round((Lx - G[0]) / p)); ky = int(round((Ly - G[1]) / p))
            Lx, Ly = G[0] + kx*p, G[1] + ky*p
            rows.append(dict(k=k, P=G, L=(Lx, Ly), cx=0, cy=0, tx=tx, ty=ty))
            P = G
            if target is not None and G == target and hit_at is None:
                hit_at = k
            continue
        if Pn is None:
            rows.append(dict(k=k, P=None, L=(Lx, Ly), cx=0, cy=0, tx=tx, ty=ty))
            P = None
            continue
        if mode == "angle" and th is not None:
            kx0 = int(np.floor((Lx - Pn[0]) / p)); ky0 = int(np.floor((Ly - Pn[1]) / p))
            best = None
            for kx in range(kx0 - 2, kx0 + 4):
                for ky in range(ky0 - 2, ky0 + 4):
                    vx = Pn[0] + kx*p - Lx; vy = Pn[1] + ky*p - Ly
                    if abs(vx) < 1e-9 and abs(vy) < 1e-9:
                        continue
                    if vx*cos_t + vy*sin_t <= 1e-9:   # виток должен идти вперёд по углу
                        continue
                    ang = np.arctan2(vy, vx)
                    d = abs((ang - th + np.pi) % (2*np.pi) - np.pi)
                    if best is None or d < best[0]:
                        best = (d, vx, vy)
            if best is None:
                vx = nearest_delta(Pn[0] - P[0], p)
                vy = nearest_delta(Pn[1] - P[1], p)
            else:
                _, vx, vy = best
        else:
            vx = nearest_delta(Pn[0] - P[0], p)
            vy = nearest_delta(Pn[1] - P[1], p)
        Lx2, Ly2 = Lx + vx, Ly + vy
        cx = int(np.floor(Lx2 / p)) - int(np.floor(Lx / p))
        cy = int(np.floor(Ly2 / p)) - int(np.floor(Ly / p))
        Lx, Ly = Lx2, Ly2
        P = Pn
        tx += cx; ty += cy
        rows.append(dict(k=k, P=P, L=(Lx, Ly), cx=cx, cy=cy, tx=tx, ty=ty))
        if target is not None and P == target and hit_at is None:
            hit_at = k
    return rows, hit_at

def auto_angle(G, a, b, p):
    # Угол средней намотки за полный цикл (для кнопки "автоугол").
    N = order_of(G, a, p) or 4*p
    rows, _ = billiard(G, a, b, p, N)
    sx = sy = 0.0
    for i in range(1, len(rows)):
        P0, P1 = rows[i-1]["P"], rows[i]["P"]
        if P0 is None or P1 is None: continue
        sx += nearest_delta(P1[0] - P0[0], p)
        sy += nearest_delta(P1[1] - P0[1], p)
    return float(np.degrees(np.arctan2(sy, sx)) % 360)

def find_meetings(rowsA, rowsB):
    # Удары, на которых оба мяча в одной точке (не в O).
    out = []
    for ra, rb in zip(rowsA[1:], rowsB[1:]):
        if ra["P"] is not None and ra["P"] == rb["P"]:
            out.append(ra["k"])
    return out

# ------------------- отрисовка сцены (GUI и превью) ---------------------

def _split_wrapped(samples, p):
    # Разрезает полилинию в местах скачка через край (чтобы не было ложных хорд).
    runs, cur = [], [samples[0]]
    for prev, cur_pt in zip(samples, samples[1:]):
        if abs(cur_pt[0] - prev[0]) > p/2 or abs(cur_pt[1] - prev[1]) > p/2:
            runs.append(cur); cur = [cur_pt]
        else:
            cur.append(cur_pt)
    runs.append(cur)
    return runs

def _wrapped_polyline(L0, L1, p, nsamp=32):
    # Поднятый отрезок L0->L1, намотанный на квадрат [0,p): видны все витки.
    t = np.linspace(0, 1, max(8, nsamp))
    xs = L0[0] + (L1[0] - L0[0]) * t
    ys = L0[1] + (L1[1] - L0[1]) * t
    samples = [(x % p, y % p) for x, y in zip(xs, ys)]
    return _split_wrapped(samples, p)

def _project_real(P, a, b, xmin, span):
    # Проецирует точку mod p на вещественную кривую: x — по позиции в поле,
    # знак y — по половине поля. Положение на кривой честно пересчитывается.
    x = xmin + (P[0] % 10**9) * 0  # заглушка не нужна; см. схему ниже
    return None

def draw_scheme(ax, a, b, p, ball_P, cue, color_pt, label):
    # Схема над R: вещественная кривая y^2 = x^3 + ax + b и построение удара.
    # Точки проецируются на кривую: x — пропорционально x mod p, знак y — по половине.
    # Это СХЕМА: показывает тип удара (секущая/касательная/вертикаль), числа — mod p.
    if np.abs(4*a**3 + 27*b**2) < 1e-12:
        ax.text(0.5, 0.5, "кривая вырождена и над R", ha="center")
        ax.set_axis_off(); return
    roots = [r.real for r in np.roots([1, 0, a, b]) if abs(r.imag) < 1e-9]
    xmin = (min(roots) if roots else -np.cbrt(abs(b) + 1)) - 1.2
    span = 5.0
    xmax = xmin + span
    xs = np.linspace(xmin - 0.3, xmax + 0.3, 600)
    f = xs**3 + a*xs + b
    m = f >= 0
    ax.plot(xs[m], np.sqrt(f[m]), color=C_CURVE, lw=1.8)
    ax.plot(xs[m], -np.sqrt(f[m]), color=C_CURVE, lw=1.8)

    if ball_P is None:
        ax.set_title(label + ": мяч в O — следующий удар вернёт в клюшку", fontsize=9)
        ax.set_axis_off(); return

    def proj(P):
        x = xmin + (P[0] % p) / p * span
        sgn = 1.0 if (P[1] % p) > p/2 else -1.0
        yv = np.sqrt(max(x**3 + a*x + b, 0.0))
        return np.array([x, sgn * yv])

    Pp = proj(ball_P); Gp = proj(cue)
    tol = span * 1e-6
    if abs(Pp[0] - Gp[0]) < tol and abs(abs(Pp[1]) - abs(Gp[1])) < 1e-6 and Pp[1] * Gp[1] > 0:
        lam = (3*Pp[0]**2 + a) / (2*Pp[1])            # касательная (P == G)
        kind = "касательная: 2P"
    elif abs(Pp[0] - Gp[0]) < tol:
        ax.plot([Pp[0], Pp[0]], [Pp[1], -Pp[1]], color=color_pt, lw=1.6, ls="--")
        ax.scatter([Pp[0]], [Pp[1]], s=60, c=color_pt, zorder=5)
        ax.scatter([Gp[0]], [Gp[1]], s=60, c=color_pt, marker="s", zorder=5)
        ax.set_title(label + ": вертикальный удар, P + G = O", fontsize=9)
        return
    else:
        lam = (Gp[1] - Pp[1]) / (Gp[0] - Pp[0])       # секущая
        kind = "секущая"
    x3 = lam*lam - Pp[0] - Gp[0]
    yR = Pp[1] + lam*(x3 - Pp[0])
    # прямая через P и G, продлённая до третьего корня
    x_ext = np.array([Pp[0] - 0.4, max(x3, Gp[0]) + 0.4])
    ax.plot(x_ext, Pp[1] + lam*(x_ext - Pp[0]), color=color_pt, lw=1.3, alpha=0.9)
    ax.scatter([Pp[0]], [Pp[1]], s=70, c=color_pt, zorder=5)
    ax.scatter([Gp[0]], [Gp[1]], s=70, c=color_pt, marker="s", zorder=5)
    ax.scatter([x3], [yR], s=90, facecolors="none", edgecolors=color_pt, lw=1.6, zorder=5)
    ax.scatter([x3], [-yR], s=110, c=color_pt, marker="*", zorder=6)
    ax.annotate("R", (x3, yR), xytext=(6, 6), textcoords="offset points", fontsize=9, color=color_pt)
    ax.annotate("R'", (x3, -yR), xytext=(6, -12), textcoords="offset points", fontsize=9, color=color_pt)
    ax.axhline(0, color="gray", lw=0.6, alpha=0.6)
    ax.set_title(f"{label}: {kind}, третий корень, отражение", fontsize=9)
    ax.set_xlabel("x", fontsize=8)

def draw_field(ax, cfg, rows, upto, second_on, meetings):
    # Квадрат-поле с приклеенными краями: трассеры ударов.
    p = cfg["p"]; pts = cfg["pts"]; n = len(rows) - 1
    ax.scatter([q[0] for q in pts], [q[1] for q in pts], s=10, c="#cfe3ff", zorder=1)
    rowsB = cfg.get("rowsB")
    for tag, rowsX, c_wrap, c_plain, c_pt in (
            ("A", rows, C_A_WRAP, C_A_PLAIN, C_A_PT),
            ("B", rowsB if second_on else None, C_B_WRAP, C_B_PLAIN, C_B_PT)):
        if rowsX is None: continue
        for i in range(1, upto + 1):
            if rowsX[i]["P"] is None or rowsX[i-1]["P"] is None:
                continue
            L0, L1 = rowsX[i-1]["L"], rowsX[i]["L"]
            wraps = (rowsX[i]["cx"], rowsX[i]["cy"]) != (0, 0)
            col = c_wrap if wraps else c_plain
            lw = 2.2 if i == upto else (1.5 if wraps else 0.9)
            al = 1.0 if i == upto else (0.85 if wraps else 0.4)
            for run in _wrapped_polyline(L0, L1, p, nsamp=40):
                ax.plot([q[0] for q in run], [q[1] for q in run], "-",
                        color=col, lw=lw, alpha=al, zorder=2, solid_capstyle="round")
        seen = set()
        step_lab = max(1, n // 20)
        for k in range(upto + 1):
            P = rowsX[k]["P"]
            if P is None or P in seen: continue
            seen.add(P)
            ax.scatter([P[0]], [P[1]], s=24, c=c_pt, zorder=4)
            if p <= 60 or k % step_lab == 0 or k in (0, upto, n):
                ax.annotate(str(k), (P[0], P[1]), fontsize=7.5, xytext=(4, 4),
                            textcoords="offset points", color=c_pt)
        cur = rowsX[upto]["P"]
        if cur is not None:
            mk, sz, col2 = ("*", 190, "#c62828") if tag == "A" else ("*", 150, "#7b1fa2")
            ax.scatter([cur[0]], [cur[1]], s=sz, marker=mk, c=col2, zorder=6)
    if cfg.get("target"):
        ax.scatter([cfg["target"][0]], [cfg["target"][1]], s=160, marker="P",
                   c="#2e7d32", zorder=6, label="цель")
    if meetings:
        for k in meetings:
            if k <= upto and rows[k]["P"] is not None:
                ax.scatter([rows[k]["P"][0]], [rows[k]["P"][1]], s=130, marker="D",
                           c=C_MEET, zorder=7, edgecolors="black", linewidths=0.6)
    ax.set_xlim(-2, p + 1); ax.set_ylim(-2, p + 1)
    ax.set_xticks(range(0, p, max(1, p // 10))); ax.set_yticks(range(0, p, max(1, p // 10)))
    ax.grid(True, ls=":", alpha=0.35)
    for s in (0, p):
        ax.axhline(s, color="#7b1fa2", lw=2.2, alpha=0.55)
        ax.axvline(s, color="#7b1fa2", lw=2.2, alpha=0.55)
    ax.set_title(f"ударов: {upto}/{n}", fontsize=10)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_aspect("equal")

def draw_torus(ax, cfg, rows, upto, second_on):
    # Намотка на 3D-бублик: поднятая нить -> непрерывная спираль на торе.
    p = cfg["p"]; pts = cfg["pts"]
    R, r = 2.0, 0.8
    U, V = np.meshgrid(np.linspace(0, 2*np.pi, 60), np.linspace(0, 2*np.pi, 24))
    ax.plot_surface((R + r*np.cos(V))*np.cos(U), (R + r*np.cos(V))*np.sin(U),
                    r*np.sin(V), color="#e8eaf6", alpha=0.22, linewidth=0)
    for q in pts[:: max(1, len(pts) // 25)]:
        th = 2*np.pi*q[0]/p; vv = np.linspace(0, 2*np.pi, 40)
        ax.plot((R + r*np.cos(vv))*np.cos(th), (R + r*np.cos(vv))*np.sin(th),
                r*np.sin(vv), color="#cfe3ff", lw=0.35, alpha=0.5)
    for tag, rowsX, c_wrap, c_plain in (
            ("A", rows, C_A_WRAP, C_A_PLAIN),
            ("B", cfg.get("rowsB") if second_on else None, C_B_WRAP, C_B_PLAIN)):
        if rowsX is None: continue
        for i in range(1, upto + 1):
            if rowsX[i]["P"] is None or rowsX[i-1]["P"] is None:
                continue
            L0, L1 = rowsX[i-1]["L"], rowsX[i]["L"]
            wraps = (rowsX[i]["cx"], rowsX[i]["cy"]) != (0, 0)
            col = c_wrap if wraps else c_plain
            t = np.linspace(0, 1, 24)
            th = 2*np.pi*(L0[0] + (L1[0] - L0[0])*t)/p
            ph = 2*np.pi*(L0[1] + (L1[1] - L0[1])*t)/p
            ax.plot((R + r*np.cos(ph))*np.cos(th), (R + r*np.cos(ph))*np.sin(th),
                    r*np.sin(ph), color=col, lw=1.4, alpha=0.9)
        cur = rowsX[upto]["P"]
        if cur is not None:
            th0, ph0 = 2*np.pi*cur[0]/p, 2*np.pi*cur[1]/p
            ax.scatter([(R + r*np.cos(ph0))*np.cos(th0)], [(R + r*np.cos(ph0))*np.sin(th0)],
                       [r*np.sin(ph0)], s=110 if tag == "A" else 90,
                       c="#c62828" if tag == "A" else "#7b1fa2", marker="*")
    ax.set_title("намотка на бублик", fontsize=10)
    ax.set_axis_off(); ax.view_init(elev=28, azim=-60)

def draw_scene(fig, cfg, rowsA, upto, panels, second_on, meetings=()):
    # panels: dict(scheme=bool, field=bool, torus=bool)
    a, b, p, G = cfg["a"], cfg["b"], cfg["p"], cfg["G"]
    n = len(rowsA) - 1
    fig.clear()
    active = [k for k, v in panels.items() if v]
    if not active:
        active = ["field"]
    ncols = len(active)
    axes = {}
    widths = {"scheme": 1.0, "field": 1.4, "torus": 1.0}
    gs = fig.add_gridspec(1, ncols, width_ratios=[widths[k] for k in active])
    for i, key in enumerate(active):
        if key == "torus":
            axes[key] = fig.add_subplot(gs[0, i], projection="3d")
        else:
            axes[key] = fig.add_subplot(gs[0, i])
    title = (f"y\u00b2 = x\u00b3 + {a}x + {b}  (mod {p})   G = {G}   "
             f"\u043f\u043e\u0440\u044f\u0434\u043e\u043a = {cfg['period']}")
    if second_on:
        title += f"   \u0432\u0442\u043e\u0440\u043e\u0439 \u043c\u044f\u0447 d = {cfg.get('d')}   G\u2082 = {cfg.get('G2')}"
    if cfg.get("target"):
        title += f"   \u0446\u0435\u043b\u044c {cfg['target']}"
    fig.suptitle(title, fontsize=11, fontweight="bold")
    if "scheme" in axes:
        draw_scheme(axes["scheme"], a, b, p, rowsA[upto]["P"], G, C_A_PT, "мяч A")
        if second_on and cfg.get("G2") and cfg["rowsB"][upto]["P"] is not None:
            draw_scheme(axes["scheme"], a, b, p, cfg["rowsB"][upto]["P"], cfg["G2"], C_B_PT, "мяч B")
    if "field" in axes:
        draw_field(axes["field"], cfg, rowsA, upto, second_on, meetings)
    if "torus" in axes:
        draw_torus(axes["torus"], cfg, rowsA, upto, second_on)
    fig.tight_layout(rect=[0, 0, 1, 0.94])

# ----------------------------- GUI --------------------------------------

if True:
    try:
        from PyQt5 import QtWidgets, QtCore
        from PyQt5.QtCore import pyqtSignal as Signal
        QT = "PyQt5"
    except ImportError:
        try:
            from PySide6 import QtWidgets, QtCore
            Signal = QtCore.Signal
            QT = "PySide6"
        except ImportError:
            QT = None

if QT is not None:
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.backends.backend_qtagg import NavigationToolbar2QT

    class App(QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("Бильярд на бублике — эллиптическая кривая (mod p)")
            self.resize(1500, 760)
            self.rowsA, self.hit_at, self.upto = [], None, 0
            self.cfg = {}

            # ---- панель управления ----
            panel = QtWidgets.QFormLayout()
            self.i_p  = QtWidgets.QSpinBox(); self.i_p.setRange(3, 100000);  self.i_p.setValue(97)
            self.i_a  = QtWidgets.QSpinBox(); self.i_a.setRange(-99, 99);    self.i_a.setValue(2)
            self.i_b  = QtWidgets.QSpinBox(); self.i_b.setRange(-99, 99);    self.i_b.setValue(2)
            self.i_gx = QtWidgets.QSpinBox(); self.i_gx.setRange(0, 100000); self.i_gx.setValue(0)
            self.i_gy = QtWidgets.QSpinBox(); self.i_gy.setRange(0, 100000); self.i_gy.setValue(14)
            self.i_n  = QtWidgets.QSpinBox(); self.i_n.setRange(1, 5000);    self.i_n.setValue(60)
            self.i_tx = QtWidgets.QSpinBox(); self.i_tx.setRange(-1, 100000); self.i_tx.setValue(-1)
            self.i_ty = QtWidgets.QSpinBox(); self.i_ty.setRange(-1, 100000); self.i_ty.setValue(-1)
            for w in (self.i_p, self.i_a, self.i_b, self.i_gx, self.i_gy,
                      self.i_n, self.i_tx, self.i_ty):
                w.setMinimumWidth(90)
            panel.addRow("p (модуль)", self.i_p)
            panel.addRow("a", self.i_a)
            panel.addRow("b", self.i_b)
            panel.addRow("Gx (клюшка)", self.i_gx)
            panel.addRow("Gy", self.i_gy)
            panel.addRow("ударов n", self.i_n)
            panel.addRow("цель Tx (-1 = нет)", self.i_tx)
            panel.addRow("цель Ty", self.i_ty)

            self.cmb_mode = QtWidgets.QComboBox()
            self.cmb_mode.addItems(["кратчайшие хорды", "намотка под углом"])
            self.cmb_mode.currentIndexChanged.connect(self.rebuild)
            panel.addRow("режим", self.cmb_mode)

            self.i_theta = QtWidgets.QSpinBox(); self.i_theta.setRange(0, 359); self.i_theta.setValue(25)
            self.i_theta.valueChanged.connect(self.rebuild)
            self.b_autoang = QtWidgets.QPushButton("автоугол")
            self.b_autoang.clicked.connect(self.set_auto_angle)
            h_ang = QtWidgets.QHBoxLayout()
            h_ang.addWidget(self.i_theta); h_ang.addWidget(self.b_autoang)
            w_ang = QtWidgets.QWidget(); w_ang.setLayout(h_ang)
            panel.addRow("угол, °", w_ang)

            self.cbx_second = QtWidgets.QCheckBox("второй мяч (независимый)")
            self.cbx_second.stateChanged.connect(self.rebuild)
            self.i_d = QtWidgets.QSpinBox(); self.i_d.setRange(2, 9999); self.i_d.setValue(6)
            h_d = QtWidgets.QHBoxLayout()
            h_d.addWidget(self.cbx_second); h_d.addWidget(self.i_d)
            w_d = QtWidgets.QWidget(); w_d.setLayout(h_d)

            self.cbx_scheme = QtWidgets.QCheckBox("схема над ℝ")
            self.cbx_field  = QtWidgets.QCheckBox("поле F_p")
            self.cbx_torus  = QtWidgets.QCheckBox("бублик (3D)")
            self.cbx_scheme.setChecked(True); self.cbx_field.setChecked(True)
            self.cbx_torus.setChecked(True)
            for cb in (self.cbx_scheme, self.cbx_field, self.cbx_torus):
                cb.stateChanged.connect(self.redraw)

            self.b_apply = QtWidgets.QPushButton("Построить / Сброс")
            self.b_play  = QtWidgets.QPushButton("▶ Старт")
            self.b_step  = QtWidgets.QPushButton("Шаг +")
            self.b_back  = QtWidgets.QPushButton("Шаг −")
            self.b_end   = QtWidgets.QPushButton("В конец")
            for btn in (self.b_apply, self.b_play, self.b_step, self.b_back, self.b_end):
                btn.setMinimumHeight(30)
            self.b_apply.clicked.connect(self.rebuild)
            self.b_play.clicked.connect(self.toggle_play)
            self.b_step.clicked.connect(lambda: self.step(+1))
            self.b_back.clicked.connect(lambda: self.step(-1))
            self.b_end.clicked.connect(self.to_end)

            self.sl = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            self.sl.setRange(10, 1500); self.sl.setValue(300)
            self.sl.setInvertedAppearance(True)
            self.lb_speed = QtWidgets.QLabel("задержка: 300 мс")
            self.sl.valueChanged.connect(
                lambda v: self.lb_speed.setText(f"задержка: {v} мс"))

            self.lb_stat = QtWidgets.QLabel("—")
            self.lb_stat.setWordWrap(True)
            self.lb_stat.setStyleSheet("font-family: Consolas, monospace; font-size: 12px;")

            left = QtWidgets.QVBoxLayout()
            left.addLayout(panel)
            left.addWidget(w_d)
            hcb = QtWidgets.QHBoxLayout()
            for cb in (self.cbx_scheme, self.cbx_field, self.cbx_torus):
                hcb.addWidget(cb)
            left.addLayout(hcb)
            left.addWidget(self.b_apply)
            left.addWidget(self.b_play)
            hrow = QtWidgets.QHBoxLayout()
            for bb in (self.b_step, self.b_back, self.b_end):
                hrow.addWidget(bb)
            left.addLayout(hrow)
            left.addWidget(self.lb_speed); left.addWidget(self.sl)
            left.addSpacing(8); left.addWidget(self.lb_stat, 1)

            self.fig = mfig.Figure(figsize=(13, 7))
            self.canvas = FigureCanvasQTAgg(self.fig)
            right = QtWidgets.QVBoxLayout()
            right.addWidget(NavigationToolbar2QT(self.canvas, self))
            right.addWidget(self.canvas, 1)

            root = QtWidgets.QHBoxLayout(self)
            lp = QtWidgets.QWidget(); lp.setLayout(left); lp.setFixedWidth(280)
            root.addWidget(lp)
            rw = QtWidgets.QWidget(); rw.setLayout(right)
            root.addWidget(rw, 1)

            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(self.tick)
            self.rebuild()

        # ---- служебное ----
        def collect(self):
            p, a, b = self.i_p.value(), self.i_a.value(), self.i_b.value()
            if (4*a**3 + 27*b**2) % p == 0:
                raise ValueError("Кривая вырождена: 4a³+27b² ≡ 0 (mod p)")
            G = (self.i_gx.value() % p, self.i_gy.value() % p)
            target = None
            if self.i_tx.value() >= 0:
                target = (self.i_tx.value() % p, self.i_ty.value() % p)
            return a, b, p, G, target

        def rebuild(self):
            try:
                a, b, p, G, target = self.collect()
                n = self.i_n.value()
                mode = "angle" if self.cmb_mode.currentIndex() == 1 else "shortest"
                theta = self.i_theta.value() if mode == "angle" else None
                if mode == "angle" and self.i_theta.property("auto") is True:
                    theta = self.i_theta.value()
                rowsA, hitA = billiard(G, a, b, p, n, target, mode=mode, theta=theta)
                second_on = self.cbx_second.isChecked()
                rowsB, hitB, G2, meetings = None, None, None, []
                if second_on:
                    d = self.i_d.value()
                    G2 = add(G, G, a, p)
                    for _ in range(d - 2):
                        G2 = add(G2, G, a, p)
                    rowsB, hitB = billiard(G2, a, b, p, n, target, mode=mode, theta=theta)
                    meetings = find_meetings(rowsA, rowsB)
                self.cfg = dict(a=a, b=b, p=p, G=G, G2=G2, d=self.i_d.value() if second_on else None,
                                target=target, pts=curve_points(a, b, p),
                                period=order_of(G, a, p), rowsB=rowsB,
                                mode=mode, theta=theta, hitB=hitB, meetings=meetings)
                self.rowsA, self.hit_at, self.upto = rowsA, hitA, 0
                self.timer.stop(); self.b_play.setText("▶ Старт")
                self.redraw()
            except Exception as e:
                QtWidgets.QMessageBox.critical(self, "Ошибка", str(e))

        def set_auto_angle(self):
            try:
                a, b, p, G, _ = self.collect()
                self.i_theta.blockSignals(True)
                self.i_theta.setValue(int(round(auto_angle(G, a, b, p))) % 360)
                self.i_theta.blockSignals(False)
                self.rebuild()
            except Exception as e:
                QtWidgets.QMessageBox.critical(self, "Ошибка", str(e))

        def step(self, dd):
            if not self.rowsA: return
            self.timer.stop(); self.b_play.setText("▶ Старт")
            self.upto = max(0, min(len(self.rowsA) - 1, self.upto + dd))
            self.redraw()

        def to_end(self):
            self.timer.stop(); self.b_play.setText("▶ Старт")
            self.upto = len(self.rowsA) - 1
            self.redraw()

        def toggle_play(self):
            if not self.rowsA: return
            if self.timer.isActive():
                self.timer.stop(); self.b_play.setText("▶ Старт")
            else:
                if self.upto >= len(self.rowsA) - 1:
                    self.upto = 0
                self.timer.start(self.sl.value())
                self.b_play.setText("⏸ Пауза")

        def tick(self):
            if self.upto >= len(self.rowsA) - 1:
                self.timer.stop(); self.b_play.setText("▶ Старт")
            else:
                self.upto += 1
                self.redraw()

        def redraw(self):
            if not self.rowsA: return
            panels = dict(scheme=self.cbx_scheme.isChecked(),
                          field=self.cbx_field.isChecked(),
                          torus=self.cbx_torus.isChecked())
            second_on = bool(self.cfg.get("rowsB"))
            draw_scene(self.fig, self.cfg, self.rowsA, self.upto, panels,
                       second_on, self.cfg.get("meetings", ()))
            self.canvas.draw_idle()
            ra = self.rowsA[self.upto]
            msg = (f"мяч A: удар {ra['k']:>4}   ячейка {str(ra['P']):<12}   "
                   f"обX={ra['cx']:+d} обY={ra['cy']:+d}  ∑X={ra['tx']} ∑Y={ra['ty']}\n")
            if self.cfg.get("rowsB"):
                rb = self.cfg["rowsB"][self.upto]
                msg += (f"мяч B: удар {rb['k']:>4}   ячейка {str(rb['P']):<12}   "
                        f"обX={rb['cx']:+d} обY={rb['cy']:+d}  ∑X={rb['tx']} ∑Y={rb['ty']}\n")
                meets = [k for k in self.cfg.get("meetings", []) if k <= self.upto]
                msg += f"встречи до сих пор: {meets if meets else '—'}\n"
            if ra["P"] is None:
                msg += "⚠ мяч A ушёл в O: цикл замкнулся (порядок точки)\n"
            if self.hit_at is not None and ra["k"] == self.hit_at:
                msg += f"✔ мяч A достиг цели за {self.hit_at} ударов (накрутка ∑X={ra['tx']}, ∑Y={ra['ty']})"
            if self.cfg.get("mode") == "angle":
                msg += f"\nрежим намотки, угол {self.cfg.get('theta')}°"
            self.lb_stat.setText(msg)

# ----------------------------- CLI --------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Бильярд на эллиптической кривой — GUI/превью")
    ap.add_argument("-p", type=int, default=97)
    ap.add_argument("-a", type=int, default=2)
    ap.add_argument("-b", type=int, default=2)
    ap.add_argument("-G", type=int, nargs=2, metavar=("X", "Y"), default=[0, 14])
    ap.add_argument("-n", type=int, default=60)
    ap.add_argument("-t", type=int, nargs=2, metavar=("X", "Y"), default=None)
    ap.add_argument("--mode", choices=["shortest", "angle"], default="shortest")
    ap.add_argument("--theta", type=float, default=None, help="угол намотки в градусах")
    ap.add_argument("--autoangle", action="store_true",
                    help="подобрать угол средней намотки")
    ap.add_argument("--second", type=int, default=None, metavar="D",
                    help="второй мяч G2 = D*G")
    ap.add_argument("--no-scheme", action="store_true")
    ap.add_argument("--no-3d", action="store_true")
    ap.add_argument("--preview", metavar="FILE", default=None,
                    help="не открывать окно, сохранить кадр в PNG")
    ap.add_argument("--step", type=int, default=None, help="номер удара для кадра превью")
    args = ap.parse_args()

    if (4*args.a**3 + 27*args.b**2) % args.p == 0:
        raise SystemExit("Кривая вырождена: 4a^3+27b^2 = 0 (mod p)")
    G = tuple(args.G); target = tuple(args.t) if args.t else None
    theta = args.theta
    if args.autoangle:
        theta = auto_angle(G, args.a, args.b, args.p)
        print(f"автоугол: {theta:.1f}°")
    rowsA, hitA = billiard(G, args.a, args.b, args.p, args.n, target,
                           mode=args.mode, theta=theta)
    rowsB, G2, meetings = None, None, []
    if args.second:
        d = args.second
        G2 = add(G, G, args.a, args.p)
        for _ in range(d - 2):
            G2 = add(G2, G, args.a, args.p)
        rowsB, _ = billiard(G2, args.a, args.b, args.p, args.n, target,
                            mode=args.mode, theta=theta)
        meetings = find_meetings(rowsA, rowsB)
        print(f"второй мяч: G2 = {d}*G = {G2}, встречи на ударах: {meetings}")
    cfg = dict(a=args.a, b=args.b, p=args.p, G=G, G2=G2, d=args.second,
               target=target, pts=curve_points(args.a, args.b, args.p),
               period=order_of(G, args.a, args.p), rowsB=rowsB,
               mode=args.mode, theta=theta, hitB=None, meetings=meetings)
    print(f"порядок G = {cfg['period']}")

    if args.preview:
        upto = args.step if args.step is not None else len(rowsA) - 1
        fig = mfig.Figure(figsize=(16, 7.5))
        draw_scene(fig, cfg, rowsA, upto,
                   dict(scheme=not args.no_scheme, field=True,
                        torus=not args.no_3d),
                   second_on=bool(rowsB), meetings=meetings)
        fig.savefig(args.preview, dpi=140, bbox_inches="tight")
        print(f"превью сохранено: {args.preview}")
        return

    if QT is None:
        raise SystemExit("Не найден PyQt5 или PySide6.\n"
                         "Установите:  pip install PyQt5\n"
                         "или сохраните кадр:  python torus_billiard_gui.py --preview shot.png")
    app = QtWidgets.QApplication(sys.argv)
    win = App(); win.show()
    sys.exit(app.exec_() if QT == "PyQt5" else app.exec())

if __name__ == "__main__":
    main()
