#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# БИЛЬЯРД НА БУБЛИКЕ — анимированная версия (Qt + matplotlib).
#
# Четыре панели:
#   поле F_p    — один шаг анимируется намоткой нити (видны витки через край),
#                 пауза, намотка стирается, остаётся кратчайшая хорда (тумблер);
#   схема над R — построение удара: секущая/касательная через мяч P и клюшку G,
#                 третий корень R, отражение R' (сдвинута правее и расширена);
#   бублик №1   — 3D-бублик, общий вид: те же линии, что на поле;
#   бублик №2   — тот же бублик с высоты птичьего полёта (вид сверху).
#
# Запуск:
#   python torus_billiard_gui.py -p 97 -a 2 -b 2 -G 0 14 -n 60 --mode angle --autoangle --second 6
#   python torus_billiard_gui.py -p 17 -a 2 -b 2 -G 5 1 -n 18
#   python torus_billiard_gui.py -p 97 --mode angle --autoangle --preview
#
# Зависимости: PyQt5 или PySide6, matplotlib, numpy.

import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.figure as mfig

QT = None
try:
    from PyQt5 import QtWidgets, QtCore
    QT = "PyQt5"
except ImportError:
    try:
        from PySide6 import QtWidgets, QtCore
        QT = "PySide6"
    except ImportError:
        QT = None

C_A_PT    = "#1c4e9c"   # точки мяча A
C_A_WRAP  = "#e8721c"   # удары A с витками
C_A_PLAIN = "#3f6fb5"   # удары A без витков
C_B_PT    = "#2e7d32"   # точки мяча B
C_B_WRAP  = "#c2185b"   # удары B с витками
C_B_PLAIN = "#66bb6a"   # удары B без витков
C_MEET    = "#f9a825"   # встречи мячей
C_CURVE   = "#c62828"   # кривая на схеме

# ---------------------- пресеты кривых ----------------------------------
# Каждый пресет: модуль, a, b, готовый генератор G, число ударов по умолчанию
# и короткая пометка для панели. Генераторы подобраны с максимальным порядком.

PRESETS = [
    dict(name="1 · p=17, y²=x³+2x+2 (учебная)",
         p=17, a=2, b=2, G=(5, 1), n=18,
         note="порядок 19 = простое; над R — одна петля"),
    dict(name="2 · p=97, y²=x³+2x+2",
         p=97, a=2, b=2, G=(0, 83), n=60,
         note="порядок 115; над R — одна петля"),
    dict(name="3 · p=97, y²=x³-4x+2 (две петли)",
         p=97, a=-4, b=2, G=(1, 22), n=60,
         note="порядок 94; над R — ДВЕ петли: сравните форму!"),
    dict(name="4 · p=101, y²=x³+7 (как secp256k1)",
         p=101, a=0, b=7, G=(4, 24), n=50,
         note="порядок 102; настоящая кривая биткоина — та же форма уравнения"),
    dict(name="5 · p=89, y²=x³+3x+5 (простой порядок)",
         p=89, a=3, b=5, G=(0, 70), n=88,
         note="порядок 89 = простое: вся группа — один цикл"),
    dict(name="6 · p=43, y²=x³+x+1 (составной порядок)",
         p=43, a=1, b=1, G=(0, 1), n=33,
         note="порядок 34 = 2·17: цикл распадается — так бывает"),
    dict(name="7 · p=2027, y²=x³+2x+6 (боевая кривая CTF)",
         p=2027, a=2, b=6, G=(1, 3), n=2026,
         note="порядок 2026 = 2·1013; полный цикл — мишень «Новогоднего бильярда 2027»"),
]
CUSTOM = "— свои параметры —"
PRESET_NAMES = [c["name"] for c in PRESETS] + [CUSTOM]

def pick_generator(a, b, p):
    """Точка максимального порядка (генератор, если группа циклична)."""
    best, bo = None, 0
    for G in curve_points(a, b, p):
        o = order_of(G, a, p)
        if o and o > bo:
            best, bo = G, o
    return best, bo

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
        if (2*y1) % p == 0:
            return None                                # вертикальная касательная: точка порядка 2
        lam = (3*x1*x1 + a) * pow(2*y1, -1, p) % p     # касательная
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, p) % p      # секущая
    x3 = (lam*lam - x1 - x2) % p                       # Виет: третий корень
    y3 = (lam*(x1 - x3) - y1) % p                      # отражение от борта
    return (x3, y3)

def order_of(G, a, p, limit=None):
    # Наименьшее k, при котором k*G = O. После i-го сложения P = (i+1)*G,
    # поэтому первое None даёт порядок i+1.
    limit = limit or 4*p
    P, i = G, 1
    while i <= limit:
        P = add(P, G, a, p)
        if P is None:
            return i + 1
        i += 1
    return None

def sqrt_mod(c, p):
    # Квадратный корень по модулю простого p (None, если не существует).
    c %= p
    if c == 0: return 0
    if pow(c, (p-1)//2, p) != 1: return None
    if p % 4 == 3:
        return pow(c, (p+1)//4, p)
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
    # Все точки кривой (mod p), O(p log p).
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

def mul(G, k, a, p):
    R = None
    Q = G
    while k:
        if k & 1:
            R = add(R, Q, a, p)
        Q = add(Q, Q, a, p)
        k >>= 1
    return R

# ------------------- бильярд с подъёмом на накрывающую ------------------

def billiard(G, a, b, p, n, target=None, mode="shortest", theta=None):
    # Удары P -> P+G. Поля записи:
    #   k       номер удара (после k ударов мяч в (k+1)*G, старт в G);
    #   P       позиция mod p (None = O);
    #   L       поднятые координаты на накрывающей (конец намотанного сегмента);
    #   vx,vy   поднятый сегмент этого удара (в режиме angle — с витками);
    #   cdx,cdy кратчайшая хорда этого удара (остаётся на графике);
    #   cx,cy   пересечения кромки за удар; tx,ty — накопленные.
    if not on_curve(G, a, b, p):
        raise ValueError("точка %s не лежит на кривой mod %d" % (G, p))
    th = np.deg2rad(theta) if theta is not None else None
    ct, st = (np.cos(th), np.sin(th)) if th is not None else (None, None)
    rows = [dict(k=0, P=G, L=(float(G[0]), float(G[1])),
                 vx=0.0, vy=0.0, cdx=0.0, cdy=0.0, cx=0, cy=0, tx=0, ty=0)]
    P = G; Lx, Ly = float(G[0]), float(G[1])
    tx = ty = 0
    hit_at = None
    for k in range(1, n + 1):
        Pn = add(P, G, a, p)
        if P is None:
            # мяч был в O; удар возвращает его в G: перенос нити к ближайшей копии
            kx = int(round((Lx - G[0]) / p)); ky = int(round((Ly - G[1]) / p))
            Lx, Ly = G[0] + kx*p, G[1] + ky*p
            rows.append(dict(k=k, P=G, L=(Lx, Ly), vx=0.0, vy=0.0,
                             cdx=0.0, cdy=0.0, cx=0, cy=0, tx=tx, ty=ty))
            P = G
            if target is not None and G == target and hit_at is None:
                hit_at = k
            continue
        if Pn is None:
            rows.append(dict(k=k, P=None, L=(Lx, Ly), vx=0.0, vy=0.0,
                             cdx=0.0, cdy=0.0, cx=0, cy=0, tx=tx, ty=ty))
            P = None
            continue
        cdx = nearest_delta(Pn[0] - P[0], p)
        cdy = nearest_delta(Pn[1] - P[1], p)
        vx, vy = cdx, cdy
        if mode == "angle" and th is not None:
            kx0 = int(np.floor((Lx - Pn[0]) / p))
            ky0 = int(np.floor((Ly - Pn[1]) / p))
            best = None
            for kx in range(kx0 - 2, kx0 + 4):
                for ky in range(ky0 - 2, ky0 + 4):
                    wx = Pn[0] + kx*p - Lx; wy = Pn[1] + ky*p - Ly
                    if abs(wx) < 1e-9 and abs(wy) < 1e-9:
                        continue
                    if wx*ct + wy*st <= 1e-9:   # виток должен идти вперёд по углу
                        continue
                    ang = np.arctan2(wy, wx)
                    d = abs((ang - th + np.pi) % (2*np.pi) - np.pi)
                    if best is None or d < best[0]:
                        best = (d, wx, wy)
            if best is not None:
                vx, vy = best[1], best[2]
        cx = int(np.floor((Lx + vx) / p)) - int(np.floor(Lx / p))
        cy = int(np.floor((Ly + vy) / p)) - int(np.floor(Ly / p))
        Lx, Ly = Lx + vx, Ly + vy
        P = Pn
        tx += cx; ty += cy
        rows.append(dict(k=k, P=P, L=(Lx, Ly), vx=vx, vy=vy, cdx=cdx, cdy=cdy,
                         cx=cx, cy=cy, tx=tx, ty=ty))
        if target is not None and P == target and hit_at is None:
            hit_at = k
    return rows, hit_at

def auto_angle(G, a, b, p):
    # Угол средней намотки за полный цикл.
    N = order_of(G, a, p) or 4*p
    rows, _ = billiard(G, a, b, p, N)
    sx = sy = 0.0
    for i in range(1, len(rows)):
        P0, P1 = rows[i-1]["P"], rows[i]["P"]
        if P0 is None or P1 is None:
            continue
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

# ------------------- проекция на вещественную кривую --------------------

class CurveView:
    # Все точки проецируются на правую ветку вещественной кривой:
    # xr = x0 + (x mod p)/p * span,  yr = ±sqrt(f(xr)) — считаем ИЗ уравнения,
    # поэтому маркеры лежат ровно на красной линии.
    def __init__(self, a, b):
        self.a, self.b = a, b
        roots = [r.real for r in np.roots([1, 0, a, b]) if abs(r.imag) < 1e-9]
        self.x0 = max(roots) if roots else -float(np.cbrt(abs(b) + 1))
        self.span = 5.0
        # левая граница рисования: захватываем овальную ветку, если кривая
        # имеет три вещественных корня (форма "две петли")
        self.xmin = (min(roots) - 1.0) if roots else (self.x0 - 3.5)

    def f(self, x):
        return x**3 + self.a*x + self.b

    def proj(self, P, p):
        u = (P[0] % p) / p
        xr = self.x0 + u * self.span
        sgn = 1.0 if (P[1] % p) > p/2 else -1.0
        return np.array([xr, sgn * np.sqrt(self.f(xr))])

    def draw_curve(self, ax):
        xs = np.linspace(self.xmin, self.x0 + self.span + 0.4, 900)
        f = self.f(xs)
        m = f >= 0
        ax.plot(xs[m], np.sqrt(f[m]), color=C_CURVE, lw=1.8, zorder=1)
        ax.plot(xs[m], -np.sqrt(f[m]), color=C_CURVE, lw=1.8, zorder=1)
        ax.axhline(0, color="gray", lw=0.6, alpha=0.5)
        ax.set_xticks([]); ax.set_yticks([])

TORUS = None   # кэш сетки поверхности бублика

def torus_mesh():
    global TORUS
    if TORUS is None:
        R, r = 2.0, 0.8
        U, V = np.meshgrid(np.linspace(0, 2*np.pi, 60), np.linspace(0, 2*np.pi, 24))
        TORUS = ((R + r*np.cos(V))*np.cos(U), (R + r*np.cos(V))*np.sin(U), r*np.sin(V))
    return TORUS

def _split_wrapped(samples, p):
    # Разрезает полилинию в местах скачка через край.
    runs, cur = [], [samples[0]]
    for prev, cpt in zip(samples, samples[1:]):
        if abs(cpt[0] - prev[0]) > p/2 or abs(cpt[1] - prev[1]) > p/2:
            runs.append(cur); cur = [cpt]
        else:
            cur.append(cpt)
    runs.append(cur)
    return runs

def _wound_runs(L0, vx, vy, prog, p, nsamp=48):
    # Намотанный сегмент L0 -> L0+prog*(vx,vy), свёрнутый в квадрат [0,p).
    m = max(8, int(prog * nsamp) + 2)
    t = np.linspace(0.0, prog, m)
    xs = L0[0] + vx*t
    ys = L0[1] + vy*t
    samples = [(xx % p, yy % p) for xx, yy in zip(xs, ys)]
    return _split_wrapped(samples, p)

def _wrap_copies(dx, dy, p):
    mx = max(1, int(np.ceil(abs(dx)/p)))
    my = max(1, int(np.ceil(abs(dy)/p)))
    return range(-mx, mx+1), range(-my, my+1)

# ------------------------ панель 1: схема над R -------------------------

def draw_scheme(ax, cfg, P, G, color, label, stage):
    # stage 0: линия; 1: + третий корень R; 2: + отражение R'.
    ax.clear()
    cfg["cv"].draw_curve(ax)
    if P is None:
        ax.set_title(label + ": мяч в O — следующий удар вернёт в клюшку", fontsize=9)
        return
    p, a = cfg["p"], cfg["a"]
    Pp = cfg["cv"].proj(P, p); Gp = cfg["cv"].proj(G, p)
    if abs(Pp[0] - Gp[0]) < 1e-9:                      # вертикальный удар
        ax.plot([Pp[0], Pp[0]], [Pp[1], Gp[1]], ls="--", color=color, lw=1.6, zorder=3)
        ax.scatter([Pp[0], Gp[0]], [Pp[1], Gp[1]], s=70, c=color, zorder=5)
        ax.set_title(label + ": вертикальный удар, P + G = O", fontsize=9)
        return
    if P == G:
        lam = (3*Pp[0]**2 + a) / (2*Pp[1]); kind = "касательная (2P)"
    else:
        lam = (Gp[1] - Pp[1]) / (Gp[0] - Pp[0]); kind = "секущая"
    x3 = lam*lam - Pp[0] - Gp[0]
    yR = Pp[1] + lam*(x3 - Pp[0])
    xext = np.array([min(Pp[0], Gp[0]) - 0.3, max(x3, Gp[0]) + 0.3])
    ax.plot(xext, Pp[1] + lam*(xext - Pp[0]), color=color, lw=1.4, alpha=0.95, zorder=3)
    ax.scatter([Pp[0], Gp[0]], [Pp[1], Gp[1]], s=70, c=color, zorder=5)
    if stage >= 1:
        ax.scatter([x3], [yR], s=100, facecolors="none", edgecolors=color, lw=1.8, zorder=6)
        ax.annotate("R", (x3, yR), xytext=(6, 6), textcoords="offset points",
                    color=color, fontsize=9)
    if stage >= 2:
        ax.plot([x3, x3], [yR, -yR], ls=":", color=color, lw=1.6, zorder=4)
        ax.scatter([x3], [-yR], s=130, marker="*", c=color, zorder=7)
        ax.annotate("R'", (x3, -yR), xytext=(6, -14), textcoords="offset points",
                    color=color, fontsize=9)
    ax.set_title(label + ": " + kind + " → R → отражение", fontsize=9)

# ------------------------ панель 2: поле F_p ----------------------------

def ball_pos(rows, upto, wnd):
    # Текущее положение мяча: во время намотки — интерполированное.
    if wnd is not None:
        L0, vx, vy, prog = wnd["L0"], wnd["vx"], wnd["vy"], wnd["prog"]
        return ((L0[0] + prog*vx) % wnd["p"], (L0[1] + prog*vy) % wnd["p"])
    P = rows[upto]["P"]
    return None if P is None else (P[0], P[1])

def draw_field(ax, cfg, rowsA, upto, rowsB=None, meetings=(),
               windA=None, windB=None, chords=True, n_total=None):
    p, pts = cfg["p"], cfg["pts"]
    ax.clear()
    ax.scatter([q[0] for q in pts], [q[1] for q in pts], s=9, c="#cfe3ff", zorder=1)
    specs = [("A", rowsA, C_A_WRAP, C_A_PLAIN, C_A_PT, windA)]
    if rowsB is not None:
        specs.append(("B", rowsB, C_B_WRAP, C_B_PLAIN, C_B_PT, windB))
    for tag, rowsX, cw, cp, cpt, wnd in specs:
        if chords:
            for i in range(1, upto + 1):
                if rowsX[i]["P"] is None or rowsX[i-1]["P"] is None:
                    continue
                dx, dy = rowsX[i]["cdx"], rowsX[i]["cdy"]
                if abs(dx) < 1e-9 and abs(dy) < 1e-9:
                    continue
                col = cw if (rowsX[i]["cx"] or rowsX[i]["cy"]) else cp
                P0 = rowsX[i-1]["P"]
                kxs, kys = _wrap_copies(dx, dy, p)
                for kx in kxs:
                    for ky in kys:
                        ax.plot([P0[0] + kx*p, P0[0] + kx*p + dx],
                                [P0[1] + ky*p, P0[1] + ky*p + dy],
                                "-", color=col, lw=1.7 if i == upto else 1.0,
                                alpha=1.0 if i == upto else 0.55, zorder=2,
                                solid_capstyle="round")
        if wnd is not None:
            for run in _wound_runs(wnd["L0"], wnd["vx"], wnd["vy"], wnd["prog"], p):
                if len(run) > 1:
                    ax.plot([q[0] for q in run], [q[1] for q in run],
                            color=wnd["color"], lw=2.6, alpha=0.95, zorder=3,
                            solid_capstyle="round")
        seen = set()
        step_lab = max(1, (n_total or len(rowsX) - 1) // 20)
        for k in range(upto + 1):
            P = rowsX[k]["P"]
            if P is None or P in seen:
                continue
            seen.add(P)
            ax.scatter([P[0]], [P[1]], s=24, c=cpt, zorder=4)
            if p <= 60 or k % step_lab == 0:
                ax.annotate(str(k), (P[0], P[1]), fontsize=7, xytext=(4, 4),
                            textcoords="offset points", color=cpt)
        bp = ball_pos(rowsX, upto, wnd)
        if bp is not None:
            ax.scatter([bp[0]], [bp[1]], s=190, marker="*", c=cpt, zorder=6,
                       edgecolors="black", linewidths=0.5)
    for k in meetings:
        if k <= upto and rowsB is not None and rowsA[k]["P"] is not None:
            P = rowsA[k]["P"]
            ax.scatter([P[0]], [P[1]], s=140, marker="D", c=C_MEET,
                       edgecolors="black", linewidths=0.6, zorder=7)
    if cfg["target"]:
        ax.scatter([cfg["target"][0]], [cfg["target"][1]], s=160, marker="P",
                   c="#2e7d32", zorder=6)
    ax.set_xlim(-2, p + 1); ax.set_ylim(-2, p + 1)
    ax.set_xticks(range(0, p, max(1, p//10)))
    ax.set_yticks(range(0, p, max(1, p//10)))
    ax.grid(True, ls=":", alpha=0.35)
    for s in (0, p):
        ax.axhline(s, color="#7b1fa2", lw=2.2, alpha=0.55)
        ax.axvline(s, color="#7b1fa2", lw=2.2, alpha=0.55)
    ax.set_title("ударов: %d/%d" % (upto, n_total or len(rowsA) - 1), fontsize=10)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_aspect("equal")

# ------------------------ панель 3: бублик (3D) -------------------------

def draw_torus(ax, cfg, rowsA, upto, rowsB=None, meetings=(),
               windA=None, windB=None, chords=True,
               title="намотка на бублик", elev=28, azim=-60):
    p = cfg["p"]
    R, r = 2.0, 0.8
    X, Y, Z = torus_mesh()
    ax.clear()
    ax.plot_surface(X, Y, Z, color="#e8eaf6", alpha=0.22, linewidth=0)
    def m3(x, y):
        th = 2*np.pi*x/p; ph = 2*np.pi*y/p
        return (R + r*np.cos(ph))*np.cos(th), (R + r*np.cos(ph))*np.sin(th), r*np.sin(ph)
    specs = [("A", rowsA, C_A_WRAP, C_A_PLAIN, C_A_PT, windA)]
    if rowsB is not None:
        specs.append(("B", rowsB, C_B_WRAP, C_B_PLAIN, C_B_PT, windB))
    for tag, rowsX, cw, cp, cpt, wnd in specs:
        if chords:
            for i in range(1, upto + 1):
                if rowsX[i]["P"] is None or rowsX[i-1]["P"] is None:
                    continue
                dx, dy = rowsX[i]["cdx"], rowsX[i]["cdy"]
                if abs(dx) < 1e-9 and abs(dy) < 1e-9:
                    continue
                col = cw if (rowsX[i]["cx"] or rowsX[i]["cy"]) else cp
                P0 = rowsX[i-1]["P"]
                t = np.linspace(0, 1, 24)
                th = 2*np.pi*P0[0]/p + 2*np.pi*dx/p*t
                ph = 2*np.pi*P0[1]/p + 2*np.pi*dy/p*t
                ax.plot((R + r*np.cos(ph))*np.cos(th), (R + r*np.cos(ph))*np.sin(th),
                        r*np.sin(ph), color=col, lw=1.7 if i == upto else 1.0,
                        alpha=1.0 if i == upto else 0.55)
        if wnd is not None:
            t = np.linspace(0, wnd["prog"], max(8, int(wnd["prog"]*40) + 2))
            th = 2*np.pi*(wnd["L0"][0] + wnd["vx"]*t)/p
            ph = 2*np.pi*(wnd["L0"][1] + wnd["vy"]*t)/p
            ax.plot((R + r*np.cos(ph))*np.cos(th), (R + r*np.cos(ph))*np.sin(th),
                    r*np.sin(ph), color=wnd["color"], lw=2.4, alpha=0.95)
        seen = set()
        for k in range(upto + 1):
            P = rowsX[k]["P"]
            if P is None or P in seen:
                continue
            seen.add(P)
            ax.scatter(*m3(P[0], P[1]), s=20, c=cpt)
        bp = ball_pos(rowsX, upto, wnd)
        if bp is not None:
            ax.scatter(*m3(bp[0], bp[1]), s=130, marker="*", c=cpt,
                       edgecolors="black", linewidths=0.5)
    for k in meetings:
        if k <= upto and rowsB is not None and rowsA[k]["P"] is not None:
            P = rowsA[k]["P"]
            ax.scatter(*m3(P[0], P[1]), s=110, marker="D", c=C_MEET,
                       edgecolors="black", linewidths=0.6)
    ax.set_title(title, fontsize=10)
    ax.set_axis_off(); ax.view_init(elev=elev, azim=azim)

# ------------------- сборка кадра (GUI и превью) ------------------------

def render(fig, cfg, state):
    # state: dict(step, phase, prog, rowsA, rowsB, meetings, n, chords, show3d)
    fig.clear()
    show3d = state["show3d"]
    if show3d:
        gs = fig.add_gridspec(1, 4, width_ratios=(1.0, 1.45, 1.1, 1.1))
        ax2 = fig.add_subplot(gs[0, 0])                   # поле F_p
        ax1 = fig.add_subplot(gs[0, 1])                   # схема над R: сдвинута правее и шире
        ax3 = fig.add_subplot(gs[0, 2], projection="3d")  # бублик: общий вид
        ax4 = fig.add_subplot(gs[0, 3], projection="3d")  # бублик: вид сверху
    else:
        gs = fig.add_gridspec(1, 2, width_ratios=(1.0, 1.45))
        ax2 = fig.add_subplot(gs[0, 0])
        ax1 = fig.add_subplot(gs[0, 1])
        ax3 = ax4 = None
    k = state["step"]
    phase = state["phase"]
    rowsA, rowsB, n = state["rowsA"], state["rowsB"], state["n"]
    chords = state["chords"]
    if phase == "done":
        k = n
        upto = n
    elif phase in ("chord", "pause"):
        upto = k          # хорда текущего удара уже построена
    else:
        upto = k - 1 if k > 0 else 0

    # ---- намотка текущего шага (если она идёт/завершена) ----
    windA = windB = None
    if phase in ("wind",):
        windA = dict(L0=rowsA[k-1]["L"], vx=rowsA[k]["vx"], vy=rowsA[k]["vy"],
                     prog=state["prog"], color=C_A_WRAP, p=cfg["p"])
        if rowsB is not None:
            windB = dict(L0=rowsB[k-1]["L"], vx=rowsB[k]["vx"], vy=rowsB[k]["vy"],
                         prog=state["prog"], color=C_B_WRAP, p=cfg["p"])

    # ---- панель 1: схема построения ----
    if phase == "scheme":
        stage = min(2, state["tick"])
        draw_scheme(ax1, cfg, rowsA[k-1]["P"], cfg["G"], C_A_PLAIN, "мяч A", stage)
        if rowsB is not None:
            draw_scheme(ax1, cfg, rowsB[k-1]["P"], rowsB[0]["P"], C_B_PLAIN, "мяч B", stage)
    else:
        draw_scheme(ax1, cfg, rowsA[k]["P"] if k <= n else None, cfg["G"],
                    C_A_PLAIN, "мяч A", 2)
        if rowsB is not None:
            draw_scheme(ax1, cfg, rowsB[k]["P"] if k <= n else None, rowsB[0]["P"],
                        C_B_PLAIN, "мяч B", 2)

    # ---- панель 2: поле F_p ----
    draw_field(ax2, cfg, rowsA, upto, rowsB=rowsB, meetings=state["meetings"],
               windA=windA, windB=windB, chords=chords, n_total=n)

    # ---- панели 3 и 4: два бублика (общий вид и вид сверху) ----
    if ax3 is not None:
        draw_torus(ax3, cfg, rowsA, upto, rowsB=rowsB, meetings=state["meetings"],
                   windA=windA, windB=windB, chords=chords,
                   title="бублик: общий вид", elev=28, azim=-60)
    if ax4 is not None:
        draw_torus(ax4, cfg, rowsA, upto, rowsB=rowsB, meetings=state["meetings"],
                   windA=windA, windB=windB, chords=chords,
                   title="бублик: вид сверху", elev=90, azim=-90)

    title = ("y² = x³ + %d·x + %d  (mod %d)   G = %s   порядок = %d"
             % (cfg["a"], cfg["b"], cfg["p"], cfg["G"], cfg["period"]))
    if cfg["target"]:
        title += "   цель %s" % (cfg["target"],)
    fig.suptitle(title, fontsize=11, fontweight="bold")

def wind_frames(rowsA, rowsB, k):
    # Сколько кадров длится намотка шага k: пропорционально числу витков.
    wk = 4 + 10*max(abs(rowsA[k]["cx"]), abs(rowsA[k]["cy"]))
    if rowsB is not None:
        wk = max(wk, 4 + 10*max(abs(rowsB[k]["cx"]), abs(rowsB[k]["cy"])))
    return min(wk, 70)

def status_text(cfg, state):
    k = state["step"]
    rowsA, rowsB = state["rowsA"], state["rowsB"]
    ra = rowsA[min(k, len(rowsA)-1)]
    s = "удар %d/%d   мяч A: (%d, %s)   обX=%d обY=%d   ∑X=%d ∑Y=%d" % (
        min(k, len(rowsA)-1), state["n"], ra["P"][0] if ra["P"] else -1,
        ra["P"][1] if ra["P"] else "O", ra["cx"], ra["cy"], ra["tx"], ra["ty"])
    if rowsB is not None:
        rb = rowsB[min(k, len(rowsB)-1)]
        s += "   |   мяч B: (%d, %s)   ∑X=%d ∑Y=%d" % (
            rb["P"][0] if rb["P"] else -1, rb["P"][1] if rb["P"] else "O",
            rb["tx"], rb["ty"])
    if state["meetings"]:
        s += "   |   встречи: %s" % (state["meetings"][:6],)
    if cfg["hit_at"] is not None:
        s += "   |   ЦЕЛЬ на ударе %d" % cfg["hit_at"]
    return s

# ------------------------------ GUI -------------------------------------

if QT is not None:
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

    class App(QtWidgets.QWidget):
        def __init__(self, args):
            super().__init__()
            self.setWindowTitle("Бильярд на бублике — эллиптическая кривая (mod p)")
            self.resize(1740, 800)
            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(self.tick)
            self._build_panel(args)
            self.fig = mfig.Figure(figsize=(14.0, 6.0))
            self.canvas = FigureCanvasQTAgg(self.fig)
            right = QtWidgets.QVBoxLayout()
            right.addWidget(self.canvas)
            wrap = QtWidgets.QWidget(); wrap.setLayout(right)
            lay = QtWidgets.QHBoxLayout(self)
            lay.addWidget(self._panel_widget, 0)
            lay.addWidget(wrap, 1)
            self.rebuild()
            if args.autostart:
                self._start()

        def _build_panel(self, args):
            f = QtWidgets.QFormLayout()
            def spin(lo, hi, val):
                w = QtWidgets.QSpinBox(); w.setRange(lo, hi); w.setValue(val)
                w.setMinimumWidth(90); return w
            self._preset_lock = False
            self.curve_cb = QtWidgets.QComboBox()
            self.curve_cb.addItems(PRESET_NAMES)
            for j, c in enumerate(PRESETS):
                self.curve_cb.setItemData(j, c["note"] + "  ·  ударов по умолчанию: %d" % c["n"],
                                          QtCore.Qt.ToolTipRole)
            self._preset_lock = True
            if args.preset is not None:
                self.curve_cb.setCurrentIndex(args.preset)
            elif args.random:
                self.curve_cb.setCurrentIndex(len(PRESET_NAMES) - 1)
            else:
                self.curve_cb.setCurrentIndex(1)
            self._preset_lock = False
            f.addRow("кривая", self.curve_cb)
            self.curve_cb.currentIndexChanged.connect(self._on_preset)
            self.b_rand = QtWidgets.QPushButton("случайная кривая")
            self.b_rand.clicked.connect(self._random_curve)
            f.addRow("", self.b_rand)
            self.i_p  = spin(3, 100000, args.p)
            self.i_a  = spin(-99, 99, args.a)
            self.i_b  = spin(-99, 99, args.b)
            self.i_gx = spin(0, 100000, args.G[0])
            self.i_gy = spin(0, 100000, args.G[1])
            self.i_n  = spin(1, 5000, args.n)
            self.i_tx = spin(-1, 100000, args.t[0] if args.t else -1)
            self.i_ty = spin(-1, 100000, args.t[1] if args.t else -1)
            f.addRow("p (модуль)", self.i_p)
            f.addRow("a", self.i_a); f.addRow("b", self.i_b)
            f.addRow("Gx (клюшка)", self.i_gx); f.addRow("Gy", self.i_gy)
            for w in (self.i_p, self.i_a, self.i_b, self.i_gx, self.i_gy):
                w.valueChanged.connect(self._manual_edit)
            f.addRow("число ударов n", self.i_n)
            f.addRow("цель Tx (-1 = нет)", self.i_tx); f.addRow("цель Ty", self.i_ty)
            self.mode = QtWidgets.QComboBox()
            self.mode.addItems(["кратчайшие хорды", "намотка под углом"])
            self.mode.setCurrentIndex(0 if args.mode == "shortest" else 1)
            f.addRow("режим", self.mode)
            self.i_th = spin(0, 359, args.theta if args.theta else 270)
            f.addRow("угол намотки °", self.i_th)
            self.b_auto = QtWidgets.QPushButton("автоугол")
            self.b_auto.clicked.connect(self._auto)
            f.addRow("", self.b_auto)
            self.i_d = spin(1, 100000, args.second if args.second else 6)
            self.chk_second = QtWidgets.QCheckBox("второй мяч (независимый)")
            self.chk_second.setChecked(bool(args.second))
            f.addRow(self.chk_second, self.i_d)
            self.chk_chords = QtWidgets.QCheckBox("показывать кратчайшие хорды")
            self.chk_chords.setChecked(True)
            f.addRow("", self.chk_chords)
            self.chk_3d = QtWidgets.QCheckBox("вид на бублике (3D)")
            self.chk_3d.setChecked(True)
            f.addRow("", self.chk_3d)
            self.b_apply = QtWidgets.QPushButton("Построить / Сброс")
            self.b_apply.clicked.connect(self.rebuild)
            self.b_play = QtWidgets.QPushButton("▶ Старт")
            self.b_play.clicked.connect(self._toggle)
            self.b_step = QtWidgets.QPushButton("Шаг +")
            self.b_step.clicked.connect(self._step_full)
            self.b_end = QtWidgets.QPushButton("В конец")
            self.b_end.clicked.connect(self._to_end)
            row = QtWidgets.QHBoxLayout()
            for w in (self.b_apply, self.b_play, self.b_step, self.b_end):
                row.addWidget(w)
            f.addRow(row)
            self.sl_speed = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            self.sl_speed.setRange(10, 800); self.sl_speed.setValue(args.speed)
            f.addRow("задержка, мс", self.sl_speed)
            self.status = QtWidgets.QLabel("")
            self.status.setStyleSheet("font-family: monospace; font-size: 12px;")
            self._panel_widget = QtWidgets.QWidget()
            vbox = QtWidgets.QVBoxLayout(self._panel_widget)
            vbox.addLayout(f); vbox.addStretch(1); vbox.addWidget(self.status)

        # ---- пресеты кривых ----
        def _manual_edit(self):
            if self._preset_lock:
                return
            self._preset_lock = True
            self.curve_cb.setCurrentIndex(len(PRESET_NAMES) - 1)
            self._preset_lock = False

        def _on_preset(self, idx):
            if idx < 0 or idx >= len(PRESETS) or self._preset_lock:
                return
            c = PRESETS[idx]
            self._apply_params(c["p"], c["a"], c["b"], c["G"], c["n"])

        def _random_curve(self):
            import random
            primes = [53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101]
            for _ in range(200):
                p = random.choice(primes)
                a = random.randint(-4, 4); b = random.randint(0, 6)
                if (4*a**3 + 27*b**2) % p == 0:
                    continue
                G, o = pick_generator(a, b, p)
                if G is None or o < p // 2:
                    continue
                self._apply_params(p, a, b, G, min(o, 200))
                return

        def _apply_params(self, p, a, b, G, n):
            self._preset_lock = True
            self.i_p.setValue(p); self.i_a.setValue(a); self.i_b.setValue(b)
            self.i_gx.setValue(G[0]); self.i_gy.setValue(G[1])
            self.i_n.setValue(n)
            self._preset_lock = False
            self.rebuild()

        # ---- служебные ----
        def _cfg_rows(self):
            p = self.i_p.value(); a = self.i_a.value(); b = self.i_b.value()
            G = (self.i_gx.value(), self.i_gy.value())
            n = self.i_n.value()
            target = None
            if self.i_tx.value() >= 0:
                target = (self.i_tx.value(), self.i_ty.value())
            if (4*a**3 + 27*b**2) % p == 0:
                raise ValueError("кривая вырождена: 4a³+27b² ≡ 0 (mod p)")
            mode = "shortest" if self.mode.currentIndex() == 0 else "angle"
            theta = self.i_th.value() if mode == "angle" else None
            rowsA, hitA = billiard(G, a, b, p, n, target, mode, theta)
            rowsB = None
            if self.chk_second.isChecked():
                G2 = mul(G, self.i_d.value(), a, p)
                if G2 is None:
                    raise ValueError("d*G = O — возьмите другое d")
                rowsB, _ = billiard(G2, a, b, p, n, target, mode, theta)
            cfg = dict(a=a, b=b, p=p, G=G, pts=curve_points(a, b, p),
                       target=target, period=order_of(G, a, p), hit_at=hitA,
                       cv=CurveView(a, b))
            meetings = find_meetings(rowsA, rowsB) if rowsB else []
            return cfg, rowsA, rowsB, n, meetings

        def rebuild(self):
            try:
                cfg, rowsA, rowsB, n, meetings = self._cfg_rows()
            except ValueError as e:
                QtWidgets.QMessageBox.warning(self, "Ошибка параметров", str(e))
                return
            self.cfg, self.rowsA, self.rowsB, self.n = cfg, rowsA, rowsB, n
            self.meetings = meetings
            self.step = 1; self.phase = "scheme"; self.tick_n = 0
            self.playing = False
            self.b_play.setText("▶ Старт")
            self._draw()

        def _toggle(self):
            if self.playing:
                self.playing = False; self.timer.stop()
                self.b_play.setText("▶ Старт")
            else:
                if self.step > self.n:
                    self.rebuild()
                self.playing = True
                self.b_play.setText("❚❚ Пауза")
                self.timer.start(self.sl_speed.value())

        def _step_full(self):
            self.playing = False; self.timer.stop()
            self.b_play.setText("▶ Старт")
            if self.step <= self.n:
                self.step += 1; self.tick_n = 0
                if self.step > self.n:
                    self.step = self.n; self.phase = "done"
                else:
                    self.phase = "scheme"
            self._draw()

        def _to_end(self):
            self.playing = False; self.timer.stop()
            self.b_play.setText("▶ Старт")
            self.step = self.n; self.phase = "done"; self.tick_n = 0
            self._draw()

        def _auto(self):
            try:
                th = auto_angle((self.i_gx.value(), self.i_gy.value()),
                                self.i_a.value(), self.i_b.value(), self.i_p.value())
            except ValueError:
                return
            self.i_th.setValue(int(round(th)))
            self.rebuild()

        def tick(self):
            if self.phase == "scheme":
                self.tick_n += 1
                if self.tick_n > 3:
                    self.phase = "wind"; self.tick_n = 1
            elif self.phase == "wind":
                self.tick_n += 1
                wk = wind_frames(self.rowsA, self.rowsB, self.step)
                if self.tick_n > wk:
                    self.phase = "pause"; self.tick_n = 1
            elif self.phase == "pause":
                self.tick_n += 1
                if self.tick_n > 2:
                    self.phase = "chord"; self.tick_n = 1
            elif self.phase == "chord":
                self.tick_n += 1
                if self.tick_n > 2:
                    self.step += 1; self.tick_n = 0
                    self.phase = "scheme" if self.step <= self.n else "done"
            self._draw()

        def _draw(self):
            state = dict(step=self.step, phase=self.phase, prog=0.0,
                         rowsA=self.rowsA, rowsB=self.rowsB, meetings=self.meetings,
                         n=self.n, chords=self.chk_chords.isChecked(),
                         show3d=self.chk_3d.isChecked(), tick=self.tick_n)
            if self.phase == "wind":
                wk = wind_frames(self.rowsA, self.rowsB, self.step)
                state["prog"] = min(1.0, self.tick_n / max(1, wk))
            if self.phase == "done":
                state["step"] = self.n
            render(self.fig, self.cfg, state)
            self.canvas.draw_idle()
            self.status.setText(status_text(self.cfg, state))

# ------------------------------ CLI -------------------------------------

def cli_frame(cfg, rowsA, rowsB, n, meetings, k, phase, prog, fname, show3d=True):
    state = dict(step=k, phase=phase, prog=prog, rowsA=rowsA, rowsB=rowsB,
                 meetings=meetings, n=n, chords=True, show3d=show3d, tick=2)
    fig = mfig.Figure(figsize=(17.5, 5.8))
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    FigureCanvasAgg(fig)
    render(fig, cfg, state)
    fig.savefig(fname, dpi=130, bbox_inches="tight")
    print("кадр сохранён:", fname)

def main():
    ap = argparse.ArgumentParser(description="Бильярд на бублике: анимированные три панели")
    ap.add_argument("--preset", type=int, default=None, metavar="N",
                    help="номер пресета кривой (1..7); без флага — пресет 2")
    ap.add_argument("--random", action="store_true",
                    help="случайная невырожденная кривая с хорошим генератором")
    ap.add_argument("-p", type=int, default=None)
    ap.add_argument("-a", type=int, default=None)
    ap.add_argument("-b", type=int, default=None)
    ap.add_argument("-G", type=int, nargs=2, metavar=("X","Y"), default=None)
    ap.add_argument("-n", type=int, default=None)
    ap.add_argument("-t", type=int, nargs=2, metavar=("X","Y"), default=None)
    ap.add_argument("--mode", choices=["shortest", "angle"], default="shortest")
    ap.add_argument("--theta", type=int, default=None)
    ap.add_argument("--autoangle", action="store_true")
    ap.add_argument("--second", type=int, default=None, help="второй мяч G2 = d*G")
    ap.add_argument("--speed", type=int, default=120, help="задержка кадров, мс")
    ap.add_argument("--autostart", action="store_true")
    ap.add_argument("--preview", action="store_true", help="сохранить кадры без окна")
    args = ap.parse_args()
    import random as _rnd
    if args.random:
        primes = [53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101]
        for _ in range(500):
            pp = _rnd.choice(primes)
            aa = _rnd.randint(-4, 4); bb = _rnd.randint(0, 6)
            if (4*aa**3 + 27*bb**2) % pp == 0:
                continue
            GG, oo = pick_generator(aa, bb, pp)
            if GG is not None and oo >= pp // 2:
                args.p, args.a, args.b, args.G, args.n = pp, aa, bb, list(GG), min(oo, 200)
                print("случайная кривая: p=%d a=%d b=%d G=%s порядок=%d" % (pp, aa, bb, GG, oo))
                break
    else:
        base = PRESETS[args.preset] if args.preset is not None and 0 <= args.preset < len(PRESETS) else PRESETS[1]
        args.p = args.p if args.p is not None else base["p"]
        args.a = args.a if args.a is not None else base["a"]
        args.b = args.b if args.b is not None else base["b"]
        args.G = args.G if args.G is not None else list(base["G"])
        args.n = args.n if args.n is not None else base["n"]
    if args.autoangle and args.theta is None:
        args.theta = int(round(auto_angle(tuple(args.G), args.a, args.b, args.p)))
        print("автоугол =", args.theta)
    if QT is None or args.preview:
        G = tuple(args.G); target = tuple(args.t) if args.t else None
        mode = args.mode
        theta = args.theta if mode == "angle" else None
        rowsA, _ = billiard(G, args.a, args.b, args.p, args.n, target, mode, theta)
        rowsB = None
        if args.second:
            G2 = mul(G, args.second, args.a, args.p)
            rowsB, _ = billiard(G2, args.a, args.b, args.p, args.n, target, mode, theta)
        cfg = dict(a=args.a, b=args.b, p=args.p, G=G, pts=curve_points(args.a, args.b, args.p),
                   target=target, period=order_of(G, args.a, args.p), hit_at=None,
                   cv=CurveView(args.a, args.b))
        meetings = find_meetings(rowsA, rowsB) if rowsB else []
        # кадр 1: шаг 1 — касательная, финальная стадия схемы
        cli_frame(cfg, rowsA, rowsB, args.n, meetings, 1, "chord", 1.0, "preview_step1.png")
        # кадр 2: намотка под углом в середине шага (витки видны)
        k = min(8, args.n)
        cli_frame(cfg, rowsA, rowsB, args.n, meetings, k, "wind", 0.5, "preview_wind.png")
        return
    app = QtWidgets.QApplication(sys.argv)
    win = App(args)
    win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
