
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
БИЛЬЯРД НА БУБЛИКЕ — интерактивная версия (Qt + matplotlib).

Кривая:  y^2 = x^3 + a*x + b  (mod p)
Удар:    P -> P + G  (секущая/касательная, теорема Виета, отражение от борта)
Тор:     поле F_p x F_p — квадрат с приклеенными краями.

Что показывает GUI:
  * слева — квадрат-поле: оранжевые трассеры пересекают край и входят
    с противоположной стороны (видно каждый виток);
  * справа — та же траектория, намотанная на 3D-бублик;
  * счётчики: обX / обY за текущий удар и накопленные суммы.

Запуск:
    python torus_billiard_gui.py                          # дефолт: p=97
    python torus_billiard_gui.py -p 17 -a 2 -b 2 -G 5 1 -n 18 -t 6 3
    python torus_billiard_gui.py -p 97 -a 2 -b 2 -G 0 14 -n 60 --preview shot.png

Зависимости: PyQt5 (или PySide6), matplotlib, numpy.
"""
import sys
import argparse

# --------------------------- Qt-бэкенд --------------------------------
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

# ---------------------- арифметика кривой ------------------------------

def on_curve(P, a, b, p):
    if P is None:
        return True
    x, y = P
    return (y*y - (x*x*x + a*x + b)) % p == 0

def add(P, Q, a, p):
    """Сложение точек; None — точка на бесконечности O (ноль группы)."""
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
    limit = limit or 20*p
    P, k = G, 0
    while k < limit:
        P = add(P, G, a, p); k += 1
        if P is None:
            return k
    return None

def nearest_delta(d, p):
    d = d % p
    return d - p if d > p/2 else d

def seg_crossings(P1, P2, p):
    """Сколько раз отрезок P1->P2 пересекает кромки тора (кратчайший путь)."""
    if P1 is None or P2 is None:
        return 0, 0
    res = []
    for c1, c2 in ((P1[0], P2[0]), (P1[1], P2[1])):
        d = nearest_delta(c2 - c1, p)
        lo, hi = sorted((c1, c1 + d))
        cnt = max(0, (hi // p) - (lo // p))
        res.append(cnt)
    return res[0], res[1]

def billiard(G, a, b, p, n, target=None):
    """Бьём от G n раз: 1G, 2G, ..., nG. Каждый удар — отдельная запись."""
    if not on_curve(G, a, b, p):
        raise ValueError(f"точка {G} не лежит на кривой mod {p}")
    rows = [(0, G, 0, 0, 0, 0)]
    P, tx, ty, hit_at = G, 0, 0, None
    for k in range(1, n+1):
        Pn = add(P, G, a, p)
        cx, cy = seg_crossings(P, Pn, p)
        P = Pn
        tx += cx; ty += cy
        rows.append((k, P, cx, cy, tx, ty))
        if target is not None and P == target and hit_at is None:
            hit_at = k
    return rows, hit_at

def curve_points(a, b, p):
    return [(x, y) for x in range(p) for y in range(p) if on_curve((x, y), a, b, p)]

# ------------------- отрисовка сцены (общая для GUI и превью) -----------

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.figure as mfig

def _wrap_copies(dx, dy, p):
    """Сдвиги копий сегмента, чтобы на квадрате было видно вход/выход за край."""
    mx = max(1, int(np.ceil(abs(dx)/p)))
    my = max(1, int(np.ceil(abs(dy)/p)))
    return range(-mx, mx+1), range(-my, my+1)

def draw_scene(fig, cfg, rows, upto, hit_at=None, show3d=True):
    """Рисует состояние 'после upto ударов' на переданной фигуре."""
    a, b, p, G = cfg["a"], cfg["b"], cfg["p"], cfg["G"]
    pts, target, period = cfg["pts"], cfg["target"], cfg["period"]
    n = len(rows) - 1

    fig.clear()
    if show3d:
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    else:
        ax1 = fig.add_subplot(1, 1, 1)
        ax2 = None

    cur = rows[upto][1]
    title = (f"y\u00b2 = x\u00b3 + {a}x + {b}  (mod {p})   "
             f"G = {G}   \u043f\u043e\u0440\u044f\u0434\u043e\u043a = {period}")
    if target is not None:
        title += f"   \u0446\u0435\u043b\u044c {target}"
    fig.suptitle(title, fontsize=11, fontweight="bold")

    # ---- левая панель: квадрат-поле с приклеенными краями ----
    ax1.scatter([q[0] for q in pts], [q[1] for q in pts],
                s=10, c="#cfe3ff", zorder=1, label="\u0442\u043e\u0447\u043a\u0438 \u043a\u0440\u0438\u0432\u043e\u0439")
    step_lab = max(1, n // 20)
    for i in range(1, upto+1):
        P0, P1 = rows[i-1][1], rows[i][1]
        if P0 is None or P1 is None:
            continue
        dx, dy = nearest_delta(P1[0]-P0[0], p), nearest_delta(P1[1]-P0[1], p)
        cx, cy = rows[i][2], rows[i][3]
        wraps = cx + cy > 0
        col = "#e8721c" if wraps else "#3f6fb5"
        lw  = 2.0 if i == upto else (1.4 if wraps else 0.9)
        al  = 1.0 if i == upto else (0.85 if wraps else 0.45)
        for kx in _wrap_copies(dx, dy, p)[0]:
            for ky in _wrap_copies(dx, dy, p)[1]:
                ax1.plot([P0[0]+kx*p, P0[0]+kx*p+dx],
                         [P0[1]+ky*p, P0[1]+ky*p+dy],
                         "-", color=col, lw=lw, alpha=al, zorder=2+i*0.01,
                         solid_capstyle="round")
    seen = set()
    for k in range(upto+1):
        P = rows[k][1]
        if P is None or P in seen:
            continue
        seen.add(P)
        ax1.scatter([P[0]], [P[1]], s=26, c="#1c4e9c", zorder=4)
        if p <= 60 or k % step_lab == 0 or k in (0, upto, n):
            ax1.annotate(str(k), (P[0], P[1]), fontsize=8,
                         xytext=(4, 4), textcoords="offset points", color="#1c4e9c")
    if cur is not None:
        ax1.scatter([cur[0]], [cur[1]], s=180, marker="*", c="#c62828", zorder=6,
                    label="\u043c\u044f\u0447 \u0441\u0435\u0439\u0447\u0430\u0441")
    if target:
        ax1.scatter([target[0]], [target[1]], s=160, marker="P", c="#2e7d32",
                    zorder=6, label="\u0446\u0435\u043b\u044c")
    ax1.set_xlim(-2, p+1); ax1.set_ylim(-2, p+1)
    ax1.set_xticks(range(0, p, max(1, p//10))); ax1.set_yticks(range(0, p, max(1, p//10)))
    ax1.grid(True, ls=":", alpha=0.35)
    for s in (0, p):
        ax1.axhline(s, color="#7b1fa2", lw=2.2, alpha=0.55)
        ax1.axvline(s, color="#7b1fa2", lw=2.2, alpha=0.55)
    ax1.set_title(f"\u0443\u0434\u0430\u0440\u043e\u0432: {upto}/{n}", fontsize=10)
    ax1.set_xlabel("x"); ax1.set_ylabel("y")
    ax1.legend(loc="upper right", fontsize=7)
    ax1.set_aspect("equal")

    # ---- правая панель: намотка на 3D-бублик ----
    if ax2 is not None:
        R, r = 2.0, 0.8
        U, V = np.meshgrid(np.linspace(0, 2*np.pi, 60), np.linspace(0, 2*np.pi, 24))
        ax2.plot_surface((R+r*np.cos(V))*np.cos(U), (R+r*np.cos(V))*np.sin(U), r*np.sin(V),
                         color="#e8eaf6", alpha=0.22, linewidth=0)
        def on_torus(x, y):
            th = 2*np.pi*x/p; ph = 2*np.pi*y/p
            return (R+r*np.cos(ph))*np.cos(th), (R+r*np.cos(ph))*np.sin(th), r*np.sin(ph)
        for q in pts[:: max(1, len(pts)//25)]:
            th = 2*np.pi*q[0]/p; vv = np.linspace(0, 2*np.pi, 40)
            ax2.plot((R+r*np.cos(vv))*np.cos(th), (R+r*np.cos(vv))*np.sin(th), r*np.sin(vv),
                     color="#cfe3ff", lw=0.35, alpha=0.5)
        for i in range(1, upto+1):
            P0, P1 = rows[i-1][1], rows[i][1]
            if P0 is None or P1 is None:
                continue
            dx, dy = nearest_delta(P1[0]-P0[0], p), nearest_delta(P1[1]-P0[1], p)
            cx, cy = rows[i][2], rows[i][3]
            col = "#e8721c" if cx + cy > 0 else "#3f6fb5"
            t = np.linspace(0, 1, 24)
            th = 2*np.pi*P0[0]/p + 2*np.pi*dx/p*t
            ph = 2*np.pi*P0[1]/p + 2*np.pi*dy/p*t
            ax2.plot((R+r*np.cos(ph))*np.cos(th), (R+r*np.cos(ph))*np.sin(th), r*np.sin(ph),
                     color=col, lw=1.5, alpha=0.9)
        for k in range(upto+1):
            P = rows[k][1]
            if P is None: continue
            ax2.scatter(*on_torus(*P), s=22, c="#1c4e9c")
        if cur is not None:
            ax2.scatter(*on_torus(*cur), s=140, c="#c62828", marker="*")
        ax2.set_title("\u043d\u0430\u043c\u043e\u0442\u043a\u0430 \u043d\u0430 \u0431\u0443\u0431\u043b\u0438\u043a", fontsize=10)
        ax2.set_axis_off(); ax2.view_init(elev=28, azim=-60)

# ----------------------------- GUI --------------------------------------

if QT is not None:
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.backends.backend_qtagg import NavigationToolbar2QT

    class App(QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("\u0411\u0438\u043b\u044c\u044f\u0440\u0434 \u043d\u0430 \u0431\u0443\u0431\u043b\u0438\u043a\u0435 \u2014 \u044d\u043b\u043b\u0438\u043f\u0442\u0438\u0447\u0435\u0441\u043a\u0430\u044f \u043a\u0440\u0438\u0432\u0430\u044f (mod p)")
            self.resize(1400, 700)
            self.rows, self.hit_at, self.upto = [], None, 0
            self.cfg = None

            # ---- панель управления ----
            panel = QtWidgets.QFormLayout()
            self.i_p   = QtWidgets.QSpinBox();  self.i_p.setRange(3, 100000);  self.i_p.setValue(97)
            self.i_a   = QtWidgets.QSpinBox();  self.i_a.setRange(-99, 99);    self.i_a.setValue(2)
            self.i_b   = QtWidgets.QSpinBox();  self.i_b.setRange(-99, 99);    self.i_b.setValue(2)
            self.i_gx  = QtWidgets.QSpinBox();  self.i_gx.setRange(0, 100000); self.i_gx.setValue(0)
            self.i_gy  = QtWidgets.QSpinBox();  self.i_gy.setRange(0, 100000); self.i_gy.setValue(14)
            self.i_n   = QtWidgets.QSpinBox();  self.i_n.setRange(1, 5000);    self.i_n.setValue(60)
            self.i_tx  = QtWidgets.QSpinBox();  self.i_tx.setRange(-1, 100000); self.i_tx.setValue(-1)
            self.i_ty  = QtWidgets.QSpinBox();  self.i_ty.setRange(-1, 100000); self.i_ty.setValue(-1)
            for w in (self.i_p, self.i_a, self.i_b, self.i_gx, self.i_gy, self.i_n, self.i_tx, self.i_ty):
                w.setMinimumWidth(90)
            panel.addRow("p (\u043c\u043e\u0434\u0443\u043b\u044c)", self.i_p)
            panel.addRow("a", self.i_a)
            panel.addRow("b", self.i_b)
            panel.addRow("G = (\u0433\u0440\u043e\u043c\u043c\u0438\u043d)", QtWidgets.QWidget())  # заголовок-строка ниже
            panel.addRow("Gx", self.i_gx)
            panel.addRow("Gy", self.i_gy)
            panel.addRow("\u0447\u0438\u0441\u043b\u043e \u0443\u0434\u0430\u0440\u043e\u0432 n", self.i_n)
            panel.addRow("\u0446\u0435\u043b\u044c Tx (-1 = \u043d\u0435\u0442)", self.i_tx)
            panel.addRow("\u0446\u0435\u043b\u044c Ty", self.i_ty)

            self.b_apply = QtWidgets.QPushButton("\u041f\u043e\u0441\u0442\u0440\u043e\u0438\u0442\u044c / \u0421\u0431\u0440\u043e\u0441")
            self.b_play  = QtWidgets.QPushButton("\u25b6 \u0421\u0442\u0430\u0440\u0442")
            self.b_step  = QtWidgets.QPushButton("\u0428\u0430\u0433 +")
            self.b_back  = QtWidgets.QPushButton("\u0428\u0430\u0433 \u2212")
            self.b_end   = QtWidgets.QPushButton("\u0412 \u043a\u043e\u043d\u0435\u0446")
            for btn in (self.b_apply, self.b_play, self.b_step, self.b_back, self.b_end):
                btn.setMinimumHeight(30)
            self.b_apply.clicked.connect(self.rebuild)
            self.b_play.clicked.connect(self.toggle_play)
            self.b_step.clicked.connect(lambda: self.step(+1))
            self.b_back.clicked.connect(lambda: self.step(-1))
            self.b_end.clicked.connect(self.to_end)

            self.sl = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            self.sl.setRange(10, 1500); self.sl.setValue(300)
            self.sl.setInvertedAppearance(True)     # вправо = быстрее
            self.lb_speed = QtWidgets.QLabel("\u0437\u0430\u0434\u0435\u0440\u0436\u043a\u0430: 300 \u043c\u0441")
            self.sl.valueChanged.connect(
                lambda v: self.lb_speed.setText(f"\u0437\u0430\u0434\u0435\u0440\u0436\u043a\u0430: {v} \u043c\u0441"))
            self.cbx3d = QtWidgets.QCheckBox("\u0432\u0438\u0434 \u043d\u0430 \u0431\u0443\u0431\u043b\u0438\u043a\u0435 (3D)")
            self.cbx3d.setChecked(True)
            self.cbx3d.stateChanged.connect(self.redraw)

            self.lb_stat = QtWidgets.QLabel("\u2014")
            self.lb_stat.setWordWrap(True)
            self.lb_stat.setStyleSheet("font-family: Consolas, monospace; font-size: 13px;")

            left = QtWidgets.QVBoxLayout()
            left.addLayout(panel)
            left.addWidget(self.b_apply)
            left.addWidget(self.b_play)
            hrow = QtWidgets.QHBoxLayout()
            for b in (self.b_step, self.b_back, self.b_end):
                hrow.addWidget(b)
            left.addLayout(hrow)
            left.addWidget(self.lb_speed); left.addWidget(self.sl)
            left.addWidget(self.cbx3d)
            left.addSpacing(8); left.addWidget(self.lb_stat, 1)

            # ---- холст ----
            self.fig = mfig.Figure(figsize=(12, 7))
            self.canvas = FigureCanvasQTAgg(self.fig)
            right = QtWidgets.QVBoxLayout()
            right.addWidget(NavigationToolbar2QT(self.canvas, self))
            right.addWidget(self.canvas, 1)

            root = QtWidgets.QHBoxLayout(self)
            lp = QtWidgets.QWidget(); lp.setLayout(left); lp.setFixedWidth(260)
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
                raise ValueError("\u041a\u0440\u0438\u0432\u0430\u044f \u0432\u044b\u0440\u043e\u0436\u0434\u0435\u043d\u0430: 4a\u00b3+27b\u00b2 \u2261 0 (mod p)")
            G = (self.i_gx.value() % p, self.i_gy.value() % p)
            target = None
            if self.i_tx.value() >= 0:
                target = (self.i_tx.value() % p, self.i_ty.value() % p)
            return a, b, p, G, target

        def rebuild(self):
            try:
                a, b, p, G, target = self.collect()
                rows, hit_at = billiard(G, a, b, p, self.i_n.value(), target)
                self.cfg = dict(a=a, b=b, p=p, G=G, target=target,
                                pts=curve_points(a, b, p), period=order_of(G, a, p))
                self.rows, self.hit_at, self.upto = rows, hit_at, 0
                self.timer.stop(); self.b_play.setText("\u25b6 \u0421\u0442\u0430\u0440\u0442")
                self.redraw()
            except Exception as e:
                QtWidgets.QMessageBox.critical(self, "\u041e\u0448\u0438\u0431\u043a\u0430", str(e))

        def step(self, d):
            if not self.rows:
                return
            self.timer.stop(); self.b_play.setText("\u25b6 \u0421\u0442\u0430\u0440\u0442")
            self.upto = max(0, min(len(self.rows)-1, self.upto + d))
            self.redraw()

        def to_end(self):
            self.timer.stop(); self.b_play.setText("\u25b6 \u0421\u0442\u0430\u0440\u0442")
            self.upto = len(self.rows)-1
            self.redraw()

        def toggle_play(self):
            if not self.rows:
                return
            if self.timer.isActive():
                self.timer.stop(); self.b_play.setText("\u25b6 \u0421\u0442\u0430\u0440\u0442")
            else:
                if self.upto >= len(self.rows)-1:
                    self.upto = 0
                self.timer.start(self.sl.value())
                self.b_play.setText("\u23f8 \u041f\u0430\u0443\u0437\u0430")

        def tick(self):
            if self.upto >= len(self.rows)-1:
                self.timer.stop(); self.b_play.setText("\u25b6 \u0421\u0442\u0430\u0440\u0442")
            else:
                self.upto += 1
                self.redraw()

        def redraw(self):
            if not self.cfg or not self.rows:
                return
            k, P, cx, cy, tx, ty = self.rows[self.upto]
            draw_scene(self.fig, self.cfg, self.rows, self.upto,
                       self.hit_at, show3d=self.cbx3d.isChecked())
            msg = (f"\u0443\u0434\u0430\u0440 {k:>4}   \u044f\u0447\u0435\u0439\u043a\u0430: {str(P):<12}\n"
                   f"\u043e\u0431X={cx}  \u043e\u0431Y={cy}   \u2211X={tx}  \u2211Y={ty}")
            if P is None:
                msg += "\n\u26a0 \u043c\u044f\u0447 \u0443\u043b\u0435\u0442\u0435\u043b \u0432 \u221e (O): \u0446\u0438\u043a\u043b \u0437\u0430\u043c\u043a\u043d\u0443\u043b\u0441\u044f"
                self.timer.stop(); self.b_play.setText("\u25b6 \u0421\u0442\u0430\u0440\u0442")
            if self.hit_at is not None and k == self.hit_at:
                msg += "\n\u2714 \u0421\u041f\u0415\u0429\u0415\u041d\u0418\u0415 \u0426\u0415\u041b\u0418!"
            self.lb_stat.setText(msg)
            self.canvas.draw_idle()

# ------------------------- CLI / превью ---------------------------------

def main():
    ap = argparse.ArgumentParser(description="\u0411\u0438\u043b\u044c\u044f\u0440\u0434 \u043d\u0430 \u044d\u043b\u043b\u0438\u043f\u0442\u0438\u0447\u0435\u0441\u043a\u043e\u0439 \u043a\u0440\u0438\u0432\u043e\u0439 \u2014 GUI-\u0432\u0435\u0440\u0441\u0438\u044f")
    ap.add_argument("-p", type=int, default=97)
    ap.add_argument("-a", type=int, default=2)
    ap.add_argument("-b", type=int, default=2)
    ap.add_argument("-G", type=int, nargs=2, metavar=("X", "Y"), default=[0, 14])
    ap.add_argument("-n", type=int, default=60)
    ap.add_argument("-t", type=int, nargs=2, metavar=("X", "Y"), default=None)
    ap.add_argument("--preview", metavar="FILE", default=None,
                    help="\u043d\u0435 \u043e\u0442\u043a\u0440\u044b\u0432\u0430\u0442\u044c \u043e\u043a\u043d\u043e, \u0430 \u0441\u043e\u0445\u0440\u0430\u043d\u0438\u0442\u044c \u043a\u0430\u0434\u0440 \u0432 \u0444\u0430\u0439\u043b PNG")
    ap.add_argument("--step", type=int, default=None,
                    help="\u043d\u043e\u043c\u0435\u0440 \u0443\u0434\u0430\u0440\u0430 \u0434\u043b\u044f \u043a\u0430\u0434\u0440\u0430 \u043f\u0440\u0435\u0432\u044c\u044e (0 = \u0441\u0442\u0430\u0440\u0442)")
    args = ap.parse_args()

    if (4*args.a**3 + 27*args.b**2) % args.p == 0:
        raise SystemExit("\u041a\u0440\u0438\u0432\u0430\u044f \u0432\u044b\u0440\u043e\u0436\u0434\u0435\u043d\u0430: 4a^3+27b^2 \u2261 0 (mod p)")
    G = tuple(args.G); target = tuple(args.t) if args.t else None
    rows, hit_at = billiard(G, args.a, args.b, args.p, args.n, target)
    cfg = dict(a=args.a, b=args.b, p=args.p, G=G, target=target,
               pts=curve_points(args.a, args.b, args.p),
               period=order_of(G, args.a, args.p))

    if args.preview:
        upto = args.step if args.step is not None else len(rows)-1
        fig = mfig.Figure(figsize=(16, 7.5))
        draw_scene(fig, cfg, rows, upto, hit_at)
        fig.savefig(args.preview, dpi=140, bbox_inches="tight")
        print(f"\u041f\u0440\u0435\u0432\u044c\u044e \u0441\u043e\u0445\u0440\u0430\u043d\u0435\u043d\u043e: {args.preview}")
        return

    if QT is None:
        raise SystemExit("\u041d\u0435 \u043d\u0430\u0439\u0434\u0435\u043d PyQt5 \u0438\u043b\u0438 PySide6.\n"
                         "\u0423\u0441\u0442\u0430\u043d\u043e\u0432\u0438\u0442\u0435:  pip install PyQt5\n"
                         "\u0438\u043b\u0438 \u0441\u043e\u0445\u0440\u0430\u043d\u0438\u0442\u0435 \u043a\u0430\u0434\u0440:  python torus_billiard_gui.py --preview shot.png")
    app = QtWidgets.QApplication(sys.argv)
    win = App(); win.show()
    sys.exit(app.exec_() if QT == "PyQt5" else app.exec())

if __name__ == "__main__":
    main()
