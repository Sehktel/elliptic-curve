#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
import numpy as np

try:
    from PyQt6 import QtWidgets, QtCore
    QT_VER = 6
except ImportError:
    from PyQt5 import QtWidgets, QtCore
    QT_VER = 5

import pyqtgraph.opengl as gl

from math_core import simulate_dual_torus
from torus_geom import TorusVector, PROFILES

# Пресеты взаимного расположения двух торов в 3D
LAYOUT_PRESETS = {
    "Зацепление Хопфа (звенья цепи)": (
        TorusVector(cx=-1.1, cy=0.0, cz=0.0, rot_x=0, rot_y=0, rot_z=0, R=2.1, rx=0.65, ry=0.65, profile="Круг"),
        TorusVector(cx=1.1, cy=0.0, cz=0.0, rot_x=90, rot_y=0, rot_z=0, R=2.1, rx=0.65, ry=0.65, profile="Круг"),
    ),
    "Рядом (сравнение двух кривых)": (
        TorusVector(cx=-3.0, cy=0.0, cz=0.0, rot_x=25, rot_y=0, rot_z=0, R=2.0, rx=0.75, ry=0.75, profile="Круг"),
        TorusVector(cx=3.0, cy=0.0, cz=0.0, rot_x=25, rot_y=0, rot_z=0, R=2.0, rx=0.75, ry=0.75, profile="Суперэллипс (Ламе)", m_exp=4.5),
    ),
    "Вложенные (орбитальные торы)": (
        TorusVector(cx=0.0, cy=0.0, cz=0.0, rot_x=15, rot_y=15, rot_z=0, R=3.2, rx=0.55, ry=0.55, profile="Овал"),
        TorusVector(cx=0.0, cy=0.0, cz=0.0, rot_x=-25, rot_y=10, rot_z=30, R=1.5, rx=0.45, ry=0.45, profile="Кардиоида"),
    ),
    "Двойной крендель (Род g=2)": (
        TorusVector(cx=-2.05, cy=0.0, cz=0.0, rot_x=0, rot_y=0, rot_z=0, R=1.9, rx=0.85, ry=0.7, sx=1.1, profile="Суперэллипс (Ламе)", m_exp=3.0),
        TorusVector(cx=2.05, cy=0.0, cz=0.0, rot_x=0, rot_y=0, rot_z=0, R=1.9, rx=0.85, ry=0.7, sx=1.1, profile="Суперэллипс (Ламе)", m_exp=3.0),
    ),
}


class TorusEditorWidget(QtWidgets.QWidget):
    """Панель настройки вектора параметров одного тора."""
    changed = QtCore.pyqtSignal()

    def __init__(self, title, default_vec: TorusVector):
        super().__init__()
        lay = QtWidgets.QFormLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)

        def dspin(lo, hi, val, step=0.1):
            w = QtWidgets.QDoubleSpinBox()
            w.setRange(lo, hi)
            w.setSingleStep(step)
            w.setDecimals(2)
            w.setValue(val)
            w.valueChanged.connect(self.changed.emit)
            return w

        self.cb_prof = QtWidgets.QComboBox()
        self.cb_prof.addItems(PROFILES)
        self.cb_prof.setCurrentText(default_vec.profile)
        self.cb_prof.currentIndexChanged.connect(self.changed.emit)

        self.sp_m = dspin(0.3, 12.0, default_vec.m_exp, 0.2)
        self.sp_R = dspin(0.5, 10.0, default_vec.R, 0.1)
        self.sp_rx = dspin(0.1, 5.0, default_vec.rx, 0.05)
        self.sp_ry = dspin(0.1, 5.0, default_vec.ry, 0.05)

        self.sp_cx = dspin(-15.0, 15.0, default_vec.cx, 0.2)
        self.sp_cy = dspin(-15.0, 15.0, default_vec.cy, 0.2)
        self.sp_cz = dspin(-15.0, 15.0, default_vec.cz, 0.2)

        self.sp_ax = dspin(-180.0, 180.0, default_vec.rot_x, 5.0)
        self.sp_ay = dspin(-180.0, 180.0, default_vec.rot_y, 5.0)
        self.sp_az = dspin(-180.0, 180.0, default_vec.rot_z, 5.0)

        self.sp_sx = dspin(0.2, 4.0, default_vec.sx, 0.05)
        self.sp_sy = dspin(0.2, 4.0, default_vec.sy, 0.05)
        self.sp_sz = dspin(0.2, 4.0, default_vec.sz, 0.05)

        lay.addRow("Сечение:", self.cb_prof)
        lay.addRow("Степень m (Ламе):", self.sp_m)
        lay.addRow("Большой радиус R:", self.sp_R)

        r_box = QtWidgets.QHBoxLayout()
        r_box.addWidget(self.sp_rx)
        r_box.addWidget(self.sp_ry)
        lay.addRow("Толщина (rx, ry):", r_box)

        c_box = QtWidgets.QHBoxLayout()
        c_box.addWidget(self.sp_cx)
        c_box.addWidget(self.sp_cy)
        c_box.addWidget(self.sp_cz)
        lay.addRow("Центр (x, y, z):", c_box)

        a_box = QtWidgets.QHBoxLayout()
        a_box.addWidget(self.sp_ax)
        a_box.addWidget(self.sp_ay)
        a_box.addWidget(self.sp_az)
        lay.addRow("Поворот (° x,y,z):", a_box)

        s_box = QtWidgets.QHBoxLayout()
        s_box.addWidget(self.sp_sx)
        s_box.addWidget(self.sp_sy)
        s_box.addWidget(self.sp_sz)
        lay.addRow("Растяжение (sx,sy,sz):", s_box)

    def get_vector(self) -> TorusVector:
        return TorusVector(
            cx=self.sp_cx.value(), cy=self.sp_cy.value(), cz=self.sp_cz.value(),
            rot_x=self.sp_ax.value(), rot_y=self.sp_ay.value(), rot_z=self.sp_az.value(),
            R=self.sp_R.value(), rx=self.sp_rx.value(), ry=self.sp_ry.value(),
            sx=self.sp_sx.value(), sy=self.sp_sy.value(), sz=self.sp_sz.value(),
            profile=self.cb_prof.currentText(), m_exp=self.sp_m.value()
        )

    def set_vector(self, v: TorusVector):
        self.blockSignals(True)
        self.cb_prof.setCurrentText(v.profile)
        self.sp_m.setValue(v.m_exp)
        self.sp_R.setValue(v.R)
        self.sp_rx.setValue(v.rx)
        self.sp_ry.setValue(v.ry)
        self.sp_cx.setValue(v.cx)
        self.sp_cy.setValue(v.cy)
        self.sp_cz.setValue(v.cz)
        self.sp_ax.setValue(v.rot_x)
        self.sp_ay.setValue(v.rot_y)
        self.sp_az.setValue(v.rot_z)
        self.sp_sx.setValue(v.sx)
        self.sp_sy.setValue(v.sy)
        self.sp_sz.setValue(v.sz)
        self.blockSignals(False)


class DualTorusApp(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Криптография на двух торах — OpenGL 3D (Pairings / Isogenies / Genus 2)")
        self.resize(1680, 920)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._on_tick)
        self.playing = False
        self.step = 0
        self.prog = 0.0

        self.rows1, self.rows2, self.meta = [], [], {}
        self.scene_items = []

        self._init_ui()
        self.recompute_math()

    def _init_ui(self):
        main_lay = QtWidgets.QHBoxLayout(self)

        # ---- Левая панель управления ----
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(430)
        panel = QtWidgets.QWidget()
        p_lay = QtWidgets.QVBoxLayout(panel)

        # 1. Крипто-режим и параметры поля
        grp_math = QtWidgets.QGroupBox("1. Криптографическая модель")
        f_math = QtWidgets.QFormLayout(grp_math)

        self.cb_crypto = QtWidgets.QComboBox()
        self.cb_crypto.addItems([
            "Две кривые E1, E2 + Спаривание (Pairing)",
            "Изогения Велю (3-изогения E1 → E2)",
            "Кривая рода g=2 (Якобиан, алгоритм Кантора)"
        ])
        self.cb_crypto.currentIndexChanged.connect(self._on_crypto_mode_changed)
        f_math.addRow("Режим:", self.cb_crypto)

        def ispin(lo, hi, val):
            w = QtWidgets.QSpinBox()
            w.setRange(lo, hi)
            w.setValue(val)
            return w

        # Модуль p=61 удобен для 3-изогений (61 ≡ 1 mod 3) и быстрой отрисовки
        self.sp_p = ispin(5, 5000, 61)
        self.sp_n = ispin(1, 1000, 35)
        f_math.addRow("Модуль p:", self.sp_p)
        f_math.addRow("Число шагов n:", self.sp_n)

        # Параметры E1 (используются в Pairing и Isogeny)
        self.sp_a1 = ispin(-50, 50, 0)
        self.sp_b1 = ispin(-50, 50, 3)
        self.sp_g1x = ispin(0, 5000, 1)
        self.sp_g1y = ispin(0, 5000, 2)
        f_math.addRow("E1: a1, b1:", self._hbox(self.sp_a1, self.sp_b1))
        f_math.addRow("G1 (x, y):", self._hbox(self.sp_g1x, self.sp_g1y))

        # Параметры E2 (только для Pairing)
        self.sp_a2 = ispin(-50, 50, 0)
        self.sp_b2 = ispin(-50, 50, 3)
        self.sp_g2x = ispin(0, 5000, 12)
        self.sp_g2y = ispin(0, 5000, 37)
        self.w_e2_ab = self._hbox(self.sp_a2, self.sp_b2)
        self.w_e2_g = self._hbox(self.sp_g2x, self.sp_g2y)
        f_math.addRow("E2 (Pairing) a2, b2:", self.w_e2_ab)
        f_math.addRow("G2 (x, y):", self.w_e2_g)

        # Параметры f(x) = x^5 + f3*x^3 + f2*x^2 + f1*x + f0 (для Genus 2)
        self.sp_f3 = ispin(-50, 50, 1)
        self.sp_f2 = ispin(-50, 50, 2)
        self.sp_f1 = ispin(-50, 50, 3)
        self.sp_f0 = ispin(-50, 50, 4)
        self.w_g2_f = self._hbox(self.sp_f3, self.sp_f2, self.sp_f1, self.sp_f0)
        f_math.addRow("g=2: f3, f2, f1, f0:", self.w_g2_f)

        # Намотка
        self.cb_lift = QtWidgets.QComboBox()
        self.cb_lift.addItems(["Кратчайшие хорды", "Намотка под углом"])
        self.sp_th1 = ispin(0, 359, 35)
        self.sp_th2 = ispin(0, 359, 145)
        f_math.addRow("Траектория:", self.cb_lift)
        f_math.addRow("Углы намотки (° T1, T2):", self._hbox(self.sp_th1, self.sp_th2))

        self.btn_calc = QtWidgets.QPushButton("Пересчитать криптографию")
        self.btn_calc.clicked.connect(self.recompute_math)
        f_math.addRow(self.btn_calc)
        p_lay.addWidget(grp_math)

        # 2. Геометрия двух торов (вкладки)
        grp_geom = QtWidgets.QGroupBox("2. Векторы геометрии торов")
        g_lay = QtWidgets.QVBoxLayout(grp_geom)

        self.cb_layout = QtWidgets.QComboBox()
        self.cb_layout.addItems(list(LAYOUT_PRESETS.keys()))
        self.cb_layout.currentTextChanged.connect(self._apply_layout_preset)
        g_lay.addWidget(self.cb_layout)

        v1_def, v2_def = LAYOUT_PRESETS["Зацепление Хопфа (звенья цепи)"]
        self.tabs = QtWidgets.QTabWidget()
        self.ed_t1 = TorusEditorWidget("Тор 1", v1_def)
        self.ed_t2 = TorusEditorWidget("Тор 2", v2_def)
        self.ed_t1.changed.connect(self.redraw_3d)
        self.ed_t2.changed.connect(self.redraw_3d)
        self.tabs.addTab(self.ed_t1, "Тор №1 (Синий)")
        self.tabs.addTab(self.ed_t2, "Тор №2 (Изумруд)")
        g_lay.addWidget(self.tabs)

        self.chk_bridge = QtWidgets.QCheckBox("Показывать луч связи (спаривание / изогения / дивизор)")
        self.chk_bridge.setChecked(True)
        self.chk_bridge.toggled.connect(self.redraw_3d)
        g_lay.addWidget(self.chk_bridge)

        self.chk_pts = QtWidgets.QCheckBox("Показывать все точки поля F_p на поверхностях")
        self.chk_pts.setChecked(True)
        self.chk_pts.toggled.connect(self.redraw_3d)
        g_lay.addWidget(self.chk_pts)
        p_lay.addWidget(grp_geom)

        # 3. Анимация
        grp_anim = QtWidgets.QGroupBox("3. Управление бильярдом")
        a_lay = QtWidgets.QVBoxLayout(grp_anim)
        btn_row = QtWidgets.QHBoxLayout()
        self.btn_play = QtWidgets.QPushButton("▶ Старт")
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_step = QtWidgets.QPushButton("Шаг +1")
        self.btn_step.clicked.connect(self._step_once)
        self.btn_end = QtWidgets.QPushButton("В конец")
        self.btn_end.clicked.connect(self._to_end)
        for b in (self.btn_play, self.btn_step, self.btn_end):
            btn_row.addWidget(b)
        a_lay.addLayout(btn_row)

        self.sl_step = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal if QT_VER == 6 else QtCore.Qt.Horizontal)
        self.sl_step.setRange(0, 35)
        self.sl_step.valueChanged.connect(self._on_slider_step)
        a_lay.addWidget(self.sl_step)

        self.lbl_status = QtWidgets.QLabel("Готово")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("font-family: monospace; font-size: 11px; color: #1b263b;")
        a_lay.addWidget(self.lbl_status)
        p_lay.addWidget(grp_anim)

        p_lay.addStretch(1)
        scroll.setWidget(panel)
        main_lay.addWidget(scroll)

        # ---- Правая 3D-сцена OpenGL ----
        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor((18, 21, 28, 255))
        self.view.setCameraPosition(distance=11.5, elevation=24, azimuth=45)

        grid = gl.GLGridItem()
        grid.setSize(16, 16)
        grid.setSpacing(1, 1)
        grid.translate(0, 0, -4.0)
        self.view.addItem(grid)

        main_lay.addWidget(self.view, 1)
        self._on_crypto_mode_changed(0)

    def _hbox(self, *widgets):
        w = QtWidgets.QWidget()
        l = QtWidgets.QHBoxLayout(w)
        l.setContentsMargins(0, 0, 0, 0)
        for item in widgets:
            l.addWidget(item)
        return w

    def _on_crypto_mode_changed(self, idx):
        self.w_e2_ab.setEnabled(idx == 0)
        self.w_e2_g.setEnabled(idx == 0)
        self.w_g2_f.setEnabled(idx == 2)
        if idx == 2:
            self.cb_layout.setCurrentText("Двойной крендель (Род g=2)")

    def _apply_layout_preset(self, name):
        if name in LAYOUT_PRESETS:
            v1, v2 = LAYOUT_PRESETS[name]
            self.ed_t1.set_vector(v1)
            self.ed_t2.set_vector(v2)
            self.redraw_3d()

    def recompute_math(self):
        idx = self.cb_crypto.currentIndex()
        mode_map = {0: "pairing", 1: "isogeny", 2: "genus2"}
        crypto_mode = mode_map[idx]

        params = dict(
            p=self.sp_p.value(),
            n=self.sp_n.value(),
            a1=self.sp_a1.value(),
            b1=self.sp_b1.value(),
            G1=(self.sp_g1x.value(), self.sp_g1y.value()),
            a2=self.sp_a2.value(),
            b2=self.sp_b2.value(),
            G2=(self.sp_g2x.value(), self.sp_g2y.value()),
            f3=self.sp_f3.value(),
            f2=self.sp_f2.value(),
            f1=self.sp_f1.value(),
            f0=self.sp_f0.value(),
            lift_mode="shortest" if self.cb_lift.currentIndex() == 0 else "angle",
            theta1=self.sp_th1.value(),
            theta2=self.sp_th2.value(),
        )

        try:
            self.rows1, self.rows2, self.meta = simulate_dual_torus(crypto_mode, params)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Ошибка математики", str(e))
            return

        self.sl_step.blockSignals(True)
        self.sl_step.setRange(0, params["n"])
        self.sl_step.setValue(0)
        self.sl_step.blockSignals(False)

        self.step = 0
        self.prog = 0.0
        self.redraw_3d()

    def _toggle_play(self):
        if self.playing:
            self.playing = False
            self.timer.stop()
            self.btn_play.setText("▶ Старт")
        else:
            if self.step >= len(self.rows1) - 1:
                self.step = 0
                self.prog = 0.0
            self.playing = True
            self.btn_play.setText("❚❚ Пауза")
            self.timer.start(35)

    def _step_once(self):
        self.playing = False
        self.timer.stop()
        self.btn_play.setText("▶ Старт")
        if self.step < len(self.rows1) - 1:
            self.step += 1
            self.prog = 0.0
            self.sl_step.blockSignals(True)
            self.sl_step.setValue(self.step)
            self.sl_step.blockSignals(False)
            self.redraw_3d()

    def _to_end(self):
        self.playing = False
        self.timer.stop()
        self.btn_play.setText("▶ Старт")
        self.step = len(self.rows1) - 1
        self.prog = 0.0
        self.sl_step.blockSignals(True)
        self.sl_step.setValue(self.step)
        self.sl_step.blockSignals(False)
        self.redraw_3d()

    def _on_slider_step(self, val):
        self.step = val
        self.prog = 0.0
        self.redraw_3d()

    def _on_tick(self):
        if self.step >= len(self.rows1) - 1:
            self.playing = False
            self.timer.stop()
            self.btn_play.setText("▶ Старт")
            return
        self.prog += 0.12
        if self.prog >= 1.0:
            self.prog = 0.0
            self.step += 1
            self.sl_step.blockSignals(True)
            self.sl_step.setValue(self.step)
            self.sl_step.blockSignals(False)
        self.redraw_3d()

    def _clear_scene(self):
        for item in self.scene_items:
            self.view.removeItem(item)
        self.scene_items.clear()

    def _add_item(self, item):
        self.view.addItem(item)
        self.scene_items.append(item)

    def _draw_torus_trajectory(self, tvec: TorusVector, rows, p, line_color, ball_color):
        if not rows:
            return None
        upto = min(self.step, len(rows) - 1)

        # Пройденные сегменты
        for i in range(1, upto + 1):
            r_prev, r_cur = rows[i - 1], rows[i]
            if r_prev["P"] is None or r_cur["P"] is None:
                continue
            L0 = r_prev["L"]
            vx, vy = r_cur["vx"], r_cur["vy"]
            if abs(vx) < 1e-9 and abs(vy) < 1e-9:
                continue
            ts = np.linspace(0.0, 1.0, 28)
            pts3d = tvec.map_fp(L0[0] + vx * ts, L0[1] + vy * ts, p)
            plt = gl.GLLinePlotItem(pos=pts3d, color=line_color, width=2.2, antialias=True)
            self._add_item(plt)

        # Текущий анимируемый сегмент
        cur_pos_3d = None
        if self.playing and upto < len(rows) - 1:
            r_cur = rows[upto]
            r_nxt = rows[upto + 1]
            if r_cur["P"] is not None and r_nxt["P"] is not None:
                L0 = r_cur["L"]
                vx, vy = r_nxt["vx"], r_nxt["vy"]
                ts = np.linspace(0.0, self.prog, max(6, int(28 * self.prog)))
                pts3d = tvec.map_fp(L0[0] + vx * ts, L0[1] + vy * ts, p)
                plt = gl.GLLinePlotItem(pos=pts3d, color=(1.0, 0.85, 0.2, 1.0), width=3.5, antialias=True)
                self._add_item(plt)
                cur_pos_3d = pts3d[-1]

        if cur_pos_3d is None:
            P = rows[upto]["P"]
            if P is not None:
                cur_pos_3d = tvec.map_fp([P[0]], [P[1]], p)[0]

        if cur_pos_3d is not None:
            sp = gl.GLScatterPlotItem(pos=np.array([cur_pos_3d]), color=ball_color, size=14.0, pxMode=True)
            self._add_item(sp)

        return cur_pos_3d

    def redraw_3d(self):
        self._clear_scene()
        p = self.sp_p.value()
        v1 = self.ed_t1.get_vector()
        v2 = self.ed_t2.get_vector()

        # 1. Отрисовка полупрозрачных поверхностей двух торов
        verts1, faces1, cols1 = v1.build_mesh(color=(0.20, 0.45, 0.90, 0.16))
        mesh1 = gl.GLMeshItem(vertexes=verts1, faces=faces1, faceColors=cols1, smooth=True, drawEdges=True, edgeColor=(0.3, 0.55, 1.0, 0.08))
        mesh1.setGLOptions("translucent")
        self._add_item(mesh1)

        verts2, faces2, cols2 = v2.build_mesh(color=(0.15, 0.75, 0.50, 0.16))
        mesh2 = gl.GLMeshItem(vertexes=verts2, faces=faces2, faceColors=cols2, smooth=True, drawEdges=True, edgeColor=(0.2, 0.85, 0.6, 0.08))
        mesh2.setGLOptions("translucent")
        self._add_item(mesh2)

        # 2. Точки кривых на поверхностях
        if self.chk_pts.isChecked():
            pts1 = self.meta.get("pts1", [])
            if pts1:
                arr1 = np.array(pts1)
                pos1 = v1.map_fp(arr1[:, 0], arr1[:, 1], p)
                self._add_item(gl.GLScatterPlotItem(pos=pos1, color=(0.45, 0.72, 1.0, 0.55), size=4.0))
            pts2 = self.meta.get("pts2", [])
            if pts2:
                arr2 = np.array(pts2)
                pos2 = v2.map_fp(arr2[:, 0], arr2[:, 1], p)
                self._add_item(gl.GLScatterPlotItem(pos=pos2, color=(0.40, 0.95, 0.70, 0.55), size=4.0))

        # 3. Траектории намотки и активные шары
        b1 = self._draw_torus_trajectory(v1, self.rows1, p, (0.98, 0.52, 0.15, 0.95), (1.0, 0.85, 0.1, 1.0))
        b2 = self._draw_torus_trajectory(v2, self.rows2, p, (0.95, 0.25, 0.60, 0.95), (0.2, 1.0, 0.9, 1.0))

        # 4. Луч связи между двумя торами в 3D
        if self.chk_bridge.isChecked() and b1 is not None and b2 is not None:
            bridge = gl.GLLinePlotItem(
                pos=np.array([b1, b2]),
                color=(1.0, 0.92, 0.35, 0.85),
                width=2.5,
                antialias=True
            )
            self._add_item(bridge)

        # 5. Обновление строки статуса
        self._update_status_label()

    def _update_status_label(self):
        if not self.rows1:
            return
        k = min(self.step, len(self.rows1) - 1)
        r1 = self.rows1[k]
        r2 = self.rows2[k]
        mode = self.meta.get("mode", "")
        txt = f"Шаг {k}/{len(self.rows1)-1} | {self.meta.get('info', '')}\n"
        txt += f"Тор 1: P={r1['P']} (витки X={r1['tx']}, Y={r1['ty']})\n"
        txt += f"Тор 2: Q={r2['P']} (витки X={r2['tx']}, Y={r2['ty']})\n"
        if mode == "pairing" and "pairings" in self.meta:
            txt += f"Спаривание e_r(P, Q) = {self.meta['pairings'][k]}"
        elif mode == "genus2" and "divisors" in self.meta:
            u, v = self.meta["divisors"][k]
            txt += f"Дивизор Мамфорда: u={u}, v={v}"
        self.lbl_status.setText(txt)


def main():
    app = QtWidgets.QApplication(sys.argv)
    win = DualTorusApp()
    win.show()
    sys.exit(app.exec() if QT_VER == 6 else app.exec_())


if __name__ == "__main__":
    main()
