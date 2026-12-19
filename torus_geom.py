#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from dataclasses import dataclass
import numpy as np

PROFILES = ["Круг", "Овал", "Суперэллипс (Ламе)", "Кардиоида"]


@dataclass
class TorusVector:
    """Вектор параметров, полностью определяющий форму и положение тора в 3D."""
    cx: float = 0.0
    cy: float = 0.0
    cz: float = 0.0
    rot_x: float = 0.0      # градусы
    rot_y: float = 0.0      # градусы
    rot_z: float = 0.0      # градусы
    R: float = 2.2          # большой радиус
    rx: float = 0.75        # толщина трубки по X/радиусу
    ry: float = 0.75        # толщина трубки по Z/высоте
    sx: float = 1.0         # коэффициент растяжения X
    sy: float = 1.0         # коэффициент растяжения Y
    sz: float = 1.0         # коэффициент растяжения Z
    profile: str = "Круг"
    m_exp: float = 4.0      # показатель степени для суперэллипса (2=овал, 4+=квадрат, <1=звезда)

    def section_uv(self, phi: np.ndarray):
        """Вычисляет локальные координаты сечения (u(phi), v(phi))."""
        if self.profile == "Круг":
            u = self.rx * np.cos(phi)
            v = self.rx * np.sin(phi)
        elif self.profile == "Овал":
            u = self.rx * np.cos(phi)
            v = self.ry * np.sin(phi)
        elif self.profile == "Суперэллипс (Ламе)":
            m = max(0.3, float(self.m_exp))
            c = np.cos(phi)
            s = np.sin(phi)
            u = self.rx * np.sign(c) * (np.abs(c) ** (2.0 / m))
            v = self.ry * np.sign(s) * (np.abs(s) ** (2.0 / m))
        elif self.profile == "Кардиоида":
            # Смещённая кардиоида r(phi) = 0.65 * (1 + cos(phi))
            rad = 0.65 * (1.0 + np.cos(phi))
            u = self.rx * (rad * np.cos(phi) - 0.5)
            v = self.ry * (rad * np.sin(phi))
        else:
            u = self.rx * np.cos(phi)
            v = self.ry * np.sin(phi)
        return u, v

    def rotation_matrix(self):
        ax, ay, az = np.deg2rad([self.rot_x, self.rot_y, self.rot_z])
        Rx = np.array([
            [1.0, 0.0, 0.0],
            [0.0, np.cos(ax), -np.sin(ax)],
            [0.0, np.sin(ax), np.cos(ax)],
        ])
        Ry = np.array([
            [np.cos(ay), 0.0, np.sin(ay)],
            [0.0, 1.0, 0.0],
            [-np.sin(ay), 0.0, np.cos(ay)],
        ])
        Rz = np.array([
            [np.cos(az), -np.sin(az), 0.0],
            [np.sin(az), np.cos(az), 0.0],
            [0.0, 0.0, 1.0],
        ])
        return Rz @ Ry @ Rx

    def map_angles(self, theta: np.ndarray, phi: np.ndarray):
        """Отображает углы (theta, phi) в мировые 3D-координаты (..., 3)."""
        u, v = self.section_uv(phi)
        xl = self.sx * (self.R + u) * np.cos(theta)
        yl = self.sy * (self.R + u) * np.sin(theta)
        zl = self.sz * v

        pts_loc = np.stack([xl, yl, zl], axis=-1)
        rot = self.rotation_matrix()
        pts_world = pts_loc @ rot.T
        pts_world[..., 0] += self.cx
        pts_world[..., 1] += self.cy
        pts_world[..., 2] += self.cz
        return pts_world

    def map_fp(self, x, y, p):
        """Отображает координаты (x, y) из квадрата [0, p)^2 на поверхность тора."""
        theta = 2.0 * np.pi * np.asarray(x, dtype=float) / p
        phi = 2.0 * np.pi * np.asarray(y, dtype=float) / p
        return self.map_angles(theta, phi)

    def build_mesh(self, nu=72, nv=36, color=(0.25, 0.45, 0.85, 0.22)):
        """Генерирует вершины, грани и цвета для pyqtgraph.opengl.GLMeshItem."""
        th = np.linspace(0, 2 * np.pi, nu, endpoint=False)
        ph = np.linspace(0, 2 * np.pi, nv, endpoint=False)
        TH, PH = np.meshgrid(th, ph, indexing="ij")
        pts = self.map_angles(TH, PH)  # (nu, nv, 3)
        verts = pts.reshape(-1, 3)

        faces = []
        for i in range(nu):
            inext = (i + 1) % nu
            for j in range(nv):
                jnext = (j + 1) % nv
                v00 = i * nv + j
                v10 = inext * nv + j
                v11 = inext * nv + jnext
                v01 = i * nv + jnext
                faces.append([v00, v10, v11])
                faces.append([v00, v11, v01])

        faces = np.array(faces, dtype=np.uint32)
        face_colors = np.tile(np.array(color, dtype=np.float32), (len(faces), 1))
        return verts, faces, face_colors
