#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np

# ---------------------- Базовая модульная арифметика ----------------------

def inv_mod(a, p):
    a %= p
    if a == 0:
        raise ZeroDivisionError("Обратный элемент к 0 не существует")
    return pow(a, -1, p)

def sqrt_mod(c, p):
    c %= p
    if c == 0:
        return 0
    if pow(c, (p - 1) // 2, p) != 1:
        return None
    if p % 4 == 3:
        return pow(c, (p + 1) // 4, p)
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m, cc, t, r = s, pow(z, q, p), pow(c, q, p), pow(c, (q + 1) // 2, p)
    while t != 1:
        i, t2 = 0, t
        while t2 != 1:
            t2 = (t2 * t2) % p
            i += 1
        bb = pow(cc, 1 << (m - i - 1), p)
        m, cc, t, r = i, (bb * bb) % p, (t * bb * bb) % p, (r * bb) % p
    return r

def nearest_delta(d, p):
    d %= p
    return d - p if d > p / 2 else d


# ---------------------- Эллиптические кривые E(F_p) -----------------------

def ec_on_curve(P, a, b, p):
    if P is None:
        return True
    x, y = P
    return (y * y - (x * x * x + a * x + b)) % p == 0

def ec_add(P, Q, a, p):
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2 and (y1 + y2) % p == 0:
        return None
    if P == Q:
        if (2 * y1) % p == 0:
            return None
        lam = (3 * x1 * x1 + a) * inv_mod(2 * y1, p) % p
    else:
        lam = (y2 - y1) * inv_mod(x2 - x1, p) % p
    x3 = (lam * lam - x1 - x2) % p
    y3 = (lam * (x1 - x3) - y1) % p
    return (x3, y3)

def ec_neg(P, p):
    return None if P is None else (P[0], (-P[1]) % p)

def ec_mul(G, k, a, p):
    if k < 0:
        return ec_mul(ec_neg(G, p), -k, a, p)
    R = None
    Q = G
    while k:
        if k & 1:
            R = ec_add(R, Q, a, p)
        Q = ec_add(Q, Q, a, p)
        k >>= 1
    return R

def ec_order(G, a, p, limit=None):
    limit = limit or 4 * p
    P, i = G, 1
    while i <= limit:
        P = ec_add(P, G, a, p)
        if P is None:
            return i + 1
        i += 1
    return None

def ec_points(a, b, p):
    pts = []
    for x in range(p):
        c = (x * x * x + a * x + b) % p
        if c == 0:
            pts.append((x, 0))
        else:
            y = sqrt_mod(c, p)
            if y is not None:
                pts.append((x, y))
                pts.append((x, (p - y) % p))
    return pts


# ---------------------- Режим 1: Спаривание Вейля (Miller) ----------------

def _miller_line(T, P, Q, a, p):
    """Значение касательной/секущей через T и P в точке Q."""
    if T is None or P is None or Q is None:
        return 1
    x1, y1 = T
    x2, y2 = P
    xq, yq = Q
    if x1 == x2 and (y1 + y2) % p == 0:
        return (xq - x1) % p
    if T == P:
        if y1 % p == 0:
            return (xq - x1) % p
        lam = (3 * x1 * x1 + a) * inv_mod(2 * y1, p) % p
    else:
        lam = (y2 - y1) * inv_mod(x2 - x1, p) % p
    num = (yq - y1 - lam * (xq - x1)) % p
    x3 = (lam * lam - x1 - x2) % p
    den = (xq - x3) % p
    if den == 0:
        return 1
    return (num * inv_mod(den, p)) % p

def miller_fn(P, Q, r, a, p):
    if P is None or Q is None or P == Q:
        return 1
    T = P
    f = 1
    bits = bin(r)[3:]
    for bit in bits:
        f = (f * f * _miller_line(T, T, Q, a, p)) % p
        T = ec_add(T, T, a, p)
        if bit == "1":
            f = (f * _miller_line(T, P, Q, a, p)) % p
            T = ec_add(T, P, a, p)
    return f

def weil_pairing(P, Q, r, a, p):
    """Упрощённое спаривание Вейля e_r(P, Q) над F_p (когда r | p - 1)."""
    if P is None or Q is None or P == Q:
        return 1
    try:
        num = miller_fn(P, Q, r, a, p)
        den = miller_fn(Q, P, r, a, p)
        if num == 0 or den == 0:
            return 1
        sign = -1 if (r % 2 == 1) else 1
        return (sign * num * inv_mod(den, p)) % p
    except ZeroDivisionError:
        return 1


# ---------------------- Режим 2: Изогении Велю (l = 3) --------------------

def find_3_torsion(a, b, p):
    """Ищет точку K порядка 3 (точка перегиба: 3x^4 + 6ax^2 + 12bx - a^2 = 0)."""
    for x, y in ec_points(a, b, p):
        if y != 0:
            if (3 * x**4 + 6 * a * x**2 + 12 * b * x - a**2) % p == 0:
                return (x, y)
    return None

def velu_3_isogeny(K, a, b, p):
    """
    Строит 3-изогению phi: E(a, b) -> E'(a', b') с ядром <K>, где 3*K = O.
    Возвращает (a2, b2, phi_func).
    """
    xk, yk = K
    gx = (3 * xk * xk + a) % p
    gy = (-2 * yk) % p
    v = (2 * gx) % p
    w = (gy * gy + xk * v) % p
    a2 = (a - 5 * v) % p
    b2 = (b - 7 * w) % p

    def phi(P):
        if P is None or P == K or P == ec_neg(K, p):
            return None
        x, y = P
        dx = (x - xk) % p
        inv_dx = inv_mod(dx, p)
        inv_dx2 = (inv_dx * inv_dx) % p
        inv_dx3 = (inv_dx2 * inv_dx) % p
        x_new = (x + v * inv_dx + (gy * gy) * inv_dx2) % p
        y_new = (
            y
            - (gy * gy) * 2 * y * inv_dx3
            - (v * (y - yk) + gx * gy) * inv_dx2
        ) % p
        return (x_new, y_new)

    return a2, b2, phi


# ---------------------- Режим 3: Род g = 2 (Алгоритм Кантора) --------------

def poly_trim(A):
    while len(A) > 1 and A[-1] == 0:
        A.pop()
    return A

def poly_add(A, B, p):
    n = max(len(A), len(B))
    res = [((A[i] if i < len(A) else 0) + (B[i] if i < len(B) else 0)) % p for i in range(n)]
    return poly_trim(res)

def poly_sub(A, B, p):
    n = max(len(A), len(B))
    res = [((A[i] if i < len(A) else 0) - (B[i] if i < len(B) else 0)) % p for i in range(n)]
    return poly_trim(res)

def poly_mul(A, B, p):
    res = [0] * (len(A) + len(B) - 1)
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            res[i + j] = (res[i + j] + a * b) % p
    return poly_trim(res)

def poly_divmod(A, B, p):
    A = list(A)
    B = poly_trim(list(B))
    if B == [0]:
        raise ZeroDivisionError("Деление на нулевой полином")
    if len(A) < len(B):
        return [0], poly_trim(A)
    deg_b = len(B) - 1
    inv_lc = inv_mod(B[-1], p)
    Q = [0] * (len(A) - deg_b)
    while len(A) >= len(B) and A != [0]:
        shift = len(A) - len(B)
        coef = (A[-1] * inv_lc) % p
        Q[shift] = coef
        for i in range(len(B)):
            A[shift + i] = (A[shift + i] - coef * B[i]) % p
        poly_trim(A)
    return poly_trim(Q), poly_trim(A)

def poly_xgcd(A, B, p):
    """Расширенный алгоритм Евклида для полиномов над F_p."""
    r0, r1 = poly_trim(list(A)), poly_trim(list(B))
    s0, s1 = [1], [0]
    t0, t1 = [0], [1]
    while r1 != [0]:
        q, r2 = poly_divmod(r0, r1, p)
        s2 = poly_sub(s0, poly_mul(q, s1, p), p)
        t2 = poly_sub(t0, poly_mul(q, t1, p), p)
        r0, r1 = r1, r2
        s0, s1 = s1, s2
        t0, t1 = t1, t2
    if r0 != [0]:
        inv_lc = inv_mod(r0[-1], p)
        r0 = [(c * inv_lc) % p for c in r0]
        s0 = [(c * inv_lc) % p for c in s0]
        t0 = [(c * inv_lc) % p for c in t0]
    return r0, s0, t0

def poly_eval(A, x, p):
    res = 0
    for c in reversed(A):
        res = (res * x + c) % p
    return res

def cantor_add(D1, D2, f_poly, p):
    """
    Сложение дивизоров Мамфорда D1=(u1, v1) и D2=(u2, v2) на гиперэллиптической кривой
    y^2 = f(x) рода g = 2 (deg(f) = 5).
    """
    u1, v1 = D1
    u2, v2 = D2
    d1, e1, e2 = poly_xgcd(u1, u2, p)
    d, c1, c2 = poly_xgcd(d1, poly_add(v1, v2, p), p)
    s1 = poly_mul(c1, e1, p)
    s2 = poly_mul(c1, e2, p)
    s3 = c2

    u = poly_divmod(poly_mul(u1, u2, p), poly_mul(d, d, p), p)[0]
    term1 = poly_mul(poly_mul(s1, u1, p), v2, p)
    term2 = poly_mul(poly_mul(s2, u2, p), v1, p)
    term3 = poly_mul(s3, poly_add(poly_mul(v1, v2, p), f_poly, p), p)
    num_v = poly_add(poly_add(term1, term2, p), term3, p)
    v = poly_divmod(poly_divmod(num_v, d, p)[0], u, p)[1]

    # Редукция до deg(u) <= 2 (g = 2)
    while len(u) - 1 > 2:
        u_next = poly_divmod(poly_sub(f_poly, poly_mul(v, v, p), p), u, p)[0]
        v_next = poly_divmod([(-c) % p for c in v], u_next, p)[1]
        u, v = u_next, v_next

    if u != [0]:
        inv_lc = inv_mod(u[-1], p)
        u = [(c * inv_lc) % p for c in u]
    return u, v

def divisor_to_torus_points(D, p):
    """
    Извлекает из дивизора Мамфорда D = (u(x), v(x)) две точки (x1, y1) и (x2, y2)
    для отображения на Тор 1 и Тор 2.
    """
    u, v = D
    deg = len(u) - 1
    if deg == 0:
        return None, None
    if deg == 1:
        x1 = (-u[0] * inv_mod(u[1], p)) % p
        y1 = poly_eval(v, x1, p)
        return (x1, y1), None
    # deg == 2: u(x) = x^2 + b*x + c
    b_coef, c_coef = u[1], u[0]
    disc = (b_coef * b_coef - 4 * c_coef) % p
    sq = sqrt_mod(disc, p)
    inv2 = inv_mod(2, p)
    if sq is not None:
        x1 = ((-b_coef + sq) * inv2) % p
        x2 = ((-b_coef - sq) * inv2) % p
        return (x1, poly_eval(v, x1, p)), (x2, poly_eval(v, x2, p))
    else:
        # Если корни в квадратичном расширении F_{p^2}, проецируем коэффициенты полинома
        x1 = (-b_coef * inv2) % p
        y1 = poly_eval(v, x1, p)
        x2 = c_coef % p
        y2 = (v[1] if len(v) > 1 else 0) % p
        return (x1, y1), (x2, y2)

def genus2_points(f_poly, p):
    pts = []
    for x in range(p):
        c = poly_eval(f_poly, x, p)
        if c == 0:
            pts.append((x, 0))
        else:
            y = sqrt_mod(c, p)
            if y is not None:
                pts.append((x, y))
                pts.append((x, (p - y) % p))
    return pts


# ---------------------- Генератор траекторий на 2 торах --------------------

def _step_lifting(rows, P_next, p, mode="shortest", theta=None):
    """Добавляет шаг в историю накрывающей с учётом витков через края [0, p)^2."""
    prev = rows[-1]
    P_prev = prev["P"]
    Lx, Ly = prev["L"]
    tx, ty = prev["tx"], prev["ty"]
    k = prev["k"] + 1

    if P_next is None:
        rows.append(dict(k=k, P=None, L=(Lx, Ly), vx=0.0, vy=0.0, cdx=0.0, cdy=0.0, cx=0, cy=0, tx=tx, ty=ty))
        return

    if P_prev is None:
        kx = int(round((Lx - P_next[0]) / p))
        ky = int(round((Ly - P_next[1]) / p))
        Lx, Ly = float(P_next[0] + kx * p), float(P_next[1] + ky * p)
        rows.append(dict(k=k, P=P_next, L=(Lx, Ly), vx=0.0, vy=0.0, cdx=0.0, cdy=0.0, cx=0, cy=0, tx=tx, ty=ty))
        return

    cdx = nearest_delta(P_next[0] - P_prev[0], p)
    cdy = nearest_delta(P_next[1] - P_prev[1], p)
    vx, vy = float(cdx), float(cdy)

    if mode == "angle" and theta is not None:
        th = np.deg2rad(theta)
        ct, st = np.cos(th), np.sin(th)
        kx0 = int(np.floor((Lx - P_next[0]) / p))
        ky0 = int(np.floor((Ly - P_next[1]) / p))
        best = None
        for kx in range(kx0 - 2, kx0 + 4):
            for ky in range(ky0 - 2, ky0 + 4):
                wx = P_next[0] + kx * p - Lx
                wy = P_next[1] + ky * p - Ly
                if abs(wx) < 1e-9 and abs(wy) < 1e-9:
                    continue
                if wx * ct + wy * st <= 1e-9:
                    continue
                ang = np.arctan2(wy, wx)
                d = abs((ang - th + np.pi) % (2 * np.pi) - np.pi)
                if best is None or d < best[0]:
                    best = (d, wx, wy)
        if best is not None:
            vx, vy = float(best[1]), float(best[2])

    cx = int(np.floor((Lx + vx) / p)) - int(np.floor(Lx / p))
    cy = int(np.floor((Ly + vy) / p)) - int(np.floor(Ly / p))
    Lx += vx
    Ly += vy
    tx += cx
    ty += cy
    rows.append(dict(k=k, P=P_next, L=(Lx, Ly), vx=vx, vy=vy, cdx=cdx, cdy=cdy, cx=cx, cy=cy, tx=tx, ty=ty))


def simulate_dual_torus(crypto_mode, params):
    """
    Симуляция движения на двух торах:
      - 'pairing' : E1 и E2 независимо, вычисление спаривания Вейля e_r(P_k, Q_k)
      - 'isogeny' : E1 -> E2 по 3-изогении Велю phi(P_k)
      - 'genus2'  : Якобиан кривой рода 2 (алгоритм Кантора), пара точек дивизора на 2 торах
    """
    p = params["p"]
    n = params["n"]
    lift_mode = params.get("lift_mode", "shortest")
    theta1 = params.get("theta1", 45)
    theta2 = params.get("theta2", 135)

    meta = {"mode": crypto_mode, "info": ""}

    if crypto_mode == "pairing":
        a1, b1, G1 = params["a1"], params["b1"], params["G1"]
        a2, b2, G2 = params["a2"], params["b2"], params["G2"]
        if not ec_on_curve(G1, a1, b1, p):
            raise ValueError(f"G1={G1} не лежит на кривой E1")
        if not ec_on_curve(G2, a2, b2, p):
            raise ValueError(f"G2={G2} не лежит на кривой E2")

        pts1 = ec_points(a1, b1, p)
        pts2 = ec_points(a2, b2, p)
        ord1 = ec_order(G1, a1, p) or p
        ord2 = ec_order(G2, a2, p) or p
        r = int(np.gcd(ord1, ord2))
        if r <= 1:
            r = ord1

        rows1 = [dict(k=0, P=G1, L=(float(G1[0]), float(G1[1])), vx=0.0, vy=0.0, cdx=0.0, cdy=0.0, cx=0, cy=0, tx=0, ty=0)]
        rows2 = [dict(k=0, P=G2, L=(float(G2[0]), float(G2[1])), vx=0.0, vy=0.0, cdx=0.0, cdy=0.0, cx=0, cy=0, tx=0, ty=0)]
        pairings = [weil_pairing(G1, G2, r, a1, p) if (a1 == a2 and b1 == b2) else 1]

        P, Q = G1, G2
        for _ in range(1, n + 1):
            P = ec_add(P, G1, a1, p)
            Q = ec_add(Q, G2, a2, p)
            _step_lifting(rows1, P, p, lift_mode, theta1)
            _step_lifting(rows2, Q, p, lift_mode, theta2)
            val = weil_pairing(P, Q, r, a1, p) if (a1 == a2 and b1 == b2) else ((P[0] * Q[0] + P[1] * Q[1]) % p if (P and Q) else 0)
            pairings.append(val)

        meta["pts1"] = pts1
        meta["pts2"] = pts2
        meta["pairings"] = pairings
        meta["info"] = f"ord(G1)={ord1}, ord(G2)={ord2}, r={r}"
        return rows1, rows2, meta

    elif crypto_mode == "isogeny":
        a1, b1, G1 = params["a1"], params["b1"], params["G1"]
        if not ec_on_curve(G1, a1, b1, p):
            raise ValueError(f"G1={G1} не лежит на кривой E1")
        K = find_3_torsion(a1, b1, p)
        if K is None:
            raise ValueError("На E1 нет рациональной точки 3-кручения (K: 3K=O) для 3-изогении. Выберите другой пресет или p.")
        a2, b2, phi = velu_3_isogeny(K, a1, b1, p)
        G2 = phi(G1)
        if G2 is None:
            raise ValueError("G1 лежит в ядре изогении (phi(G1) = O). Выберите другой генератор G1.")

        pts1 = ec_points(a1, b1, p)
        pts2 = ec_points(a2, b2, p)
        rows1 = [dict(k=0, P=G1, L=(float(G1[0]), float(G1[1])), vx=0.0, vy=0.0, cdx=0.0, cdy=0.0, cx=0, cy=0, tx=0, ty=0)]
        rows2 = [dict(k=0, P=G2, L=(float(G2[0]), float(G2[1])), vx=0.0, vy=0.0, cdx=0.0, cdy=0.0, cx=0, cy=0, tx=0, ty=0)]

        P = G1
        for _ in range(1, n + 1):
            P = ec_add(P, G1, a1, p)
            Q = phi(P)
            _step_lifting(rows1, P, p, lift_mode, theta1)
            _step_lifting(rows2, Q, p, lift_mode, theta2)

        meta["pts1"] = pts1
        meta["pts2"] = pts2
        meta["a2"], meta["b2"] = a2, b2
        meta["kernel"] = K
        meta["info"] = f"3-изогения Велю: K={K} → E2: y² = x³ + {a2}x + {b2}"
        return rows1, rows2, meta

    elif crypto_mode == "genus2":
        # f(x) = x^5 + f3*x^3 + f2*x^2 + f1*x + f0
        f_poly = [params["f0"] % p, params["f1"] % p, params["f2"] % p, params["f3"] % p, 0, 1]
        pts = genus2_points(f_poly, p)
        if len(pts) < 2:
            raise ValueError("Слишком мало точек на гиперэллиптической кривой для старта")

        P0 = params.get("G1")
        if P0 is None or poly_eval(f_poly, P0[0], p) != (P0[1] ** 2) % p:
            P0 = pts[0]
        # Базовый дивизор D_gen = P0 - inf: u(x) = x - x0, v(x) = y0
        D_gen = ([(-P0[0]) % p, 1], [P0[1] % p])
        D_cur = D_gen

        p1, p2 = divisor_to_torus_points(D_cur, p)
        s1 = p1 if p1 is not None else (0, 0)
        s2 = p2 if p2 is not None else (0, 0)
        rows1 = [dict(k=0, P=p1, L=(float(s1[0]), float(s1[1])), vx=0.0, vy=0.0, cdx=0.0, cdy=0.0, cx=0, cy=0, tx=0, ty=0)]
        rows2 = [dict(k=0, P=p2, L=(float(s2[0]), float(s2[1])), vx=0.0, vy=0.0, cdx=0.0, cdy=0.0, cx=0, cy=0, tx=0, ty=0)]
        divisors = [D_cur]

        for _ in range(1, n + 1):
            D_cur = cantor_add(D_cur, D_gen, f_poly, p)
            p1, p2 = divisor_to_torus_points(D_cur, p)
            _step_lifting(rows1, p1, p, lift_mode, theta1)
            _step_lifting(rows2, p2, p, lift_mode, theta2)
            divisors.append(D_cur)

        meta["pts1"] = pts
        meta["pts2"] = pts
        meta["divisors"] = divisors
        meta["info"] = f"Род g=2 (Кантор): старт D0 = <x - {P0[0]}, {P0[1]}>"
        return rows1, rows2, meta

    else:
        raise ValueError(f"Неизвестный режим: {crypto_mode}")
