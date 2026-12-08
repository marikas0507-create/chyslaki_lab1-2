"""Лабораторная №2. Поиск минимума без производной."""
from dataclasses import dataclass, field
from math import ceil, nextafter, sqrt


GOLD = (sqrt(5) - 1) / 2


@dataclass
class Step:
    a: float
    b: float
    c: float
    d: float
    fc: float
    fd: float
    new_a: float
    new_b: float
    kind: str


@dataclass
class Result:
    x: float
    fx: float
    a: float
    b: float
    nf: int
    reason: str
    history: list = field(default_factory=list)
    probes: dict = field(default_factory=dict)

    @property
    def iterations(self):
        return len(self.history)


class Values:
    def __init__(self, f, a, b, budget):
        self.f = f
        self.cache = {}
        self.budget = budget
        self.get(a)
        self.get(b)

    def get(self, x):
        if x not in self.cache:
            self.cache[x] = self.f(x)
        return self.cache[x]

    def can_probe(self, *points):
        new = len(set(points) - self.cache.keys())
        # Одно вычисление оставляем на середину итогового интервала.
        return self.budget is None or len(self.cache) + new <= self.budget - 1

    def finish(self, a, b, reason, history):
        x = (a + b) / 2
        return Result(x, self.get(x), a, b, len(self.cache), reason, history, self.cache)


def grid_nodes(a, b, eps):
    return ceil((b - a) / eps) + 1


def grid(f, a, b, eps=None, budget=None, limit=100_000):
    if budget is None:
        n = grid_nodes(a, b, eps)
        if n > limit:
            return None
    else:
        n = budget - 1

    values = Values(f, a, b, budget)
    h = (b - a) / (n - 1)
    points = [a + i * h for i in range(n - 1)] + [b]
    scores = [values.get(x) for x in points]
    best = min(range(n), key=scores.__getitem__)
    left = points[max(0, best - 1)]
    right = points[min(n - 1, best + 1)]
    reason = "точность" if eps is not None else "бюджет"
    history = [Step(a, b, points[best], points[best], scores[best],
                    scores[best], left, right, "сетка")]
    return values.finish(left, right, reason, history)


def compare(values, a, b, c, d, history, kind):
    fc, fd = values.get(c), values.get(d)
    left, right = (a, d) if fc <= fd else (c, b)
    history.append(Step(a, b, c, d, fc, fd, left, right, kind))
    return left, right, fc <= fd


def stop(a, b, eps):
    return eps is not None and b - a <= 2 * eps * (1 + 1e-12)


def dichotomy(f, a, b, eps=None, budget=None, delta=None):
    if delta is None:
        delta = eps / 2 if eps is not None else 1e-8
    values = Values(f, a, b, budget)
    history = []
    while not stop(a, b, eps):
        middle = (a + b) / 2
        c, d = middle - delta, middle + delta
        if not a < c < d < b:
            return values.finish(a, b, "округление или предел δ", history)
        if not values.can_probe(c, d):
            return values.finish(a, b, "бюджет", history)
        a, b, _ = compare(values, a, b, c, d, history, "дихотомия")
    return values.finish(a, b, "точность", history)


def golden(f, a, b, eps=None, budget=None):
    values = Values(f, a, b, budget)
    history = []
    c = b - GOLD * (b - a)
    d = a + GOLD * (b - a)
    while not stop(a, b, eps):
        if not a < c < d < b:
            return values.finish(a, b, "округление", history)
        if not values.can_probe(c, d):
            return values.finish(a, b, "бюджет", history)
        a, b, went_left = compare(values, a, b, c, d, history, "золотое сечение")
        if went_left:
            c, d = b - GOLD * (b - a), c
        else:
            c, d = d, a + GOLD * (b - a)
    return values.finish(a, b, "точность", history)


def fibonacci(f, a, b, eps=None, budget=None):
    numbers = [0, 1, 1, 2, 3]
    if budget is None:
        # Перед последним шагом длина около 2L/F_m.
        # Оставляем запас для разделения двух совпадающих проб.
        while numbers[-1] < (b - a) / eps:
            numbers.append(numbers[-1] + numbers[-2])
    else:
        # При индексе m будет m-2 сравнений и до m-1 внутренних проб.
        while len(numbers) - 1 < budget - 2:
            numbers.append(numbers[-1] + numbers[-2])

    m = len(numbers) - 1
    values = Values(f, a, b, budget)
    history = []
    c = a + (b - a) * numbers[m - 2] / numbers[m]
    d = a + (b - a) * numbers[m - 1] / numbers[m]
    while m >= 3 and not stop(a, b, eps):
        if not a < c < d < b:
            return values.finish(a, b, "округление", history)
        if not values.can_probe(c, d):
            return values.finish(a, b, "бюджет", history)
        kind = "последний шаг" if m == 3 else "Фибоначчи"
        a, b, went_left = compare(values, a, b, c, d, history, kind)
        m -= 1
        if m == 3:
            # В точной арифметике обе пробы совпали бы в середине.
            if went_left:
                d = c
                c = d - (b - a) * 0.001
            else:
                c = d
                d = c + (b - a) * 0.001
        elif m > 3:
            if went_left:
                c, d = a + (b - a) * numbers[m - 2] / numbers[m], c
            else:
                c, d = d, a + (b - a) * numbers[m - 1] / numbers[m]
    reason = "точность" if stop(a, b, eps) else "бюджет" if budget is not None else "план исчерпан"
    return values.finish(a, b, reason, history)


def parabola_vertex(x, w, v, fx, fw, fv):
    if len({x, w, v}) < 3:
        return None
    # p(t) = fx + linear*t + quadratic*t*t, t = u-x.
    left, right = w - x, v - x
    first = (fw - fx) / left
    second = (fv - fx) / right
    quadratic = (second - first) / (right - left)
    if quadratic <= 0:
        return None
    linear = first - quadratic * left
    return x - linear / (2 * quadratic)


def brent(f, a, b, eps=1e-6):
    values = Values(f, a, b, None)
    x = a + (1 - GOLD) * (b - a)
    w = v = x
    fx = fw = fv = values.get(x)
    previous_length = b - a
    history = []
    while not stop(a, b, eps):
        length = b - a
        guard = max(eps / 8, length * 0.01)
        u = parabola_vertex(x, w, v, fx, fw, fv)
        kind = "парабола"
        # Границы защищены запасом, перемещение ограничено прошлой длиной.
        # Если проба слишком близко к x, берем золотой шаг по длинной стороне.
        if (u is None or not a + guard < u < b - guard
                or min(x - a, b - x) < length * 0.01
                or not guard <= abs(u - x) < previous_length / 2):
            edge = a if x - a > b - x else b
            u = x + (1 - GOLD) * (edge - x)
            kind = "золотой шаг"
        if u == x:
            u = nextafter(x, (a + b) / 2)
        if not a < u < b or u == x:
            return values.finish(a, b, "округление", history)

        fu = values.get(u)
        old_a, old_b = a, b
        c, d = sorted((u, x))
        fc, fd = values.get(c), values.get(d)
        # То же правило выбора интервала, включая равенство.
        a, b = (a, d) if fc <= fd else (c, b)
        if fu < fx or (fu == fx and u < x):
            v, fv = w, fw
            w, fw = x, fx
            x, fx = u, fu
        elif w == x or fu <= fw:
            v, fv = w, fw
            w, fw = u, fu
        elif v == x or v == w or fu <= fv:
            v, fv = u, fu
        history.append(Step(old_a, old_b, c, d, fc, fd, a, b, kind))
        previous_length = length
    return values.finish(a, b, "точность", history)


if __name__ == "__main__":
    def f(x):
        return (x - 0.37) ** 2

    for method in (grid, dichotomy, golden, fibonacci, brent):
        result = method(f, -2, 2, eps=1e-4)
        print(method.__name__, f"x={result.x:.8f}", f"f(x)={result.fx:.3g}",
              f"Nf={result.nf}", f"итераций={result.iterations}", result.reason)



