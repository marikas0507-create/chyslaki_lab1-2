from pathlib import Path
from time import perf_counter
import csv


K = 500
FOLDER = Path(__file__).resolve().parent


def naive_power(a, y, b):
    remainder = 1
    for _ in range(y):
        remainder = remainder * a % b
    return remainder


def count_naive(a: int, b: int, c: int) -> int:
    return sum(naive_power(a, y, b) == c for y in range(b))


def count_fastpow(a: int, b: int, c: int) -> int:
    return sum(pow(a, y, b) == c for y in range(b))


def count_iter(a: int, b: int, c: int) -> int:
    count = 0
    remainder = 1
    for y in range(b):
        if remainder == c:
            count += 1
        if y < b - 1:
            remainder = remainder * a % b
    return count


def sparse_y(b):
    return {i * (b - 1) // (K - 1) for i in range(K)}


def count_sp_naive(a: int, b: int, c: int) -> int:
    return sum(naive_power(a, y, b) == c for y in sparse_y(b))


def count_sp_fastpow(a: int, b: int, c: int) -> int:
    return sum(pow(a, y, b) == c for y in sparse_y(b))


def count_sp_iter(a: int, b: int, c: int) -> int:
    selected = sparse_y(b)
    count = 0
    remainder = 1
    for y in range(b):
        if y in selected and remainder == c:
            count += 1
        if y < b - 1:
            remainder = remainder * a % b
    return count


def neighbors(a, b, c):
    for step in (-1, 1):
        yield "a", step, ((a + step) % b, b, c)
        yield "c", step, (a, b, (c + step) % b)
        new_b = b + step
        if new_b >= 2:
            yield "b", step, (a % new_b, new_b, c % new_b)


def sensitivity(point, neighbor, n, new_n):
    relative_input = max(
        abs(new - old) / max(abs(old), 1)
        for old, new in zip(point, neighbor)
    )
    if relative_input == 0:
        return 0
    return abs(new_n - n) / max(n, 1) / relative_input


def condition(point, count):
    n = count(*point)
    return max(
        sensitivity(point, other, n, count(*other))
        for _, _, other in neighbors(*point)
    )


def all_counts(b):
    counts = {}
    for a in range(b):
        for c in range(b):
            counts[a, b, c] = 0
        remainder = 1
        for _ in range(b):
            counts[a, b, remainder] += 1
            remainder = remainder * a % b
    return counts


def timed(function, a, b, c, repeats=1):
    start = perf_counter()
    for _ in range(repeats):
        answer = function(a, b, c)
    return answer, (perf_counter() - start) / repeats


def export_csv(name, header, rows):
    with (FOLDER / name).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(header)
        writer.writerows(rows)


def experiments():
    full = (count_naive, count_fastpow, count_iter)
    sparse = (count_sp_naive, count_sp_fastpow, count_sp_iter)
    checks = [(2, 7, 4), (2, 7, 3), (3, 11, 1), (0, 7, 0), (0, 7, 1)]
    for point, expected in zip(checks, (2, 0, 3, 6, 1)):
        answers = [function(*point) for function in full]
        assert answers == [expected] * 3
        print(point, answers)
    for b, a, c in [(1000, 2, 1), (1000, 0, 0), (1000, 3, 7),
                    (10000, 5, 1), (100000, 2, 1)]:
        answers = [function(a, b, c) for function in sparse]
        assert len(set(answers)) == 1
        print("sp check", (a, b, c), answers[0])

    full_times = []
    for b in (100, 300, 1000, 3000, 10000):
        times = [timed(function, 2, b, 1, repeats)[1]
                 for function, repeats in zip(full, (1, 30, 100))]
        full_times.append((b, *times))
    print("FULL", full_times)

    # Estimate long runs from the largest measured input for each method.
    sparse_times = []
    naive_base = None
    iter_base = None
    for b in (10**3, 10**5, 10**7, 10**9, 10**12, 10**15):
        row = [b]
        for index, function in enumerate(sparse):
            if index == 0:
                base = naive_base
            elif index == 2:
                base = iter_base
            else:
                base = None
            if base is not None and base[1] * b / base[0] > 60:
                row.append(("estimate", base[1] * b / base[0]))
            else:
                repeats = 30 if index == 1 else 1
                seconds = timed(function, 2, b, 1, repeats)[1]
                row.append(("measured", seconds))
                if index == 0:
                    naive_base = (b, seconds)
                elif index == 2:
                    iter_base = (b, seconds)
        sparse_times.append(row)
        print("SP TIME", row, flush=True)

    tables = []
    for b in (7, 11, 13, 17):
        for a in (2, 3, 5):
            for c in range(b):
                point = (a, b, c)
                n = count_iter(*point)
                for parameter, step, other in neighbors(*point):
                    if parameter == "c" and step == -1:
                        continue
                    tables.append((*point, n, parameter, step, *other, count_iter(*other)))
    export_csv("perturbations.csv", ["a", "b", "c", "N", "parameter",
                                   "step", "new_a", "new_b", "new_c", "new_N"], tables)

    selected = checks + [(2, 7, 0), (2, 7, 5), (3, 7, 2), (5, 13, 1), (1, 2, 1)]
    for point in selected:
        print("COND", point, count_iter(*point), condition(point, count_iter))
    for b in (10**6, 10**9, 10**12):
        point = (2, b, 1)
        print("SP COND", point, count_sp_fastpow(*point), condition(point, count_sp_fastpow))
        for parameter, step, other in neighbors(*point):
            print(parameter, step, count_sp_fastpow(*other))

    counts = {}
    for b in range(2, 52):
        counts.update(all_counts(b))
    histogram = [0] * 51
    fractions = []
    best_kappa = -1
    stable = None
    for b in range(2, 51):
        changed = 0
        for a in range(b):
            for c in range(b):
                point = (a, b, c)
                histogram[counts[point]] += 1
                kappa = condition(point, lambda a, b, c: counts[a, b, c])
                if kappa > 0:
                    changed += 1
                elif stable is None and b > 2:
                    stable = point
                if kappa > best_kappa:
                    best_point = point
                    best_kappa = kappa
        fractions.append((b, changed / b**2))
    print("RESEARCH", sum(histogram), histogram[0], sum(histogram[2:]),
          best_point, counts[best_point], best_kappa, stable, counts[stable])
    print("BEST NEIGHBORS", [(other, counts[other]) for _, _, other in neighbors(*best_point)])
    print("STABLE NEIGHBORS", [(other, counts[other]) for _, _, other in neighbors(*stable)])
    return full_times, histogram, fractions


def save_plot(name, x_label, y_label, series, x_ticks, y_ticks,
              log_x=False, log_y=False, bars=False):
    # SVG is a text format that browsers can display as an image.
    from math import log10

    x_scale = log10 if log_x else float
    y_scale = log10 if log_y else float
    x_min, x_max = x_scale(x_ticks[0]), x_scale(x_ticks[-1])
    y_min, y_max = y_scale(y_ticks[0]), y_scale(y_ticks[-1])

    def x_pixel(x):
        return 85 + 590 * (x_scale(x) - x_min) / (x_max - x_min)

    def y_pixel(y):
        return 330 - 285 * (y_scale(y) - y_min) / (y_max - y_min)

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="720" height="405" '
           'viewBox="0 0 720 405" font-family="Arial, sans-serif" font-size="13">',
           '<rect width="720" height="405" fill="white"/>']
    for value in x_ticks:
        x = x_pixel(value)
        svg.append(f'<path d="M{x} 45 V330" stroke="#e2e8f0"/>')
        svg.append(f'<text x="{x}" y="350" text-anchor="middle">{value:g}</text>')
    for value in y_ticks:
        y = y_pixel(value)
        svg.append(f'<path d="M85 {y} H675" stroke="#e2e8f0"/>')
        svg.append(f'<text x="77" y="{y + 4}" text-anchor="end">{value:g}</text>')
    svg.append('<path d="M85 45 V330 H675" fill="none" stroke="#334155"/>')
    svg.append(f'<text x="85" y="27">{y_label}</text>')
    svg.append(f'<text x="380" y="380" text-anchor="middle">{x_label}</text>')

    colors = ("#b43b2b", "#1d4ed8", "#0f766e")
    for index, (label, values) in enumerate(series):
        color = colors[index]
        points = [(x_pixel(x), y_pixel(y)) for x, y in values]
        if bars:
            for x, y in points:
                svg.append(f'<rect x="{x - 4}" y="{y}" width="8" height="{330 - y}" fill="{color}"/>')
        else:
            coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
            svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
            for x, y in points:
                svg.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"/>')
        if label:
            svg.append(f'<text x="110" y="{62 + index * 19}" fill="{color}">{label}</text>')
    svg.append("</svg>")
    (FOLDER / name).write_text("\n".join(svg), encoding="utf-8")


def make_plots(full_times, histogram, fractions):
    names = ("count_naive", "count_fastpow", "count_iter")
    series = [(name, [(row[0], row[i]) for row in full_times])
              for i, name in enumerate(names, 1)]
    save_plot("full_time.svg", "Модуль b", "Время, с", series,
              (100, 300, 1000, 3000, 10000),
              (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10),
              log_x=True, log_y=True)
    bars = [(n, amount) for n, amount in enumerate(histogram) if amount]
    save_plot("histogram.svg", "Число решений N", "Количество точек",
              [("", bars)], (0, 10, 20, 30, 40, 50),
              (0.1, 1, 10, 100, 1000, 10000, 100000), log_y=True, bars=True)
    save_plot("changed_fraction.svg", "Модуль b", "Доля точек с изменением N",
              [("", fractions)], (2, 10, 20, 30, 40, 50),
              (0, 0.2, 0.4, 0.6, 0.8, 1))


if __name__ == "__main__":
    make_plots(*experiments())

