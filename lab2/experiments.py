import csv
from pathlib import Path
from dataclasses import asdict
from lab2 import grid, grid_nodes, dichotomy, golden, fibonacci, brent


OUTPUT = Path(__file__).resolve().parent
C = 0.37
R = 0.4
FUNCTIONS = {
    "f1": (lambda x: x, -2, -2, -2),
    "f2": (lambda x: -x, 2, 2, -2),
    "f3": (lambda x: (x-C)**2, C, C, 0),
    "f4": (lambda x: abs(x-C), C, C, 0),
    "f5": (lambda x: (x-C)**4, C, C, 0),
    "f6": (lambda x: max(abs(x-C)-R, 0)**2, C-R, C+R, 0),
    "f0": (lambda x: 1, -2, 2, 1),
    "edge": (lambda x: (x-2)**2, 2, 2, 0),
    "g": (lambda x: min((x-1.2)**2, (x+0.8)**2+0.15), 1.2, 1.2, 0),
}
METHODS = (grid, dichotomy, golden, fibonacci)


def experiments():
    rows, history = [], []
    results = {}

    def run(group, name, method, a=-2, b=2, eps=None, budget=None,
            function=None, scale=None, delta=None):
        f, lo, hi, minimum = FUNCTIONS[name]
        params = {"eps": eps}
        if budget is not None:
            params["budget"] = budget
        if delta is not None:
            params["delta"] = delta
        answer = method(function or f, a, b, **params)
        info = dict(group=group, function=name, method=method.__name__, eps=eps,
                    budget=budget, left=a, right=b, scale=scale)
        key = (group, name, method.__name__, a, eps, budget, scale)
        results[key] = answer
        if answer is None:
            rows.append(dict(**info, theoretical_nodes=grid_nodes(a, b, eps),
                             reason="превышен лимит"))
            return
        if budget is not None:
            assert answer.nf <= budget
        if answer.reason == "точность":
            assert answer.b - answer.a <= 2 * eps + 1e-12
        error_x = max(lo-answer.x, answer.x-hi, 0)
        rows.append(dict(**info, nf=answer.nf, length=answer.b-answer.a,
                         x=answer.x, fx=answer.fx, ex=error_x, ef=f(answer.x)-minimum,
                         final_a=answer.a, final_b=answer.b,
                         iterations=answer.iterations, reason=answer.reason))
        for i, step in enumerate(answer.history, 1):
            history.append(dict(**info, step=i, **asdict(step)))

    for name in ("f1", "f2", "f3", "f4", "f5", "f6"):
        for eps in (1e-2, 1e-4, 1e-6):
            for method in METHODS:
                run("accuracy", name, method, eps=eps)

    for name in ("f3", "f6"):
        for budget in (10, 20, 40):
            for method in METHODS:
                run("budget", name, method, budget=budget)

    for name in ("f0", "edge"):
        for method in METHODS:
            run("extra", name, method, eps=1e-4)

    for a in (-2, 0.5):
        for method in METHODS:
            run("g", "g", method, a=a, eps=1e-4)

    for method in METHODS[1:]:
        run("length", "f3", method, eps=1e-6,
            delta=5e-7 if method is dichotomy else None)

    for name in ("f3", "f5"):
        f = FUNCTIONS[name][0]
        for a_factor in (1e-12, 1, 1e12):
            for shift in (0, 1e16):
                run("scale", name, golden, eps=1e-6, scale=f"{a_factor:g};{shift:g}",
                    function=lambda x: a_factor*f(x)+shift)

    for name in ("f3", "f4", "f5"):
        for eps in (1e-4, 1e-6):
            for method in (golden, brent):
                run("brent", name, method, eps=eps)
    return rows, history, results


def write_csv(name, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (OUTPUT / name).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    rows, history, _ = experiments()
    write_csv("results.csv", rows)
    write_csv("history.csv", history)
    print(f"Сохранено запусков: {len(rows)}. Записей истории: {len(history)}.")

