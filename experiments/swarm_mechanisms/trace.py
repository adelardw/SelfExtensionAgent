"""Print a readable account of a saved run. No model or code execution."""

import argparse

if __package__:
    from .verify import ROOT, read, require, sha
else:
    from verify import ROOT, read, require, sha

MODES = {
    "repair": "исправление",
    "reason": "анализ",
    "implement": "реализация",
    "review": "обзор",
}
KEYS = {
    "draft": "черновик",
    "failure": "ошибка",
    "possible_issues": "риски",
    "peer_errors": "ошибки коллег",
    "repair_hint": "указание для ремонта",
}


def explain(key):
    name = key + ".json"
    commits = read("committed.json")
    require(name in commits and sha(ROOT / "runs" / name) == commits[name], key)
    row = read("runs/" + name)
    score = next(
        x
        for x in read("scores.json")
        if x["job"] == [row["rep"], row["case"], row["arm"]]
    )
    require(score["sha"] == row["sha"], key)
    out = [key]
    matched = []
    for e in row["trace"]:
        kind = e["kind"]
        if kind == "policy":
            out.append(f"Профиль {e['family']}, архив из {e['support']} примеров.")
        elif kind == "allocation":
            out.append(f"Запрошено работников на старте поиска — {e['requested']}.")
        elif kind == "branch":
            extra = (
                ", ".join(KEYS.get(k, k) for k in e["channels"])
                or "без дополнительных полей"
            )
            mode = MODES.get(e["mode"], e["mode"])
            out.append(
                f"{e['parent']} → {e['actor']} · {mode} · {e['context_bytes']} Б · {extra}"
            )
        elif kind == "unavailable":
            out.append(f"{e['actor']} не вернул результат ({e['status']}).")
        elif kind == "preview":
            status = "пройден" if e["ok"] else "провален"
            out.append(f"{e['actor']} · тест {e['check']} {status}.")
            if e["ok"] and e["digest"] == row["sha"]:
                matched.append(e["actor"])
        elif kind == "crossover":
            out.append(
                f"{e['actor']} · в код {e['parent']} взяли {e['unit']} из {e['donor']}."
            )
    if matched:
        out.append(
            "Итоговый файл совпал с проверенным вариантом " + ", ".join(matched) + "."
        )
    else:
        out.append("Успешной предварительной проверки того же файла в записи нет.")
    if score.get("metrics"):
        out.append(
            "Доля верных ответов по разбиениям — "
            + ", ".join(f"{n:.1%}" for n in score["metrics"])
            + "."
        )
    out.append(
        ("Зачтено" if score["passed"] else "Не зачтено")
        + f" · {row['stop']} · {row['usage']['calls']} вызовов · {row['usage']['tokens']} токенов."
    )
    return "\n".join(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "key",
        nargs="?",
        default="0-requests-adaptive",
        choices=[n.removesuffix(".json") for n in read("committed.json")],
    )
    print(explain(p.parse_args().key))
