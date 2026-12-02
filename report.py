"""Rebuild the HW7 tables from per-request llama-server measurements."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


CASES = {"base": "База", "long": "Длинный вход", "gen512": "Длинный выход",
         "c2": "2 запроса", "c3": "3 запроса"}
REQUEST_METRICS = ("ttft_ms", "tpot_ms", "latency_ms", "output_tps")
BATCH_METRICS = ("batch_tps", "rss_peak_mib")


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    return ordered[lower] + (ordered[math.ceil(position)] - ordered[lower]) * (position - lower)


def load_cases(paths):
    cases = defaultdict(list)
    for path in paths:
        with path.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    row = json.loads(line)
                    cases[row["config"], row["case"]].append(row)
    if not cases:
        raise ValueError("No measurements found")
    return cases


def summarize(rows):
    first = rows[0]
    batches = defaultdict(list)
    for row in rows:
        for field in ("input_tokens", "output_tokens", "concurrency"):
            if row[field] != first[field]:
                raise ValueError(f"Inconsistent {field} within a measurement point")
        batches[row["repeat"]].append(row)

    if sorted(batches) != list(range(1, len(batches) + 1)) or len(batches) < 3:
        raise ValueError("Expected at least three consecutive batches starting at 1")
    for repeat, batch in batches.items():
        if sorted(row["slot"] for row in batch) != list(range(first["concurrency"])):
            raise ValueError(f"Missing or duplicate slot in {first['config']}/{first['case']}, repeat {repeat}")
        for metric in BATCH_METRICS:
            if any(row[metric] != batch[0][metric] for row in batch):
                raise ValueError(f"Inconsistent {metric} within batch")

    result = {key: first[key] for key in ("config", "case", "input_tokens", "output_tokens", "concurrency")}
    result.update(repeats=len(batches), requests=len(rows))
    for metric in (*REQUEST_METRICS, *BATCH_METRICS):
        samples = rows if metric in REQUEST_METRICS else [batch[0] for batch in batches.values()]
        values = [row[metric] for row in samples]
        result[f"{metric}_mean"] = mean(values)
        result[f"{metric}_median"] = median(values)
    latencies = [row["latency_ms"] for row in rows]
    result["latency_ms_p50"] = percentile(latencies, 0.50)
    result["latency_ms_p95"] = percentile(latencies, 0.95)
    return result


def table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def pair(point, name):
    return f"{point[name + '_mean']:.2f} / {point[name + '_median']:.2f}"


def write_report(cases, out):
    keys = sorted(cases, key=lambda key: (key[0], list(CASES).index(key[1])))
    points = [summarize(cases[key]) for key in keys]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=points[0].keys())
        writer.writeheader()
        writer.writerows(points)

    single, concurrent, cache = [], [], []
    for p in points:
        label = [p["config"], CASES[p["case"]]]
        single.append([*label, p["input_tokens"], p["output_tokens"], p["concurrency"],
                       p["repeats"], *[pair(p, metric) for metric in REQUEST_METRICS],
                       pair(p, "rss_peak_mib")])
        if p["case"] in ("base", "c2", "c3"):
            concurrent.append([p["config"], p["concurrency"], p["requests"],
                               f"{p['latency_ms_p50']:.2f}", f"{p['latency_ms_p95']:.2f}",
                               pair(p, "batch_tps")])
        if p["case"] == "long":
            for row in sorted(cases[p["config"], "long"], key=lambda r: r["repeat"]):
                cache.append([p["config"], row["repeat"], row["prompt_eval_tokens"], row["cached_tokens"],
                              f"{row['ttft_ms']:.2f}", f"{row['latency_ms']:.2f}",
                              f"{row['rss_peak_mib']:.2f}"])

    sections = [
        "# Измерения инференса",
        "Версии движка, оборудование, контрольные суммы файлов GGUF и параметры каждой "
        "конфигурации приведены в [протоколе запуска](environment.txt).",
        "## Метрики запроса и память сервера",
        "В парных столбцах указаны **среднее / медиана**. Метрики времени и скорости вычислены по "
        "отдельным запросам. Для RSS взят наибольший наблюдаемый размер резидентной памяти процесса "
        "сервера в каждом повторе, затем рассчитаны среднее и медиана этих максимумов.",
        table(["Конфигурация", "Опыт", "Вход, ток.", "Выход, ток.", "Паралл.", "Повторы",
               "TTFT, мс", "TPOT, мс/ток.", "Полная задержка, мс", "Генерация, ток./с", "RSS, МиБ"], single),
        "TTFT измеряет время от начала запроса до получения первого токена. TPOT — время от первого "
        "до последнего токена, делённое на число промежутков между ними. Скорость генерации равна "
        "1000 / TPOT. Полная задержка включает ожидание завершающего события потока.",
        "## Задержка и суммарная пропускная способность",
        "Для одинакового входа и выхода p50 и p95 рассчитаны по полным задержкам всех запросов "
        "в каждой группе с линейной интерполяцией по индексу (n − 1) × p. "
        "Пропускная способность одного повтора равна сумме выходных токенов всех его запросов, "
        "делённой на время выполнения всей группы в секундах.",
        table(["Конфигурация", "Паралл.", "Запросы", "p50, мс", "p95, мс",
               "Суммарно, ток./с (среднее / медиана)"], concurrent),
        "## Повторная обработка длинного промпта",
        "Для первого запроса повторное использование кеша промпта отключено. Каждый следующий "
        "получает тот же вход в том же слоте при включённом кеше. "
        "Число повторно использованных токенов вычислено как длина входа минус число токенов, "
        "которые движок обработал в этом запросе.",
        table(["Конфигурация", "Повтор", "Обработано, ток.", "Из кеша, ток.", "TTFT, мс",
               "Полная задержка, мс", "Пиковый RSS, МиБ"], cache),
    ]
    (out / "tables.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", default=[Path("results/raw.jsonl")])
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    write_report(load_cases(args.input), args.out)


if __name__ == "__main__":
    main()
