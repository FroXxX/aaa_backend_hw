import argparse
import asyncio
import statistics
import time
from pathlib import Path
import matplotlib.pyplot as plt
import httpx
import numpy as np

SAMPLE_TEXTS = [
    "Привет, как дела?",
    "Как установить библиотеку в Python?",
    "Сегодня отличная погода для прогулки в парке.",
    "Кошка сидит на подоконнике и смотрит в окно.",
    "Я люблю пить кофе по утрам.",
    "Я открыл новый счёт в банке.",
    "Москва — столица Российской Федерации с населением более 12 миллионов человек.",
    "Рецепт борща включает свёклу, капусту, картофель и мясо.",
    "Врач рекомендовал пациенту пить больше воды и заниматься спортом.",
    "Мониторинг метрик помогает поддерживать качество сервиса.",
]


async def send_request(
    client: httpx.AsyncClient,
    url: str,
    text: str,
) -> tuple[float, float]:
    """
    Отправляет один запрос к эндпоинту /embed.
    Возвращает (latency_ms, inference_time_ms).
    """
    start = time.perf_counter()
    resp = await client.post(f"{url}/embed", json={"text": text})
    elapsed_ms = (time.perf_counter() - start) * 1000
    resp.raise_for_status()
    inference_ms = resp.json()["inference_time_ms"]
    return elapsed_ms, inference_ms


async def run_benchmark(
    url: str,
    n_requests: int,
    concurrency: int,
) -> list[float]:
    """
    Запускает n_requests с заданной конкурентностью.
    Возвращает список задержек в мс.
    """
    semaphore = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    inference_times: list[float] = []

    async with httpx.AsyncClient(timeout=60.0) as client:
        # warm-up
        await send_request(client, url, "warm-up request")

        async def worker(text: str) -> None:
            async with semaphore:
                lat, inf_time = await send_request(client, url, text)
                latencies.append(lat)
                inference_times.append(inf_time)

        tasks = [
            asyncio.create_task(worker(SAMPLE_TEXTS[i % len(SAMPLE_TEXTS)]))
            for i in range(n_requests)
        ]
        wall_start = time.perf_counter()
        await asyncio.gather(*tasks)
        wall_elapsed = time.perf_counter() - wall_start

    rps = n_requests / wall_elapsed
    latencies.sort()
    inference_times.sort()

    results = {
        "n_requests": n_requests,
        "concurrency": concurrency,
        "wall_time_s": round(wall_elapsed, 3),
        "rps": round(rps, 2),
        "latency_mean_ms": round(statistics.mean(latencies), 2),
        "latency_p50_ms": round(np.percentile(latencies, 50), 2),
        "latency_p95_ms": round(np.percentile(latencies, 95), 2),
        "latency_p99_ms": round(np.percentile(latencies, 99), 2),
        "latency_min_ms": round(latencies[0], 2),
        "latency_max_ms": round(latencies[-1], 2),
        "inference_mean_ms": round(statistics.mean(inference_times), 2),
        "inference_p50_ms": round(np.percentile(inference_times, 50), 2),
        "inference_p95_ms": round(np.percentile(inference_times, 95), 2),
        "inference_p99_ms": round(np.percentile(inference_times, 99), 2),
    }

    print("===== Benchmark Results =====")
    for k, v in results.items():
        print(f"  {k:>20s}: {v}")
    return latencies, inference_times


def plot_latencies(latencies: list[float], inference_times: list[float]) -> None:
    """Строит гистограммы распределения задержек и inference time."""
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.hist(latencies, bins=50, edgecolor="black", alpha=0.7)
    ax1.axvline(np.percentile(latencies, 50), color="green", linestyle="--", label="P50")
    ax1.axvline(np.percentile(latencies, 95), color="orange", linestyle="--", label="P95")
    ax1.axvline(np.percentile(latencies, 99), color="red", linestyle="--", label="P99")
    ax1.set_xlabel("Latency (ms)")
    ax1.set_ylabel("Count")
    ax1.set_title("Latency Distribution (HTTP)")
    ax1.legend()

    ax2.hist(inference_times, bins=50, edgecolor="black", alpha=0.7, color="mediumpurple")
    ax2.axvline(np.percentile(inference_times, 50), color="green", linestyle="--", label="P50")
    ax2.axvline(np.percentile(inference_times, 95), color="orange", linestyle="--", label="P95")
    ax2.axvline(np.percentile(inference_times, 99), color="red", linestyle="--", label="P99")
    ax2.set_xlabel("Inference time (ms)")
    ax2.set_ylabel("Count")
    ax2.set_title("Model Inference Time Distribution")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(results_dir / "latency_distribution.png")
    plt.close(fig)
    print(f"Plot saved to {results_dir / 'latency_distribution.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark inference service")
    parser.add_argument("--url", default="http://localhost:8000", help="Service base URL")
    parser.add_argument("--n", type=int, default=200, help="Number of requests")
    parser.add_argument("--concurrency", type=int, default=10, help="Concurrent requests")
    args = parser.parse_args()

    latencies, inference_times = asyncio.run(run_benchmark(args.url, args.n, args.concurrency))
    plot_latencies(latencies, inference_times)


if __name__ == "__main__":
    main()
