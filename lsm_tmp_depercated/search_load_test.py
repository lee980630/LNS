"""
Search server load test — simulates training burst pattern.

Training setup:
  train_batch_size=64, n_agent=8 → 512 concurrent agents
  micro_batch: max_batch_size=16, batch_timeout_ms=20

Usage:
  python scripts/search_load_test.py
  python scripts/search_load_test.py --url http://163.239.28.21:5002/search --concurrent-batches 16 --batch-size 16 --bursts 5
"""

import argparse
import asyncio
import random
import string
import time
import statistics
from dataclasses import dataclass, field

import aiohttp

SAMPLE_QUERIES = [
    "social media engagement statistics daily profile views",
    "Facebook user engagement statistics",
    "Digital Media Consumption growth 2011 to 2015",
    "Nielsen media consumption growth 2011 to 2015",
    "Global paints and coatings market value 2023",
    "Return on Sales formula finance",
    "Seven types of non-value added waste in Lean",
    "phosphofructokinase glycolysis rate limiting enzyme",
    "AT&T Our Credo customer service",
    "Lafarge Chairman and CEO profile Tanzania",
    "steps to eliminate non-value added work",
    "media consumption forecast 2030 age demographics",
    "Customer-centricity agile culture sustainable practices",
    "minimum back wages by industry",
    "process improvement lean six sigma takt time",
    "business transformation paper chemicals divestment",
]


@dataclass
class BatchResult:
    batch_id: int
    batch_size: int
    elapsed_ms: float
    success: bool
    error: str = ""


@dataclass
class BurstResult:
    burst_id: int
    n_batches: int
    results: list[BatchResult] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.success) / len(self.results)

    @property
    def latencies(self) -> list[float]:
        return [r.elapsed_ms for r in self.results if r.success]


async def send_batch(
    session: aiohttp.ClientSession,
    url: str,
    batch_id: int,
    queries: list[str],
    timeout: int,
    numeric_id: str = "1",
) -> BatchResult:
    payload = [
        {"query": q, "request_idx": i, "id": numeric_id}
        for i, q in enumerate(queries)
    ]
    t0 = time.perf_counter()
    try:
        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            if resp.status != 200:
                text = await resp.text()
                return BatchResult(batch_id, len(queries), elapsed_ms, False, f"HTTP {resp.status}: {text[:100]}")
            await resp.json()
            return BatchResult(batch_id, len(queries), elapsed_ms, True)
    except asyncio.TimeoutError:
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return BatchResult(batch_id, len(queries), elapsed_ms, False, "TimeoutError")
    except Exception as e:
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return BatchResult(batch_id, len(queries), elapsed_ms, False, str(e)[:100])


def make_unique_query() -> str:
    suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=6))
    base = random.choice(SAMPLE_QUERIES)
    return f"{base} {suffix}"


async def run_burst(
    url: str,
    burst_id: int,
    n_concurrent_batches: int,
    batch_size: int,
    timeout: int,
    unique_queries: bool = False,
) -> BurstResult:
    """Send n_concurrent_batches HTTP requests simultaneously (simulates one generation step ending)."""
    result = BurstResult(burst_id=burst_id, n_batches=n_concurrent_batches)

    async with aiohttp.ClientSession() as session:
        tasks = []
        for i in range(n_concurrent_batches):
            if unique_queries:
                queries = [make_unique_query() for _ in range(batch_size)]
            else:
                queries_pool = SAMPLE_QUERIES * ((batch_size // len(SAMPLE_QUERIES)) + 1)
                queries = queries_pool[i % len(SAMPLE_QUERIES): i % len(SAMPLE_QUERIES) + batch_size]
            tasks.append(send_batch(
                session=session,
                url=url,
                batch_id=i,
                queries=queries,
                timeout=timeout,
                numeric_id=str((burst_id * n_concurrent_batches + i) % 6667 + 1),
            ))
        result.results = await asyncio.gather(*tasks)

    return result


def print_burst_summary(burst: BurstResult):
    latencies = burst.latencies
    failed = [r for r in burst.results if not r.success]

    print(f"\n  [Burst {burst.burst_id + 1}]")
    print(f"    성공: {len(latencies)}/{burst.n_batches} ({burst.success_rate * 100:.0f}%)")
    if latencies:
        print(f"    응답시간: min={min(latencies):.0f}ms  avg={statistics.mean(latencies):.0f}ms  max={max(latencies):.0f}ms  p95={sorted(latencies)[int(len(latencies) * 0.95)]:.0f}ms")
    if failed:
        error_summary = {}
        for r in failed:
            error_summary[r.error] = error_summary.get(r.error, 0) + 1
        for err, cnt in error_summary.items():
            print(f"    실패 ({cnt}): {err}")


async def main(
    url: str,
    concurrent_batches: int,
    batch_size: int,
    bursts: int,
    burst_interval_s: float,
    timeout: int,
    unique_queries: bool = False,
):
    print("=" * 60)
    print("Search Server Load Test")
    print("=" * 60)
    print(f"  URL               : {url}")
    print(f"  버스트 수          : {bursts}")
    print(f"  버스트당 동시 배치  : {concurrent_batches}")
    print(f"  배치당 쿼리 수     : {batch_size}")
    print(f"  버스트당 총 쿼리   : {concurrent_batches * batch_size}")
    print(f"  버스트 간격        : {burst_interval_s}s")
    print(f"  타임아웃           : {timeout}s")
    print(f"  유니크 쿼리        : {'ON (캐시 우회)' if unique_queries else 'OFF (샘플 재사용)'}")
    print("=" * 60)

    all_bursts: list[BurstResult] = []
    for i in range(bursts):
        print(f"\n버스트 {i + 1}/{bursts} 전송 중...", end="", flush=True)
        t0 = time.perf_counter()
        burst = await run_burst(url, i, concurrent_batches, batch_size, timeout, unique_queries)
        elapsed = time.perf_counter() - t0
        print(f" ({elapsed * 1000:.0f}ms)")
        all_bursts.append(burst)
        print_burst_summary(burst)

        if i < bursts - 1:
            await asyncio.sleep(burst_interval_s)

    # 전체 요약
    all_results = [r for b in all_bursts for r in b.results]
    all_latencies = [r.elapsed_ms for r in all_results if r.success]
    total_failed = sum(1 for r in all_results if not r.success)

    print("\n" + "=" * 60)
    print("전체 요약")
    print("=" * 60)
    print(f"  총 배치 요청       : {len(all_results)}")
    print(f"  성공               : {len(all_latencies)} ({len(all_latencies) / len(all_results) * 100:.1f}%)")
    print(f"  실패               : {total_failed}")
    if all_latencies:
        sorted_lat = sorted(all_latencies)
        print(f"  응답시간 avg       : {statistics.mean(all_latencies):.0f}ms")
        print(f"  응답시간 p50       : {sorted_lat[len(sorted_lat) // 2]:.0f}ms")
        print(f"  응답시간 p95       : {sorted_lat[int(len(sorted_lat) * 0.95)]:.0f}ms")
        print(f"  응답시간 max       : {max(all_latencies):.0f}ms")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://163.239.28.21:5002/search")
    parser.add_argument("--concurrent-batches", type=int, default=16,
                        help="한 버스트에서 동시에 보내는 배치 수 (실제 훈련: 최대 ~32)")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="배치당 쿼리 수 (micro_batch max_batch_size와 동일하게)")
    parser.add_argument("--bursts", type=int, default=5,
                        help="버스트 반복 횟수")
    parser.add_argument("--burst-interval", type=float, default=3.0,
                        help="버스트 간격 (초)")
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--unique-queries", action="store_true",
                        help="매 요청마다 랜덤 suffix를 붙여 캐시 우회")
    args = parser.parse_args()

    asyncio.run(main(
        url=args.url,
        concurrent_batches=args.concurrent_batches,
        batch_size=args.batch_size,
        bursts=args.bursts,
        burst_interval_s=args.burst_interval,
        timeout=args.timeout,
        unique_queries=args.unique_queries,
    ))
