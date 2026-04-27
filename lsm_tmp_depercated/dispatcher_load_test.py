"""
Dispatcher-aware search load test.

실제 LNS 훈련 패턴 시뮬레이션:
  - N개 agent가 동시에 실행되지만, 각자 다른 시점에 search 호출
  - _BatchingSearchDispatcher를 실제로 거쳐서 HTTP 배치 구성
  - batch_timeout_ms / max_batch_size 설정별 효과 측정

search_load_test.py와의 차이:
  - search_load_test.py: 꽉 찬 배치를 직접 서버로 전송 (best case)
  - 이 스크립트:        각 agent가 제각각 타이밍에 dispatcher를 통해 호출 (실제 훈련 패턴)

Usage:
  python lsm_tmp_depercated/dispatcher_load_test.py
  python lsm_tmp_depercated/dispatcher_load_test.py --batch-timeout-ms 200 --max-batch-size 32
  python lsm_tmp_depercated/dispatcher_load_test.py --compare
"""

import argparse
import asyncio
import os
import random
import statistics
import sys
import time
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from verl.tools.LNS.search_tool import _BatchingSearchDispatcher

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


class InstrumentedDispatcher(_BatchingSearchDispatcher):
    """_BatchingSearchDispatcher를 상속해 실제 HTTP 배치 크기와 레이턴시를 기록."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_sizes: list[int] = []
        self.http_latencies_ms: list[float] = []

    async def _flush_batch(self, batch):
        t0 = time.perf_counter()
        try:
            await super()._flush_batch(batch)
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            self.batch_sizes.append(len(batch))
            self.http_latencies_ms.append(elapsed_ms)


@dataclass
class AgentResult:
    agent_id: int
    turn_latencies_ms: list[float] = field(default_factory=list)
    errors: int = 0


async def simulate_agent(
    agent_id: int,
    dispatcher: InstrumentedDispatcher,
    n_turns: int,
    gen_time_mean: float,
    gen_time_std: float,
) -> AgentResult:
    """한 agent의 [생성 → search] 사이클을 n_turns번 반복."""
    result = AgentResult(agent_id=agent_id)

    for _ in range(n_turns):
        # LLM 생성 시간 시뮬레이션 (agent마다 staggered)
        gen_time = max(0.05, random.gauss(gen_time_mean, gen_time_std))
        await asyncio.sleep(gen_time)

        query = random.choice(SAMPLE_QUERIES)
        numeric_id = str(agent_id % 6667 + 1)

        t0 = time.perf_counter()
        try:
            await dispatcher.search(query=query, numeric_id=numeric_id)
        except Exception:
            result.errors += 1
        finally:
            result.turn_latencies_ms.append((time.perf_counter() - t0) * 1000)

    return result


async def run_experiment(
    url: str,
    n_agents: int,
    n_turns: int,
    max_batch_size: int,
    batch_timeout_ms: int,
    gen_time_mean: float,
    gen_time_std: float,
    http_timeout: int,
) -> dict:
    dispatcher = InstrumentedDispatcher(
        url=url,
        timeout=http_timeout,
        max_batch_size=max_batch_size,
        batch_timeout_ms=batch_timeout_ms,
    )

    t_start = time.perf_counter()
    tasks = [
        simulate_agent(i, dispatcher, n_turns, gen_time_mean, gen_time_std)
        for i in range(n_agents)
    ]
    results = await asyncio.gather(*tasks)
    total_elapsed = time.perf_counter() - t_start

    all_latencies = [lat for r in results for lat in r.turn_latencies_ms]
    total_errors = sum(r.errors for r in results)
    total_requests = n_agents * n_turns
    sorted_lat = sorted(all_latencies)

    batch_dist: dict[int, int] = {}
    for s in dispatcher.batch_sizes:
        batch_dist[s] = batch_dist.get(s, 0) + 1

    return {
        "max_batch_size": max_batch_size,
        "batch_timeout_ms": batch_timeout_ms,
        "total_elapsed_s": total_elapsed,
        "total_requests": total_requests,
        "total_errors": total_errors,
        "throughput_rps": total_requests / total_elapsed,
        "e2e_avg_ms": statistics.mean(all_latencies) if all_latencies else 0,
        "e2e_p95_ms": sorted_lat[int(len(sorted_lat) * 0.95)] if sorted_lat else 0,
        "e2e_max_ms": max(all_latencies) if all_latencies else 0,
        "http_n_batches": len(dispatcher.batch_sizes),
        "http_batch_avg": statistics.mean(dispatcher.batch_sizes) if dispatcher.batch_sizes else 0,
        "http_batch_max": max(dispatcher.batch_sizes) if dispatcher.batch_sizes else 0,
        "http_latency_avg_ms": statistics.mean(dispatcher.http_latencies_ms) if dispatcher.http_latencies_ms else 0,
        "batch_dist": batch_dist,
    }


def print_result(r: dict, label: str = ""):
    tag = f"[{label}] " if label else ""
    print(f"\n  {tag}timeout={r['batch_timeout_ms']}ms  max_batch={r['max_batch_size']}")
    print(f"    총 소요시간        : {r['total_elapsed_s']:.1f}s")
    print(f"    throughput         : {r['throughput_rps']:.1f} req/s")
    print(f"    에러               : {r['total_errors']}/{r['total_requests']}")
    print(f"    E2E 레이턴시 avg   : {r['e2e_avg_ms']:.0f}ms  p95={r['e2e_p95_ms']:.0f}ms  max={r['e2e_max_ms']:.0f}ms")
    print(f"    HTTP 배치 횟수     : {r['http_n_batches']}")
    print(f"    HTTP batch avg     : {r['http_batch_avg']:.1f}  (max={r['http_batch_max']})")
    print(f"    HTTP 레이턴시 avg  : {r['http_latency_avg_ms']:.0f}ms")

    # batch 크기 분포 (상위 5)
    dist_top = sorted(r["batch_dist"].items(), key=lambda x: -x[1])[:6]
    dist_str = "  ".join(f"size{k}={v}회" for k, v in dist_top)
    print(f"    batch 크기 분포    : {dist_str}")


async def main(args):
    print("=" * 65)
    print("Dispatcher-aware Search Load Test")
    print("(실제 훈련 패턴 시뮬레이션: staggered generation + dispatcher)")
    print("=" * 65)
    print(f"  URL               : {args.url}")
    print(f"  에이전트 수        : {args.n_agents}  ({args.n_agents // 8} prompts × 8 agents)")
    print(f"  턴 수             : {args.n_turns}")
    print(f"  생성 시간          : mean={args.gen_time_mean}s  std={args.gen_time_std}s")
    print("=" * 65)

    if args.compare:
        # 현재 설정 vs 개선 후보들
        configs = [
            (16,  20,  "현재"),
            (16,  200, "timeout↑"),
            (32,  200, "timeout↑ + batch↑"),
            (64,  500, "극단"),
        ]
        print("\n[비교 모드] 설정별 순차 실험\n")
        for max_batch_size, batch_timeout_ms, label in configs:
            print(f"  실험: {label} (timeout={batch_timeout_ms}ms, max_batch={max_batch_size}) ...", end="", flush=True)
            result = await run_experiment(
                url=args.url,
                n_agents=args.n_agents,
                n_turns=args.n_turns,
                max_batch_size=max_batch_size,
                batch_timeout_ms=batch_timeout_ms,
                gen_time_mean=args.gen_time_mean,
                gen_time_std=args.gen_time_std,
                http_timeout=args.http_timeout,
            )
            print(" 완료")
            print_result(result, label=label)
    else:
        print(f"\n  실험: timeout={args.batch_timeout_ms}ms, max_batch={args.max_batch_size} ...", end="", flush=True)
        result = await run_experiment(
            url=args.url,
            n_agents=args.n_agents,
            n_turns=args.n_turns,
            max_batch_size=args.max_batch_size,
            batch_timeout_ms=args.batch_timeout_ms,
            gen_time_mean=args.gen_time_mean,
            gen_time_std=args.gen_time_std,
            http_timeout=args.http_timeout,
        )
        print(" 완료")
        print_result(result)

    print("\n" + "=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://163.239.28.21:5002/search")
    parser.add_argument("--n-agents", type=int, default=512,
                        help="동시 에이전트 수 (train_batch_size × n_agent, 기본 64×8=512)")
    parser.add_argument("--n-turns", type=int, default=5,
                        help="에이전트당 search 호출 횟수 (max_turns 절반 정도로 설정)")
    parser.add_argument("--gen-time-mean", type=float, default=2.0,
                        help="LLM 생성 시간 평균 (초)")
    parser.add_argument("--gen-time-std", type=float, default=1.0,
                        help="LLM 생성 시간 표준편차 (초)")
    parser.add_argument("--max-batch-size", type=int, default=16)
    parser.add_argument("--batch-timeout-ms", type=int, default=20)
    parser.add_argument("--http-timeout", type=int, default=30,
                        help="HTTP 요청 타임아웃 (초)")
    parser.add_argument("--compare", action="store_true",
                        help="현재 설정 vs 개선 후보 4가지를 한번에 비교")
    args = parser.parse_args()

    asyncio.run(main(args))
