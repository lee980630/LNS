"""
Frozen generator load test — local vLLM server.

Tests concurrent request handling to find the timeout threshold.

Usage:
  python lsm_tmp_depercated/frozen_gen_load_test.py
  python lsm_tmp_depercated/frozen_gen_load_test.py --concurrent 16 --rounds 3 --with-image
  python lsm_tmp_depercated/frozen_gen_load_test.py --sweep  # 1,4,8,16,32 순서로 자동 스윕
"""

import argparse
import asyncio
import base64
import statistics
import time
from dataclasses import dataclass, field
from io import BytesIO

import aiohttp
from aiohttp_socks import ProxyConnector

BASE_URL = "http://100.84.210.95:8000/v1"
MODEL = "qwen3-vl-32b-fp8-dp2"
TIMEOUT = 60.0
SOCKS5_PROXY = "socks5://localhost:1055"

SAMPLE_QUESTIONS = [
    "What is shown in the slide?",
    "What is the main topic of this presentation?",
    "Describe the chart in the image.",
    "What percentage is shown in the graph?",
    "What are the key findings presented?",
    "What year does this data refer to?",
    "What is the title of this slide?",
    "Summarize the information shown.",
]


def make_dummy_image_base64(width: int = 224, height: int = 224) -> str:
    """PIL 없이 최소 PNG 바이트를 생성해 base64로 반환."""
    try:
        from PIL import Image
        img = Image.new("RGB", (width, height), color=(100, 149, 237))
        buf = BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    except ImportError:
        # 1x1 PNG (43 bytes) — fallback
        PNG_1X1 = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
            b"\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00"
            b"\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18"
            b"\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        return base64.b64encode(PNG_1X1).decode("utf-8")


@dataclass
class RequestResult:
    request_id: int
    elapsed_ms: float
    success: bool
    error: str = ""
    output_tokens: int = 0


@dataclass
class RoundResult:
    concurrent: int
    with_image: bool
    results: list[RequestResult] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.success) / len(self.results)

    @property
    def latencies(self) -> list[float]:
        return [r.elapsed_ms for r in self.results if r.success]


async def send_request(
    session: aiohttp.ClientSession,
    request_id: int,
    question: str,
    image_b64: str | None,
    timeout: float,
) -> RequestResult:
    user_content = [{"type": "text", "text": f"Question: {question}"}]
    if image_b64:
        user_content.insert(0, {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{image_b64}"},
        })

    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": user_content}],
        "max_tokens": 128,
        "temperature": 0.2,
    }

    t0 = time.perf_counter()
    try:
        async with session.post(
            f"{BASE_URL}/chat/completions",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=timeout),
        ) as resp:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            if resp.status != 200:
                text = await resp.text()
                return RequestResult(request_id, elapsed_ms, False, f"HTTP {resp.status}: {text[:120]}")
            data = await resp.json()
            tokens = data.get("usage", {}).get("completion_tokens", 0)
            return RequestResult(request_id, elapsed_ms, True, output_tokens=tokens)
    except asyncio.TimeoutError:
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return RequestResult(request_id, elapsed_ms, False, "TimeoutError")
    except Exception as e:
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return RequestResult(request_id, elapsed_ms, False, str(e)[:120])


async def run_round(
    concurrent: int,
    with_image: bool,
    timeout: float,
) -> RoundResult:
    result = RoundResult(concurrent=concurrent, with_image=with_image)
    image_b64 = make_dummy_image_base64() if with_image else None

    connector = ProxyConnector.from_url(SOCKS5_PROXY)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [
            send_request(
                session=session,
                request_id=i,
                question=SAMPLE_QUESTIONS[i % len(SAMPLE_QUESTIONS)],
                image_b64=image_b64,
                timeout=timeout,
            )
            for i in range(concurrent)
        ]
        result.results = await asyncio.gather(*tasks)

    return result


def print_round_summary(r: RoundResult, label: str = ""):
    latencies = r.latencies
    failed = [x for x in r.results if not x.success]
    tag = f" [{label}]" if label else ""

    print(f"\n  concurrent={r.concurrent} image={'ON' if r.with_image else 'OFF'}{tag}")
    print(f"    성공: {len(latencies)}/{r.concurrent} ({r.success_rate * 100:.0f}%)")
    if latencies:
        sl = sorted(latencies)
        p95_idx = max(0, int(len(sl) * 0.95) - 1)
        print(f"    응답시간: min={min(latencies):.0f}ms  avg={statistics.mean(latencies):.0f}ms  "
              f"p95={sl[p95_idx]:.0f}ms  max={max(latencies):.0f}ms")
    if failed:
        err_summary: dict[str, int] = {}
        for x in failed:
            err_summary[x.error] = err_summary.get(x.error, 0) + 1
        for err, cnt in err_summary.items():
            print(f"    실패 ({cnt}): {err}")


async def run_sweep(rounds: int, timeout: float):
    """concurrent 수를 1→4→8→16→32로 올려가며 임계점 탐색."""
    sweep_levels = [1, 4, 8, 16, 32]
    print("\n" + "=" * 60)
    print("SWEEP MODE — concurrent 수별 임계점 탐색")
    print("=" * 60)

    for concurrent in sweep_levels:
        print(f"\n▶ concurrent={concurrent} × {rounds}회")
        all_results: list[RoundResult] = []
        for i in range(rounds):
            r = await run_round(concurrent, with_image=True, timeout=timeout)
            all_results.append(r)
            print_round_summary(r, label=f"round {i+1}")

        # 합산
        all_lat = [x for r in all_results for x in r.latencies]
        total = sum(len(r.results) for r in all_results)
        fails = sum(1 for r in all_results for x in r.results if not x.success)
        if fails > 0:
            print(f"\n  ⚠️  실패 발생 — concurrent={concurrent}에서 한계 도달 가능성")
        else:
            print(f"\n  ✅ concurrent={concurrent} 전부 성공 (avg={statistics.mean(all_lat):.0f}ms)")

        await asyncio.sleep(2.0)


async def main(
    concurrent: int,
    rounds: int,
    with_image: bool,
    timeout: float,
    sweep: bool,
):
    print("=" * 60)
    print("Frozen Generator Load Test (Local vLLM)")
    print("=" * 60)
    print(f"  URL    : {BASE_URL}")
    print(f"  Model  : {MODEL}")
    print(f"  Timeout: {timeout}s")

    if sweep:
        await run_sweep(rounds=rounds, timeout=timeout)
        return

    print(f"  동시 요청: {concurrent}")
    print(f"  라운드   : {rounds}")
    print(f"  이미지   : {'ON' if with_image else 'OFF'}")
    print("=" * 60)

    all_results: list[RoundResult] = []
    for i in range(rounds):
        print(f"\n라운드 {i + 1}/{rounds} 전송 중...", end="", flush=True)
        t0 = time.perf_counter()
        r = await run_round(concurrent, with_image, timeout)
        print(f" ({(time.perf_counter() - t0) * 1000:.0f}ms)")
        all_results.append(r)
        print_round_summary(r)
        if i < rounds - 1:
            await asyncio.sleep(2.0)

    # 전체 요약
    all_lat = [x for r in all_results for x in r.latencies]
    total = sum(len(r.results) for r in all_results)
    fails = sum(1 for r in all_results for x in r.results if not x.success)

    print("\n" + "=" * 60)
    print("전체 요약")
    print("=" * 60)
    print(f"  총 요청  : {total}")
    print(f"  성공     : {len(all_lat)} ({len(all_lat) / total * 100:.1f}%)")
    print(f"  실패     : {fails}")
    if all_lat:
        sl = sorted(all_lat)
        print(f"  avg      : {statistics.mean(all_lat):.0f}ms")
        print(f"  p50      : {sl[len(sl) // 2]:.0f}ms")
        print(f"  p95      : {sl[int(len(sl) * 0.95)]:.0f}ms")
        print(f"  max      : {max(all_lat):.0f}ms")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--concurrent", type=int, default=8,
                        help="동시 요청 수")
    parser.add_argument("--rounds", type=int, default=3,
                        help="반복 횟수")
    parser.add_argument("--with-image", action="store_true",
                        help="이미지 포함 요청 (실제 훈련과 동일)")
    parser.add_argument("--timeout", type=float, default=TIMEOUT)
    parser.add_argument("--sweep", action="store_true",
                        help="1→4→8→16→32 순서로 concurrent 올려가며 임계점 탐색")
    args = parser.parse_args()

    BASE_URL = args.base_url
    asyncio.run(main(
        concurrent=args.concurrent,
        rounds=args.rounds,
        with_image=args.with_image,
        timeout=args.timeout,
        sweep=args.sweep,
    ))
