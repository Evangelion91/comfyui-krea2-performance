"""Measure warmed ComfyUI renders and compare decoded RGB across paired seeds."""

import argparse
import asyncio
import copy
import hashlib
import io
import json
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter
from urllib.parse import quote, urlsplit
import uuid

import aiohttp
from PIL import Image


SCHEMA_VERSION = 1
MAX_SEED = 2**64 - 1
STATS_ROUTE = "/krea2-accel/stats"
ACCELERATED_PATHS = ("qkv", "fc1", "sage")


class BenchmarkError(Exception):
    """A benchmark failure that can be reported without private request data."""


def is_seed(value):
    return type(value) is int and 0 <= value <= MAX_SEED


def graph_nodes(workflow):
    if not isinstance(workflow, dict) or any(
        not isinstance(node, dict)
        or not isinstance(node.get("class_type"), str)
        or not isinstance(node.get("inputs"), dict)
        for node in workflow.values()
    ):
        raise BenchmarkError("The workflow must be a ComfyUI API-format JSON export.")

    def only_node(class_type):
        nodes = [key for key, node in workflow.items() if node["class_type"] == class_type]
        if len(nodes) != 1:
            raise BenchmarkError(f"The API workflow must contain exactly one {class_type} node.")
        return nodes[0]

    sampler_id = only_node("KSampler")
    save_id = only_node("SaveImage")
    if not is_seed(workflow[sampler_id]["inputs"].get("seed")):
        raise BenchmarkError("KSampler requires a literal integer seed.")
    if not isinstance(workflow[save_id]["inputs"].get("filename_prefix"), str):
        raise BenchmarkError("SaveImage requires a literal filename_prefix.")
    return sampler_id, save_id


def frame_workflow(workflow, sampler_id, save_id, seed, prefix):
    graph = copy.deepcopy(workflow)
    graph[sampler_id]["inputs"]["seed"] = seed
    graph[save_id]["inputs"]["filename_prefix"] = prefix
    return graph


def graph_signature(workflow, sampler_id, save_id):
    graph = frame_workflow(workflow, sampler_id, save_id, 0, "")
    try:
        canonical = json.dumps(graph, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except ValueError:
        raise BenchmarkError("The API workflow contains a non-finite number.") from None
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def warmup_seeds(measured, count):
    reserved = set(measured)
    seed = measured[-1]
    for _ in range(count):
        seed = (seed + 1) & MAX_SEED
        while seed in reserved:
            seed = (seed + 1) & MAX_SEED
        yield seed


async def completion_time(messages, prompt_id, sampler_id):
    sampler_executed = False
    async for message in messages:
        if message.type != aiohttp.WSMsgType.TEXT:
            continue
        try:
            event = json.loads(message.data)
        except ValueError:
            raise BenchmarkError("ComfyUI sent invalid WebSocket JSON.") from None
        data = event.get("data") if isinstance(event, dict) else None
        if not isinstance(data, dict) or data.get("prompt_id") != prompt_id:
            continue
        kind = event.get("type")
        if kind == "executing" and data.get("node") == sampler_id:
            sampler_executed = True
        elif kind == "execution_success":
            finished = perf_counter()
            if not sampler_executed:
                raise BenchmarkError(
                    "KSampler did not execute. Cycle distinct seeds and use --cache-classic "
                    "for both runs if earlier sampler results are being reused."
                )
            return finished
        elif kind in ("execution_error", "execution_interrupted"):
            raise BenchmarkError(f"ComfyUI reported {kind}. Check its server console for details.")
    raise BenchmarkError("The WebSocket closed before the matching execution_success event.")


def output_image(job, save_id, prefix):
    status = job.get("status") if isinstance(job, dict) else None
    if (
        not isinstance(status, dict)
        or status.get("status_str") != "success"
        or status.get("completed") is not True
    ):
        raise BenchmarkError("ComfyUI history did not confirm successful completion.")
    try:
        images = job["outputs"][save_id]["images"]
    except (KeyError, TypeError):
        images = None
    if not isinstance(images, list) or len(images) != 1 or not isinstance(images[0], dict):
        raise BenchmarkError("A measured prompt must write exactly one SaveImage PNG.")
    output = images[0]
    filename = output.get("filename")
    subfolder = output.get("subfolder")
    if (
        not isinstance(filename, str)
        or not filename.startswith(prefix + "_")
        or not filename.lower().endswith(".png")
        or not isinstance(subfolder, str)
        or output.get("type") != "output"
    ):
        raise BenchmarkError("SaveImage history did not identify this frame's PNG output.")
    return {"filename": filename, "subfolder": subfolder, "type": "output"}


def image_signature(png):
    try:
        with Image.open(io.BytesIO(png)) as image:
            if image.format != "PNG" or getattr(image, "n_frames", 1) != 1:
                raise BenchmarkError("ComfyUI /view must return one full PNG image.")
            rgb = image.convert("RGB")
            return rgb.width, rgb.height, hashlib.sha256(rgb.tobytes()).hexdigest()
    except (OSError, ValueError, Image.DecompressionBombError):
        raise BenchmarkError("Could not decode the SaveImage PNG from ComfyUI /view.") from None


def backend_sample_count(stats):
    if stats.get("enabled") is not True:
        raise BenchmarkError("The Krea2 acceleration backend is disabled.")
    samples = stats.get("samples")
    if type(samples) is not int or samples < 0:
        raise BenchmarkError("The backend stats endpoint did not return a valid sample count.")
    return samples


def backend_evidence(stats, previous_samples):
    samples = backend_sample_count(stats)
    if samples <= previous_samples:
        raise BenchmarkError(f"The backend sample count did not advance ({previous_samples} to {samples}).")
    last = stats.get("last")
    if not isinstance(last, dict):
        raise BenchmarkError("The backend stats endpoint is missing the last sample's counters.")
    counters = {name: last.get(name) for name in (*ACCELERATED_PATHS, "fp16")}
    if any(type(value) is not int or value < 0 for value in counters.values()):
        raise BenchmarkError("The backend stats endpoint returned invalid dispatch counters.")
    unused = [name for name in ACCELERATED_PATHS if counters[name] == 0]
    if unused:
        raise BenchmarkError(f"The backend recorded zero dispatches for {', '.join(unused)}.")
    return {"samples": samples, "sample_delta": samples - previous_samples, "last": counters}


def check_http_status(response, route):
    if response.status != 200:
        raise BenchmarkError(f"ComfyUI {route} returned HTTP {response.status}. Check the server console.")


async def request_json(session, method, url, route, **kwargs):
    async with session.request(method, url, allow_redirects=False, **kwargs) as response:
        check_http_status(response, route)
        try:
            data = await response.json()
        except (ValueError, aiohttp.ContentTypeError):
            raise BenchmarkError(f"ComfyUI {route} returned invalid JSON.") from None
    if not isinstance(data, dict):
        raise BenchmarkError(f"ComfyUI {route} returned an unexpected JSON value.")
    return data


class Runner:
    def __init__(self, args, workflow, sampler_id, save_id):
        self.args = args
        self.workflow = workflow
        self.sampler_id = sampler_id
        self.save_id = save_id
        self.client_id = uuid.uuid4().hex

    async def get_history(self, session, prompt_id):
        url = f"{self.args.url}/history/{quote(prompt_id, safe='')}"
        try:
            # The worker can publish execution_success just before updating history.
            async with asyncio.timeout(10):
                while True:
                    history = await request_json(session, "GET", url, "/history")
                    if prompt_id in history:
                        return history[prompt_id]
                    await asyncio.sleep(0.1)
        except TimeoutError:
            raise BenchmarkError("ComfyUI history did not arrive after execution_success.") from None

    async def get_stats(self, session):
        return await request_json(session, "GET", self.args.url + STATS_ROUTE, STATS_ROUTE)

    async def frame(self, session, ws, seed, previous_samples=None):
        prefix = f"krea2-benchmark-{uuid.uuid4().hex}"
        graph = frame_workflow(self.workflow, self.sampler_id, self.save_id, seed, prefix)
        payload = {"prompt": graph, "client_id": self.client_id}
        try:
            async with asyncio.timeout(self.args.timeout):
                started = perf_counter()
                queued = await request_json(
                    session, "POST", self.args.url + "/prompt", "/prompt", json=payload
                )
                prompt_id = queued.get("prompt_id")
                if not isinstance(prompt_id, str) or not prompt_id:
                    raise BenchmarkError("ComfyUI /prompt did not return a prompt ID.")
                finished = await completion_time(ws, prompt_id, self.sampler_id)
        except TimeoutError:
            raise BenchmarkError("Timed out waiting for this frame's execution_success.") from None

        frame = {"seed": seed, "seconds": finished - started}
        if previous_samples is not None:
            frame["backend"] = backend_evidence(await self.get_stats(session), previous_samples)
        job = await self.get_history(session, prompt_id)
        image = output_image(job, self.save_id, prefix)
        async with session.get(self.args.url + "/view", params=image, allow_redirects=False) as response:
            check_http_status(response, "/view")
            width, height, checksum = image_signature(await response.read())
        frame.update(width=width, height=height, rgb_sha256=checksum)
        return frame

    async def series(self):
        frames = []
        timeout = aiohttp.ClientTimeout(total=self.args.timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session, session.ws_connect(
            self.args.url + "/ws", params={"clientId": self.client_id}
        ) as ws:
            for index, seed in enumerate(warmup_seeds(self.args.seeds, self.args.warmups), start=1):
                await self.frame(session, ws, seed)
                print(f"Warm-up {index}/{self.args.warmups} completed", flush=True)

            previous_samples = None
            if self.args.require_backend:
                previous_samples = backend_sample_count(await self.get_stats(session))

            for repeat in range(1, self.args.repeats + 1):
                for seed in self.args.seeds:
                    try:
                        frame = await self.frame(session, ws, seed, previous_samples)
                    except BenchmarkError as error:
                        raise BenchmarkError(f"Seed {seed} repeat {repeat} failed. {error}") from None
                    frame["repeat"] = repeat
                    frames.append(frame)
                    if previous_samples is not None:
                        previous_samples = frame["backend"]["samples"]
                    print(
                        f"Seed {seed} repeat {repeat}    "
                        f"{frame['width']}x{frame['height']}    {frame['seconds']:.3f} s",
                        flush=True,
                    )
        return frames


def make_report(mode, graph_sha256, warmups, seeds, repeats, frames, backend_required):
    by_seed = {seed: [] for seed in seeds}
    for frame in frames:
        by_seed[frame["seed"]].append(frame["seconds"])
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "graph_sha256": graph_sha256,
        "measurement": "POST /prompt to WebSocket execution_success",
        "warmups": warmups,
        "seeds": seeds,
        "repeats": repeats,
        "backend_required": backend_required,
        "median_seconds": median(frame["seconds"] for frame in frames),
        "median_seconds_by_seed": {str(seed): median(times) for seed, times in by_seed.items()},
        "frames": frames,
    }


def report_signatures(report, label):
    if type(report.get("schema_version")) is not int or report["schema_version"] != SCHEMA_VERSION:
        raise BenchmarkError(f"{label} has an unsupported report schema.")
    seeds = report.get("seeds")
    repeats = report.get("repeats")
    frames = report.get("frames")
    if (
        not isinstance(seeds, list)
        or not seeds
        or not all(is_seed(seed) for seed in seeds)
        or len(set(seeds)) != len(seeds)
        or type(repeats) is not int
        or repeats < 1
        or not isinstance(frames, list)
        or len(frames) != len(seeds) * repeats
    ):
        raise BenchmarkError(f"{label} must have exactly one frame per seed and repeat.")
    expected_seeds = set(seeds)
    signatures = {}
    for frame in frames:
        if not isinstance(frame, dict):
            raise BenchmarkError(f"{label} contains an invalid frame record.")
        seed = frame.get("seed")
        repeat = frame.get("repeat")
        if (
            not is_seed(seed)
            or seed not in expected_seeds
            or type(repeat) is not int
            or not 1 <= repeat <= repeats
            or (seed, repeat) in signatures
        ):
            raise BenchmarkError(f"{label} must have exactly one frame per seed and repeat.")
        width, height = frame.get("width"), frame.get("height")
        rgb_sha256 = frame.get("rgb_sha256")
        if (
            type(width) is not int or width < 1 or type(height) is not int or height < 1
            or not isinstance(rgb_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", rgb_sha256)
        ):
            raise BenchmarkError(f"{label} has invalid RGB evidence for seed {seed} repeat {repeat}.")
        signatures[seed, repeat] = (width, height, rgb_sha256)
    return signatures


def baseline_signatures(baseline, graph_sha256, seeds, repeats):
    if baseline.get("graph_sha256") != graph_sha256:
        raise BenchmarkError("Normalized graph SHA-256 differs from the baseline.")
    signatures = report_signatures(baseline, "Baseline")
    if set(baseline["seeds"]) != set(seeds) or baseline["repeats"] != repeats:
        raise BenchmarkError("Use the baseline's set of seeds and repeat count.")
    return signatures


def repeat_failures(signatures, label):
    return [
        f"{label} seed {seed} repeat {repeat} differs from repeat 1."
        for (seed, repeat), signature in sorted(signatures.items())
        if repeat != 1 and signature != signatures[seed, 1]
    ]


def compare_reports(baseline, candidate):
    current = report_signatures(candidate, "Candidate")
    control = baseline_signatures(
        baseline, candidate["graph_sha256"], candidate["seeds"], candidate["repeats"]
    )
    failures = repeat_failures(control, "Baseline") + repeat_failures(current, "Candidate")
    for seed, repeat in sorted(current):
        if current[seed, repeat] != control[seed, repeat]:
            failures.append(f"RGB mismatch for seed {seed} repeat {repeat}. Compare the saved frame records.")
    return failures


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("enter a positive integer")
    return value


def seed_int(text):
    value = int(text)
    if not is_seed(value):
        raise argparse.ArgumentTypeError("enter an unsigned 64-bit integer")
    return value


def server_url(text):
    try:
        parsed = urlsplit(text)
        port = parsed.port
    except ValueError:
        raise argparse.ArgumentTypeError("enter a base HTTP(S) URL with a valid port") from None
    if (
        parsed.scheme not in ("http", "https") or not parsed.hostname
        or "?" in text or "#" in text or parsed.username is not None or port == 0
    ):
        raise argparse.ArgumentTypeError("enter a base HTTP(S) URL")
    return text.rstrip("/")


def read_json(path, description):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raise BenchmarkError(f"Could not read the {description} JSON file.") from None
    if not isinstance(data, dict):
        raise BenchmarkError(f"The {description} JSON must be an object.")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", type=Path, required=True, help="ComfyUI API workflow JSON")
    parser.add_argument("--url", type=server_url, default="http://127.0.0.1:8188", help="ComfyUI server URL")
    parser.add_argument("--seeds", type=seed_int, nargs="+", required=True, help="Distinct measured seeds")
    parser.add_argument("--warmups", type=positive_int, default=1, help="Excluded warm-up frames (default 1)")
    parser.add_argument("--repeats", type=positive_int, default=2, help="Measured frames per seed (default 2)")
    parser.add_argument("--label", required=True, help="Short public mode label, such as baseline or accelerated")
    parser.add_argument("--output", type=Path, required=True, help="New benchmark report JSON file")
    parser.add_argument("--against", type=Path, help="Baseline report JSON for exact RGB comparison")
    parser.add_argument("--require-backend", action="store_true", help="Verify Krea2 dispatch in every measured frame")
    parser.add_argument("--timeout", type=positive_int, default=180, help="Frame and HTTP request timeout in seconds")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be distinct")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", args.label):
        parser.error("--label must use 1 to 40 letters, digits, hyphens, or underscores")

    try:
        if args.output.exists() or args.output.is_symlink():
            raise BenchmarkError("The output report already exists. Choose a new --output filename.")
        if not args.output.parent.is_dir():
            raise BenchmarkError("The directory for the output report does not exist.")
        workflow = read_json(args.workflow, "workflow")
        sampler_id, save_id = graph_nodes(workflow)
        graph_sha256 = graph_signature(workflow, sampler_id, save_id)
        baseline = read_json(args.against, "baseline report") if args.against else None
        if baseline is not None:
            baseline_signatures(baseline, graph_sha256, args.seeds, args.repeats)

        frames = asyncio.run(Runner(args, workflow, sampler_id, save_id).series())
        report = make_report(
            args.label, graph_sha256, args.warmups, args.seeds, args.repeats, frames, args.require_backend
        )
        if baseline is not None:
            failures = compare_reports(baseline, report)
            report["comparison"] = {"matches": not failures, "issues": failures}
        else:
            failures = repeat_failures(report_signatures(report, "Run"), "Run")
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(report, output, indent=2, allow_nan=False)
            output.write("\n")
    except BenchmarkError as error:
        print(f"Benchmark failed. {error}", file=sys.stderr)
        return 1
    except (aiohttp.ClientError, TimeoutError):
        print("Benchmark failed. Could not complete a request to ComfyUI.", file=sys.stderr)
        return 1
    except OSError:
        print("Benchmark failed. Could not access the report destination or the ComfyUI connection.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Benchmark interrupted.", file=sys.stderr)
        return 130

    print(f"{args.label} median {report['median_seconds']:.3f} s across {len(frames)} measured frames.")
    if failures:
        for failure in failures:
            print(failure, file=sys.stderr)
        return 1
    if baseline is not None:
        print("Every paired RGB frame matches the baseline and repeats are stable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
