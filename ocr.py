#!/usr/bin/env python3
"""Bengali and English document pages to Markdown on a CPU.

Runs Granite Docling V2 500M (4-bit) with the Bengali adapter in llama.cpp. Every page is read with the adapter first. Pages
that are not mostly Bengali script, or whose output is broken, are read again with the adapter switched off (the base model).

    python ocr.py page.jpg scan.pdf folder/ -o out
    python ocr.py english.pdf --base-only        # no Bengali: skips the adapter pass
"""
import argparse
import base64
import hashlib
import io
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageOps

from routing import INVALID, Router, parse

ROOT = Path(__file__).resolve().parent
SERVER = ROOT / "vendor/llama.cpp/build/bin/llama-server"
TEXT = ROOT / "models/granite-docling-v2-500m-text-Q4_K_M.gguf"
VISION = ROOT / "models/granite-docling-v2-500m-mmproj-f16.gguf"
LORA = ROOT / "models/bengali-lora-f16.gguf"
ADAPTER = ROOT / "models/adapter"
IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
END = "<|end_of_text|>"
IMAGE_TOKENS = 4096        # context kept for the page image: at most 55 tiles of 64 tokens, plus separators
PDF_LOCK = threading.Lock()        # pdfium is not thread-safe


def physical_cores():
    """cores this process may use, counting two hyper-threads as one"""
    cpus = os.sched_getaffinity(0)
    try:
        return len({Path(f"/sys/devices/system/cpu/cpu{n}/topology/thread_siblings_list").read_text() for n in cpus})
    except OSError:
        return len(cpus)


def is_loop(tail, longest=60):
    """True if the tail is one unit of at most `longest` pieces, repeated from start to end"""
    for n in range(1, longest + 1):
        part = tail[-(len(tail) // n * n):]
        if all(piece == part[i % n] for i, piece in enumerate(part)):
            return True
    return False


class Engine:
    """llama-server on a private local port, with the adapter loaded and switched on or off per request"""

    def __init__(self, threads, parallel, max_tokens):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url, self.max_tokens, self.log = f"http://127.0.0.1:{port}", max_tokens, ROOT / "llama-server.log"
        with open(self.log, "w") as log:
            self.process = subprocess.Popen(
                [SERVER, "-m", TEXT, "--mmproj", VISION, "--lora", LORA, "--host", "127.0.0.1", "--port", str(port), "--jinja", "--special",
                 "-t", str(threads), "-tb", str(threads), "-np", str(parallel), "-c", str(parallel * (max_tokens + IMAGE_TOKENS)), "--no-warmup"],
                stdout=log, stderr=subprocess.STDOUT)

    def __enter__(self):
        for _ in range(600):
            if self.process.poll() is not None:
                break
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5):
                    return self
            except OSError:
                time.sleep(0.2)
        self.close()
        raise SystemExit("llama-server did not start:\n" + self.log.read_text()[-2000:])

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.process.terminate()
        self.process.wait()

    def read(self, png, adapter):
        """one greedy pass over a page image"""
        body = {"messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
                    {"type": "text", "text": "<doclang>"}]}],
                "temperature": 0, "max_tokens": self.max_tokens, "stream": True, "cache_prompt": False,
                "lora": [{"id": 0, "scale": 1.0 if adapter else 0.0}]}
        request = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        pieces, finish, timings = [], None, {}
        try:
            with urllib.request.urlopen(request, timeout=3600) as response:
                for line in response:
                    if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                        continue
                    event = json.loads(line[6:])
                    if "error" in event:
                        raise RuntimeError(event["error"])
                    timings = event.get("timings") or timings
                    for choice in event.get("choices", []):
                        finish = choice.get("finish_reason") or finish
                        if piece := choice["delta"].get("content"):
                            pieces.append(piece)
                            if len(pieces) >= 600 and len(pieces) % 50 == 0 and is_loop(pieces[-600:]):
                                finish = "loop"
                    if finish == "loop":
                        break        # closing the connection stops the generation
        except urllib.error.HTTPError as e:
            raise RuntimeError(e.read().decode(errors="replace")[:500]) from None
        return {"doclang": "".join(pieces).removesuffix(END), "complete": finish == "stop", "tokens": timings.get("predicted_n", len(pieces))}


@dataclass
class Page:
    name: str        # of the output files
    source: Path
    number: int
    key: str        # changes when the input, the settings or the adapter change
    seconds: float = 0.0
    first: dict | None = None        # the adapter's output, when the page is read again with the base model
    reason: str | None = None

    def fail(self, error):
        print(f"{self.source.name} p{self.number}: FAILED: {error}", file=sys.stderr, flush=True)


def count_pages(source):
    if source.suffix.lower() == ".pdf":
        with pdfium.PdfDocument(source) as document:
            return len(document)
    with Image.open(source) as image:
        return getattr(image, "n_frames", 1)


def render(page, dpi):
    """the page as PNG bytes"""
    if page.source.suffix.lower() == ".pdf":
        with PDF_LOCK, pdfium.PdfDocument(page.source) as document:
            document.init_forms()        # draws filled-in form fields too
            image = document[page.number - 1].render(scale=dpi / 72).to_pil().convert("RGB")
    else:
        with Image.open(page.source) as opened:
            opened.seek(page.number - 1)
            image = ImageOps.exif_transpose(opened).convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, "PNG", compress_level=1)
    return buffer.getvalue()


def find_inputs(paths):
    files = []
    for path in map(Path, paths):
        if path.is_dir():
            files += sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGES | {".pdf"})
        elif path.is_file():
            files.append(path)
        else:
            raise SystemExit(f"Not found: {path}")
    if not files:
        raise SystemExit("No images or PDFs to read.")
    stems = [f.stem for f in files]
    names = [f.stem if stems.count(f.stem) == 1 else f.name.replace(".", "_") for f in files]
    if len(set(names)) < len(names):
        raise SystemExit("Two inputs have the same file name. Run them separately, with different -o folders.")
    return dict(zip(names, files))


def read_pages(pool, engine, pages, adapter, dpi):
    """Read pages in parallel, yielding (page, result) as they finish. The result is None if reading failed."""
    def read(page):
        start = time.time()
        result = engine.read(render(page, dpi), adapter)
        page.seconds += time.time() - start
        return result

    futures = {pool.submit(read, page): page for page in pages}
    for future in as_completed(futures):
        try:
            result = future.result()
        except Exception as e:
            futures[future].fail(e)
            result = None
        yield futures[future], result


def convert(files, out, engine, router, parallel, dpi, base_only):
    """Read every page, writing NAME.jsonl as pages finish and NAME.md at the end. Returns the number of failures."""
    out.mkdir(parents=True, exist_ok=True)
    records, todo, failed = {}, [], 0
    settings = f"{dpi} {base_only} {engine.max_tokens} {hashlib.sha256(LORA.read_bytes()).hexdigest()}".encode()
    for name, source in files.items():
        key = hashlib.sha256(source.read_bytes() + settings).hexdigest()[:16]
        try:
            pages = [Page(name, source, n + 1, key) for n in range(count_pages(source))]
        except Exception as e:
            print(f"{source.name}: FAILED: cannot open it: {e}", file=sys.stderr, flush=True)
            failed += 1
            continue
        log = out / f"{name}.jsonl"
        old = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        records[name] = {r["page"]: r for r in old if r["key"] == key}        # finished in an earlier run
        log.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records[name].values()))
        todo += [page for page in pages if page.number not in records[name]]

    def finish(page, result, model):
        markdown, quality = router.to_markdown(result["doclang"])
        record = {"key": page.key, "page": page.number, "model": model, "reason": page.reason, "complete": result["complete"],
                  "quality": quality, "seconds": round(page.seconds, 1), "tokens": result["tokens"], "markdown": markdown,
                  "doclang": result["doclang"]}
        records[page.name][page.number] = record
        with open(out / f"{page.name}.jsonl", "a") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
        notes = [page.reason, None if result["complete"] else "UNFINISHED", None if quality == "exact" else quality]
        notes = "; ".join(n for n in notes if n)
        print(f"{page.source.name} p{page.number}: {model}, {page.seconds:.0f} s, {result['tokens']} tokens" + (f" ({notes})" if notes else ""), flush=True)

    # llama-server does not batch requests with different adapter settings, so the two passes run one after the other
    again = todo if base_only else []
    pool = ThreadPoolExecutor(parallel)
    try:
        for page, result in [] if base_only else read_pages(pool, engine, todo, True, dpi):
            if result is None:
                failed += 1
                continue
            page.reason = router.base_reason(result["doclang"], result["complete"])
            if page.reason:
                page.first = result
                again.append(page)
                print(f"{page.source.name} p{page.number}: {page.reason}, will be read again with the base model", flush=True)
            else:
                finish(page, result, "adapter")
        for page, result in read_pages(pool, engine, again, False, dpi):
            if result is None:
                failed += 1
            elif page.first and page.reason != INVALID and parse(result["doclang"]) is None:
                page.reason = "base output not valid"
                finish(page, page.first, "adapter")
            else:
                finish(page, result, "base")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)        # after Ctrl-C, drop the pages that are still waiting

    for name, pages in records.items():
        texts = [pages[n]["markdown"] if len(pages) == 1 else f"<!-- page {n} -->\n\n{pages[n]['markdown']}" for n in sorted(pages)]
        if texts:
            (out / f"{name}.md").write_text("\n\n".join(texts) + "\n")
    return failed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="images, PDFs or folders of them")
    ap.add_argument("-o", "--out", type=Path, default=Path("out"), help="output folder (default: out)")
    ap.add_argument("--base-only", action="store_true", help="read each page once with the base model, without the Bengali adapter")
    ap.add_argument("--parallel", type=int, default=4, help="pages read at the same time (default: 4)")
    ap.add_argument("--threads", type=int, default=physical_cores(), help="CPU threads (default: physical cores)")
    ap.add_argument("--dpi", type=int, default=200, help="resolution for PDF pages (default: 200)")
    ap.add_argument("--max-tokens", type=int, default=8192, help="longest output per page (default: 8192)")
    a = ap.parse_args()
    missing = [str(p.relative_to(ROOT)) for p in (SERVER, TEXT, VISION, LORA, ADAPTER / "router.json") if not p.exists()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)}. Run ./setup.sh first.")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))        # so that llama-server is stopped too
    files, router, start = find_inputs(a.inputs), Router(ADAPTER), time.time()
    with Engine(a.threads, a.parallel, a.max_tokens) as engine:
        failed = convert(files, a.out, engine, router, a.parallel, a.dpi, a.base_only)
    print(f"Done in {time.time() - start:.0f} s. Results: {a.out}/")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("Stopped. Finished pages are saved: run the same command again to continue.")
