"""
dt_creation.py — LLM Dataset Downloader
Step 0 : Clears previous HuggingFace cache for these 3 datasets
Step 1+: Downloads, cleans and saves each dataset as a separate .txt file

Output (inside dataset/ folder next to this script):
    tinystories.txt
    openwebtext.txt
    wikitext.txt
"""

import re
import os
import time
import shutil
import socket
import threading

# ── Suppress HuggingFace Windows warnings ────────────────────────────────────
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"]           = "false"
os.environ["HF_HOME"] = r"E:\radiverse_gpt_v1\hf_cache"
os.environ["HF_DATASETS_CACHE"] = r"E:\radiverse_gpt_v1\hf_cache"
os.environ["HF_HUB_CACHE"] = r"E:\radiverse_gpt_v1\hf_cache"
os.environ["HUGGINGFACE_HUB_CACHE"] = r"E:\radiverse_gpt_v1\hf_cache"

# ── Auto-install rich ─────────────────────────────────────────────────────────
try:
    from rich.console import Console
    from rich.live import Live
    from rich.table import Table
    from rich.panel import Panel
    from rich import box
    from rich.align import Align
    from rich.prompt import Confirm
except ImportError:
    os.system("pip install rich -q")
    from rich.console import Console
    from rich.live import Live
    from rich.table import Table
    from rich.panel import Panel
    from rich import box
    from rich.align import Align
    from rich.prompt import Confirm

# ── Auto-install datasets ─────────────────────────────────────────────────────
try:
    from datasets import load_dataset
except ImportError:
    os.system("pip install datasets -q")
    from datasets import load_dataset

console = Console()

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

# RADIVERSE GPT STORAGE CONFIG
ROOT_DIR = r"E:\radiverse_gpt_v1"
DATASET_DIR = os.path.join(ROOT_DIR, "dataset")
CACHE_DIR = os.path.join(ROOT_DIR, "hf_cache")
LOG_DIR = os.path.join(ROOT_DIR, "logs")
CHECKPOINT_DIR = os.path.join(ROOT_DIR, "checkpoints")

# HUGGING FACE E-DRIVE CACHE CONFIG

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(os.path.join(CACHE_DIR, "datasets"), exist_ok=True)
os.makedirs(os.path.join(CACHE_DIR, "hub"), exist_ok=True)

HF_CACHE_ROOT = CACHE_DIR

DATASETS = {
    "tinystories": {
        "hf_id"      : "roneneldan/TinyStories",
        "hf_config"  : None,
        "split"      : "train",
        "output"     : os.path.join(DATASET_DIR, "tinystories.txt"),
        "color"      : "cyan",
        "description": "Storytelling core — clean grammar, simple sentences",
        "cache_name" : "datasets--roneneldan--TinyStories",
    },
    "openwebtext": {
        "hf_id"      : "Skylion007/openwebtext",
        "hf_config"  : None,
        "split"      : "train",
        "output"     : os.path.join(DATASET_DIR, "openwebtext.txt"),
        "color"      : "yellow",
        "description": "Conversational diversity — real-world web prose",
        "cache_name" : "datasets--Skylion007--openwebtext",
    },
    "wikitext": {
        "hf_id"      : "Salesforce/wikitext",
        "hf_config"  : "wikitext-103-raw-v1",
        "split"      : "train",
        "output"     : os.path.join(DATASET_DIR, "wikitext.txt"),
        "color"      : "magenta",
        "description": "Factual grounding — structured encyclopedic text",
        "cache_name" : "datasets--Salesforce--wikitext",
    },
}

MIN_CHARS = 40      # drop any row shorter than this after cleaning
SEED      = 42
CHUNK     = 10_000  # rows per write batch

# ═══════════════════════════════════════════════════════════════════════════════
# DOWNLOAD DASHBOARD HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def format_bytes(size_mb: float) -> str:
    """Return a readable size string from MB."""
    if size_mb >= 1024:
        return f"{size_mb / 1024:.1f} GB"
    if size_mb >= 1:
        return f"{size_mb:.1f} MB"
    return f"{size_mb * 1024:.1f} KB"


def format_duration(seconds: float) -> str:
    """Return a human-friendly duration string."""
    if seconds is None or seconds <= 0:
        return "00:00"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def get_free_space_gb(path: str) -> float:
    """Return free space in GB for a path."""
    return shutil.disk_usage(path).free / (1024 ** 3)


def get_internet_status() -> str:
    """Check whether a simple socket connection succeeds."""
    try:
        socket.create_connection(("8.8.8.8", 53), timeout=1.5)
        return "Connected"
    except OSError:
        return "Disconnected"


class DownloadTracker:
    def __init__(self, name: str, hf_id: str, position: int, total: int):
        self.name = name
        self.hf_id = hf_id
        self.position = position
        self.total = total
        self.start_time = time.time()
        self.start_cache_mb = get_folder_size_mb(CACHE_DIR)
        self.downloaded_mb = 0.0
        self.total_mb = None
        self.speed_mb = 0.0
        self.remaining_mb = None
        self.eta_seconds = None
        self.internet_status = get_internet_status()
        self._stop_event = threading.Event()
        self._thread = None

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._update_loop, daemon=True)
            self._thread.start()

    def _update_loop(self):
        previous_mb = self.start_cache_mb
        previous_time = self.start_time
        while not self._stop_event.is_set():
            current_mb = get_folder_size_mb(CACHE_DIR)
            self.downloaded_mb = max(0.0, current_mb - self.start_cache_mb)
            current_time = time.time()
            delta_size = current_mb - previous_mb
            delta_time = current_time - previous_time
            if delta_time > 0:
                self.speed_mb = max(0.0, delta_size / delta_time)
            self.internet_status = get_internet_status()
            if self.total_mb is not None and self.speed_mb > 0:
                self.remaining_mb = max(0.0, self.total_mb - self.downloaded_mb)
                self.eta_seconds = self.remaining_mb / self.speed_mb
            previous_mb = current_mb
            previous_time = current_time
            time.sleep(0.5)

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        final_cache_mb = get_folder_size_mb(CACHE_DIR)
        self.downloaded_mb = max(0.0, final_cache_mb - self.start_cache_mb)
        elapsed = max(1e-6, time.time() - self.start_time)
        self.speed_mb = self.downloaded_mb / elapsed
        self.total_mb = self.downloaded_mb
        self.remaining_mb = 0.0
        self.eta_seconds = 0.0
        return self.downloaded_mb


class DownloadDashboard:
    def __init__(self, tracker: DownloadTracker):
        self.tracker = tracker

    def __rich_console__(self, console, options):
        status_table = Table.grid(expand=True)
        status_table.add_column(justify="right", style="bold white", ratio=32)
        status_table.add_column(justify="left", style="white", ratio=68)

        downloaded = format_bytes(self.tracker.downloaded_mb)
        total_size = format_bytes(self.tracker.total_mb) if self.tracker.total_mb is not None else "Calculating"
        remaining = format_bytes(self.tracker.remaining_mb) if self.tracker.remaining_mb is not None else "Calculating"
        percent = "100%" if self.tracker.total_mb is not None and self.tracker.total_mb > 0 else "Calculating"
        if self.tracker.total_mb is not None and self.tracker.total_mb > 0:
            percent = f"{min(100, int((self.tracker.downloaded_mb / self.tracker.total_mb) * 100))}%"

        status_table.add_row("Dataset Name :", self.tracker.name)
        status_table.add_row("Dataset Source :", self.tracker.hf_id)
        status_table.add_row("Downloaded :", downloaded)
        status_table.add_row("Total Size :", total_size)
        status_table.add_row("Remaining :", remaining)
        status_table.add_row("Percentage :", percent)
        status_table.add_row("Download Speed :", f"{self.tracker.speed_mb:.1f} MB/s")
        status_table.add_row("ETA :", format_duration(self.tracker.eta_seconds))
        status_table.add_row("Internet Status :", self.tracker.internet_status)

        header_table = Table.grid(expand=True)
        header_table.add_column(justify="center")
        header_table.add_row("[bold cyan]CURRENT DATASET[/bold cyan]")
        header_table.add_row(f"Dataset {self.tracker.position}/{self.tracker.total}")
        header_table.add_row(f"[bold]{self.tracker.name}[/bold]")
        header_table.add_row(f"{percent} Complete")

        yield Panel(header_table, border_style="cyan", padding=(1, 2))
        yield Panel(status_table, title="Download Dashboard", border_style="green", padding=(1, 2))


# ═══════════════════════════════════════════════════════════════════════════════
# TEXT CLEANER
# ═══════════════════════════════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    """Strip markup, URLs, special chars. Return plain ASCII prose only."""
    if not text or not isinstance(text, str):
        return ""
    text = re.sub(r"=+\s.*?\s=+",            "", text)   # == Wiki Headings ==
    text = re.sub(r"\[\[.*?\]\]",             "", text)   # [[wiki links]]
    text = re.sub(r"\{\{.*?\}\}",             "", text)   # {{templates}}
    text = re.sub(r"<[^>]+>",                 "", text)   # <html tags>
    text = re.sub(r"https?://\S+",            "", text)   # http/https URLs
    text = re.sub(r"www\.\S+",                "", text)   # www. links
    text = re.sub(r"[^a-zA-Z0-9\s.,!?'\"-]", " ", text)  # special characters
    text = re.sub(r"\s+",                     " ", text).strip()
    return text

def clean_batch(batch):
    return {"text": [clean_text(t) for t in batch["text"]]}

# ═══════════════════════════════════════════════════════════════════════════════
# DISPLAY HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def print_banner():
    console.print()
    console.print(Panel.fit(
        "[bold cyan]LLM Dataset Downloader[/bold cyan]\n"
        "[dim]Clears old cache then downloads each dataset as a clean .txt[/dim]\n\n"
        "[bold white]  tinystories.txt[/bold white]  [dim]— Storytelling core[/dim]\n"
        "[bold white]  openwebtext.txt[/bold white]  [dim]— Conversational diversity[/dim]\n"
        "[bold white]  wikitext.txt   [/bold white]  [dim]— Factual grounding[/dim]",
        border_style="cyan",
        padding=(1, 4),
    ))
    console.print(Panel.fit(
        "[bold green]Storage Configuration[/bold green]\n"
        f"Dataset Folder : [cyan]{DATASET_DIR}[/cyan]\n"
        f"Cache Folder   : [cyan]{CACHE_DIR}[/cyan]\n"
        f"Free Space Remaining : [cyan]{get_free_space_gb(ROOT_DIR):.1f} GB[/cyan]",
        border_style="green",
        padding=(1, 4),
    ))
    console.print()


def print_dataset_header(name, meta):
    console.print()
    console.rule(
        f"[bold {meta['color']}]{name.upper()}[/bold {meta['color']}]"
        f"  [dim]{meta['description']}[/dim]"
    )
    console.print()


def print_summary_table(results):
    table = Table(
        title="Download Summary",
        box=box.ROUNDED,
        border_style="green",
        header_style="bold green",
        show_lines=True,
    )
    table.add_column("Dataset",      style="bold white", justify="left")
    table.add_column("Raw Rows",     style="yellow",     justify="right")
    table.add_column("After Filter", style="cyan",       justify="right")
    table.add_column("Dropped",      style="dim red",    justify="right")
    table.add_column("Output File",  style="green",      justify="left")
    table.add_column("Size",         style="magenta",    justify="right")

    for name, r in results.items():
        dropped   = r["raw"] - r["written"]
        file_size = os.path.getsize(r["output"]) / (1024 * 1024)
        table.add_row(
            name,
            f"{r['raw']:,}",
            f"{r['written']:,}",
            f"{dropped:,}",
            os.path.basename(r["output"]),
            f"{file_size:.1f} MB",
        )

    console.print()
    console.print(Align.center(table))
    console.print()


def print_done(results, elapsed):
    total_written = sum(r["written"] for r in results.values())
    console.print(Panel(
        f"[bold green]All datasets downloaded and saved![/bold green]\n\n"
        f"  Total rows written : [bold white]{total_written:,}[/bold white]\n"
        f"  Output folder      : [cyan]{DATASET_DIR}[/cyan]\n"
        f"  Time elapsed       : [yellow]{elapsed:.1f}s[/yellow]\n\n"
        f"[dim]Next step: run dataset_mixer.py to combine with your chosen ratios.[/dim]",
        border_style="green",
        padding=(1, 3),
    ))


def print_download_summary(results, elapsed: float):
    total_downloaded_mb = sum(r.get("download_mb", 0.0) for r in results.values())
    average_speed = total_downloaded_mb / max(elapsed, 1e-6)
    total_downloaded_text = format_bytes(total_downloaded_mb)
    storage_used_text = total_downloaded_text

    summary_lines = [
        "[bold cyan]DOWNLOAD SUMMARY[/bold cyan]",
        "",
    ]
    for name, r in results.items():
        size_text = format_bytes(r.get("download_mb", 0.0))
        summary_lines.append(f"[bold]{name.capitalize()}[/bold] {size_text} SUCCESS")
    summary_lines.extend([
        "",
        f"[bold]Total Downloaded:[/bold] {total_downloaded_text}",
        f"[bold]Time Taken:[/bold] {format_duration(elapsed)}",
        f"[bold]Average Speed:[/bold] {average_speed:.1f} MB/s",
        f"[bold]Storage Used:[/bold] {storage_used_text}",
    ])

    console.print(Panel("\n".join(summary_lines), border_style="green", padding=(1, 2)))

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 0 — CACHE CLEANER
# ═══════════════════════════════════════════════════════════════════════════════

def get_folder_size_mb(path: str) -> float:
    """Return total size of a folder in MB."""
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            try:
                total += os.path.getsize(fp)
            except OSError:
                pass
    return total / (1024 * 1024)


def clean_cache():
    """Detect and delete previous HuggingFace cache for all 3 datasets."""
    console.rule("[bold red]Step 0 — Clearing Previous Cache[/bold red]")
    console.print()

    # ── Scan what exists ──────────────────────────────────────────────────────
    found = {}
    for name, meta in DATASETS.items():
        cache_path = os.path.join(HF_CACHE_ROOT, meta["cache_name"])
        if os.path.exists(cache_path):
            size_mb = get_folder_size_mb(cache_path)
            found[name] = {"path": cache_path, "size_mb": size_mb}

    # ── Also check for old .txt output files in dataset/ ─────────────────────
    old_txts = []
    for name, meta in DATASETS.items():
        if os.path.exists(meta["output"]):
            size_mb = os.path.getsize(meta["output"]) / (1024 * 1024)
            old_txts.append({"name": os.path.basename(meta["output"]),
                              "path": meta["output"], "size_mb": size_mb})

    if not found and not old_txts:
        console.print("  [green]No previous cache or output files found. Skipping cleanup.[/green]")
        console.print()
        return

    # ── Show what will be deleted ─────────────────────────────────────────────
    table = Table(
        title="Files to be Deleted",
        box=box.ROUNDED,
        border_style="red",
        header_style="bold red",
        show_lines=True,
    )
    table.add_column("Type",     style="bold white", justify="left")
    table.add_column("Name",     style="yellow",     justify="left")
    table.add_column("Location", style="dim",        justify="left")
    table.add_column("Size",     style="red",        justify="right")

    total_size = 0.0

    for name, info in found.items():
        table.add_row(
            "HF Cache",
            name,
            info["path"],
            f"{info['size_mb']:.1f} MB"
        )
        total_size += info["size_mb"]

    for item in old_txts:
        table.add_row(
            "Output TXT",
            item["name"],
            item["path"],
            f"{item['size_mb']:.1f} MB"
        )
        total_size += item["size_mb"]

    console.print(Align.center(table))
    console.print()
    console.print(f"  [bold red]Total space to be freed: {total_size:.1f} MB[/bold red]")
    console.print()

    # ── Ask for confirmation ───────────────────────────────────────────────────
    confirmed = Confirm.ask(
        "  [bold yellow]Delete all the above? (y/n)[/bold yellow]",
        default=True
    )

    if not confirmed:
        console.print()
        console.print("  [yellow]Cache cleanup skipped. Proceeding with download.[/yellow]")
        console.print()
        return

    console.print()

    # ── Delete HF cache folders ───────────────────────────────────────────────
    for name, info in found.items():
        try:
            shutil.rmtree(info["path"])
            console.print(f"  [green]Deleted cache: {name}  ({info['size_mb']:.1f} MB freed)")
        except Exception as e:
            console.print(f"  [red]Failed to delete {name}: {e}")

    # ── Delete old output TXT files ───────────────────────────────────────
    for item in old_txts:
        try:
            os.remove(item["path"])
            console.print(f"  [green]Deleted output: {item['name']}  ({item['size_mb']:.1f} MB freed)")
        except Exception as e:
            console.print(f"  [red]Failed to delete {item['name']}: {e}")

    console.print()
    console.print(f"  [bold green]Cache cleared. {total_size:.1f} MB freed.[/bold green]")
    console.print()

# ═══════════════════════════════════════════════════════════════════════════════
# CORE — download, clean, save one dataset
# ═══════════════════════════════════════════════════════════════════════════════

def process_dataset(name: str, meta: dict, index: int, total_datasets: int) -> dict:
    """Load, clean, filter and write one dataset. Returns stats dict."""

    print_dataset_header(name, meta)

    tracker = DownloadTracker(name, meta["hf_id"], index, total_datasets)
    dashboard = DownloadDashboard(tracker)

    with Live(dashboard, refresh_per_second=2, console=console, transient=False):
        tracker.start()
        if meta["hf_config"]:
            ds = load_dataset(
                meta["hf_id"], meta["hf_config"], split=meta["split"], cache_dir=CACHE_DIR
            )
        else:
            ds = load_dataset(
                meta["hf_id"], split=meta["split"], cache_dir=CACHE_DIR
            )
        raw_count = len(ds)
        tracker.stop()

    console.print()
    console.print(f"[bold green]Download complete:[/bold green] {name} ({format_bytes(tracker.downloaded_mb)})")
    console.print()

    console.print(f"[bold]{name} — Normalizing text column...[/bold]")
    ds = ds.select_columns(["text"])
    console.print("[green]Text column normalized[/green]")
    console.print()

    console.print(f"[bold]{name} — Shuffling dataset (seed={SEED}) ...[/bold]")
    ds = ds.shuffle(seed=SEED)
    console.print("[green]Shuffle complete[/green]")
    console.print()

    console.print(f"[bold]{name} — Cleaning text ...[/bold]")
    ds = ds.map(clean_batch, batched=True, batch_size=1000)
    console.print("[green]Text cleaning done[/green]")
    console.print()

    console.print(f"[bold]{name} — Filtering rows shorter than {MIN_CHARS} chars ...[/bold]")
    ds = ds.filter(lambda x: len(x["text"]) >= MIN_CHARS)
    console.print(f"[green]Filter done  -> {len(ds):,} rows kept[/green]")
    console.print()

    console.print(f"[bold]Writing {os.path.basename(meta['output'])} ...[/bold]")
    rows_written = 0
    with open(meta["output"], "w", encoding="utf-8") as f:
        for i in range(0, len(ds), CHUNK):
            chunk = ds.select(range(i, min(i + CHUNK, len(ds))))
            for row in chunk:
                line = row["text"].strip()
                if line:
                    f.write(line + "\n")
                    rows_written += 1
    console.print(f"[green]Saved -> {rows_written:,} lines  ->  {os.path.basename(meta['output'])}[/green]")
    console.print()

    return {
        "raw"         : raw_count,
        "written"     : rows_written,
        "output"      : meta["output"],
        "download_mb" : tracker.downloaded_mb,
    }

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    t_start = time.time()
    print_banner()

    # ── Step 0: Clean previous cache ──────────────────────────────────────────
    clean_cache()

    # ── Steps 1-3: Download, clean, save each dataset ─────────────────────────
    results = {}
    total_datasets = len(DATASETS)
    for index, (name, meta) in enumerate(DATASETS.items(), start=1):
        results[name] = process_dataset(name, meta, index, total_datasets)

    # ── Final summary ─────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    print_summary_table(results)
    print_done(results, elapsed)
    print_download_summary(results, elapsed)

    # ── Sample preview from each file ─────────────────────────────────────────
    console.print()
    console.rule("[dim]Sample Preview — 1 line from each file[/dim]")
    for name, meta in DATASETS.items():
        with open(meta["output"], "r", encoding="utf-8") as f:
            first_line = f.readline().strip()[:100]
        console.print(
            f"  [bold {meta['color']}]{name:<14}[/bold {meta['color']}]"
            f"  {first_line}[dim]...[/dim]"
        )
    console.print()


if __name__ == "__main__":
    main()