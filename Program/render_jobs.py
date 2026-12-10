"""
Batch image renderer for Pokédex jobs.json using the Google GenAI Python SDK.

Requires:
    pip install -r requirements.txt
    set GEMINI_API_KEY=your_api_key   (PowerShell: $env:GEMINI_API_KEY="your_api_key")

Usage:
    python render_jobs.py
    python render_jobs.py --limit 10
    python render_jobs.py --only 0007 0008 0009
    python render_jobs.py --model imagen-4.0-generate-001
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from io import BytesIO
from pathlib import Path

from google import genai
from google.genai import errors, types
from PIL import Image


DEFAULT_MODEL = "gemini-2.5-flash-image"
DEFAULT_ASPECT_RATIO = "16:9"


def save_as_jpeg(raw_bytes: bytes, dest: Path, quality: int = 92) -> None:
    """Convert raw image bytes to RGB JPEG and write to dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        rgb.save(dest, format="JPEG", quality=quality, optimize=True)


def generate_image_bytes(
    client: genai.Client,
    model: str,
    prompt: str,
    aspect_ratio: str,
) -> bytes:
    """Call either Imagen (generate_images) or Gemini image model (generate_content)."""
    if model.startswith("imagen-"):
        response = client.models.generate_images(
            model=model,
            prompt=prompt,
            config=types.GenerateImagesConfig(
                number_of_images=1,
                aspect_ratio=aspect_ratio,
                output_mime_type="image/jpeg",
            ),
        )
        if not response.generated_images:
            raise RuntimeError("No image returned by Imagen model.")
        img_obj = response.generated_images[0].image
        if img_obj is None or not getattr(img_obj, "image_bytes", None):
            raise RuntimeError("Imagen response did not contain image bytes.")
        return img_obj.image_bytes

    # Gemini multimodal image model (e.g., gemini-2.5-flash-image)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=types.ImageConfig(aspect_ratio=aspect_ratio),
        ),
    )

    candidates = response.candidates or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                return inline.data

    raise RuntimeError("No image data found in Gemini response.")


def process_job(
    client: genai.Client,
    job: dict,
    manifest_dir: Path,
    model: str,
    aspect_ratio: str,
    overwrite: bool,
    max_retries: int,
) -> str:
    job_id = str(job["id"])
    name = job.get("name", job_id)
    prompt = job["prompt"]
    output_path = (manifest_dir / job["output_path"]).resolve()

    if output_path.exists() and not overwrite:
        print(f"[SKIP] {job_id} ({name}) -> already exists: {output_path.name}")
        return "skipped"

    for attempt in range(1, max_retries + 1):
        try:
            print(f"[GEN ] {job_id} ({name}) [attempt {attempt}/{max_retries}]...")
            raw_bytes = generate_image_bytes(client, model, prompt, aspect_ratio)
            save_as_jpeg(raw_bytes, output_path)
            print(f"[DONE] {job_id} ({name}) -> {output_path}")
            return "done"
        except errors.APIError as exc:
            status = getattr(exc, "code", None)
            is_retryable = status in (429, 500, 503, 504)
            if is_retryable and attempt < max_retries:
                backoff = min(60, 5 * (2 ** (attempt - 1)))
                print(
                    f"[WARN] {job_id} API error ({status}): {exc.message}. "
                    f"Retrying in {backoff}s..."
                )
                time.sleep(backoff)
                continue
            print(f"[FAIL] {job_id} ({name}) API error ({status}): {exc.message}")
            return "failed"
        except Exception as exc:
            if attempt < max_retries:
                backoff = 3 * attempt
                print(f"[WARN] {job_id} error: {exc}. Retrying in {backoff}s...")
                time.sleep(backoff)
                continue
            print(f"[FAIL] {job_id} ({name}) error: {exc}")
            return "failed"

    return "failed"


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_manifest = script_dir.parent / "Job" / "jobs.json"

    parser = argparse.ArgumentParser(
        description="Render Pokédex images from jobs.json using the Gemini API."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=default_manifest,
        help=f"Path to jobs.json (default: {default_manifest})",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Gemini or Imagen model ID (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--aspect-ratio",
        type=str,
        default=DEFAULT_ASPECT_RATIO,
        help=f"Image aspect ratio (default: {DEFAULT_ASPECT_RATIO})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum number of new jobs to render in this run (0 = unlimited).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Optional list of specific job IDs to process (e.g., --only 0007 0008).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Seconds to pause between API requests (default: 2.0).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Retry attempts per job on transient 429/5xx errors (default: 3).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-render images even if output_path already exists.",
    )
    return parser.parse_args()


def get_api_key() -> str:
    """Read GEMINI_API_KEY from process env, falling back to Windows User/Machine registry."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    if sys.platform == "win32":
        import winreg

        for root, subkey in (
            (winreg.HKEY_CURRENT_USER, r"Environment"),
            (
                winreg.HKEY_LOCAL_MACHINE,
                r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
            ),
        ):
            try:
                with winreg.OpenKey(root, subkey) as reg_key:
                    val, _ = winreg.QueryValueEx(reg_key, "GEMINI_API_KEY")
                    if isinstance(val, str) and val.strip():
                        return val.strip()
            except OSError:
                continue
    return ""


def main() -> int:
    api_key = get_api_key()
    if not api_key:
        print(
            "ERROR: GEMINI_API_KEY environment variable is not set.\n"
            "Set it in PowerShell with:\n"
            '  $env:GEMINI_API_KEY = "your-api-key-here"',
            file=sys.stderr,
        )
        return 1

    args = parse_args()
    manifest_path = args.manifest.resolve()
    if not manifest_path.exists():
        print(f"ERROR: Manifest file not found: {manifest_path}", file=sys.stderr)
        return 1

    with manifest_path.open("r", encoding="utf-8") as f:
        jobs = json.load(f)

    if args.only:
        only_set = {item.zfill(4) if item.isdigit() else item for item in args.only}
        jobs = [j for j in jobs if str(j["id"]) in only_set]

    client = genai.Client(api_key=api_key)
    manifest_dir = manifest_path.parent

    counts = {"done": 0, "skipped": 0, "failed": 0}
    rendered_this_run = 0

    print(
        f"Loaded {len(jobs)} job(s) from {manifest_path} "
        f"| model={args.model} | aspect_ratio={args.aspect_ratio}"
    )

    for idx, job in enumerate(jobs):
        if args.limit > 0 and rendered_this_run >= args.limit:
            print(f"Reached --limit {args.limit}. Stopping cleanly.")
            break

        status = process_job(
            client=client,
            job=job,
            manifest_dir=manifest_dir,
            model=args.model,
            aspect_ratio=args.aspect_ratio,
            overwrite=args.overwrite,
            max_retries=args.max_retries,
        )
        counts[status] += 1

        if status in ("done", "failed"):
            rendered_this_run += 1
            if args.delay > 0 and idx < len(jobs) - 1:
                time.sleep(args.delay)

    print(
        f"\nSummary: done={counts['done']}, "
        f"skipped={counts['skipped']}, failed={counts['failed']}"
    )
    return 0 if counts["failed"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
