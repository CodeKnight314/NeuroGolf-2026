"""Render ARC grids to PNG data-URLs for the --vision path. Only imported when
vision is enabled, so PIL is an optional dependency.

The agent's text already lists the raw grids; images are an ADDITIONAL channel
that makes spatial structure (symmetry, repetition, object position, fill
regions) far easier for a multimodal model to read. The model must be
vision-capable for OpenRouter to forward the images.
"""
from __future__ import annotations

import base64
import io

# Standard ARC-AGI 10-color palette (color index -> RGB).
PALETTE = [
    (0, 0, 0),        # 0 black
    (0, 116, 217),    # 1 blue
    (255, 65, 54),    # 2 red
    (46, 204, 64),    # 3 green
    (255, 220, 0),    # 4 yellow
    (170, 170, 170),  # 5 gray
    (240, 18, 190),   # 6 magenta
    (255, 133, 27),   # 7 orange
    (127, 219, 255),  # 8 sky
    (135, 12, 37),    # 9 maroon
]
_GRID_LINE = (60, 60, 60)
_BG = (255, 255, 255)


def _grid_to_img(grid, cell=14):
    from PIL import Image, ImageDraw
    h = len(grid)
    w = len(grid[0]) if h else 0
    img = Image.new("RGB", (w * cell + 1, h * cell + 1), _BG)
    d = ImageDraw.Draw(img)
    for r in range(h):
        for c in range(w):
            v = grid[r][c]
            color = PALETTE[v] if 0 <= v < len(PALETTE) else (128, 128, 128)
            x0, y0 = c * cell, r * cell
            d.rectangle([x0, y0, x0 + cell, y0 + cell], fill=color, outline=_GRID_LINE)
    return img


def _pair_img(inp, out, cell=14, gap=24):
    """Input grid, an arrow gap, then output grid — side by side."""
    from PIL import Image, ImageDraw
    a, b = _grid_to_img(inp, cell), _grid_to_img(out, cell)
    H = max(a.height, b.height)
    canvas = Image.new("RGB", (a.width + gap + b.width, H), _BG)
    canvas.paste(a, (0, (H - a.height) // 2))
    canvas.paste(b, (a.width + gap, (H - b.height) // 2))
    d = ImageDraw.Draw(canvas)
    ay = H // 2
    d.line([a.width + 4, ay, a.width + gap - 4, ay], fill=(0, 0, 0), width=2)
    d.polygon([(a.width + gap - 4, ay), (a.width + gap - 10, ay - 4),
               (a.width + gap - 10, ay + 4)], fill=(0, 0, 0))
    return canvas


def _data_url(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def example_image_parts(examples, save_dir=None, prefix="ex"):
    """Render a list of {input,output} examples to image content-parts
    (input->output pairs). Optionally save PNGs for offline inspection.
    Returns [] if PIL is unavailable so the run degrades to text-only."""
    try:
        from PIL import Image  # noqa: F401
    except Exception:  # noqa: BLE001
        return []
    parts = []
    for i, ex in enumerate(examples):
        try:
            img = _pair_img(ex["input"], ex["output"])
        except Exception:  # noqa: BLE001
            continue
        if save_dir is not None:
            try:
                save_dir.mkdir(parents=True, exist_ok=True)
                img.save(save_dir / f"{prefix}{i}.png")
            except Exception:  # noqa: BLE001
                pass
        parts.append({"type": "image_url", "image_url": {"url": _data_url(img)}})
    return parts


def pick_examples(task, n):
    """Assemble n examples for first-look rendering: all train first, then top up
    with evenly-spaced arc-gen samples (so the model sees the rule's range, not
    just the handful of train cases)."""
    train = list(task.get("train", []))
    picked = train[:n]
    if len(picked) < n:
        gen = task.get("arc-gen", []) or task.get("test", [])
        need = n - len(picked)
        if gen:
            step = max(1, len(gen) // need)
            picked += [gen[min(i * step, len(gen) - 1)] for i in range(need)]
    return picked
