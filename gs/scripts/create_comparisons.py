from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "visual_comparisons"
DEST.mkdir(exist_ok=True)

for scene in ["garden", "bicycle", "kitchen", "room"]:
    source = (
        ROOT / "outputs" / f"{scene}_30000_final"
        / "test" / "ours_30000"
    )

    files = sorted((source / "renders").glob("*.png"))

    indices = [0, len(files) // 2, len(files) - 1]

    width, height = 640, 440
    margin = 20
    header = 70
    row_height = height + 40

    canvas = Image.new(
        "RGB",
        (2 * width + 3 * margin, header + 3 * row_height),
        "white"
    )

    draw = ImageDraw.Draw(canvas)

    draw.text(
        (margin, 10),
        f"{scene.upper()} - Original 3DGS (30,000 iterations)",
        fill="black"
    )

    draw.text((margin, 40), "Ground Truth", fill="black")
    draw.text(
        (width + 2 * margin, 40),
        "3DGS Reconstruction",
        fill="black"
    )

    for row, idx in enumerate(indices):
        name = files[idx].name
        y = header + row * row_height

        for col, folder in enumerate(["gt", "renders"]):
            img = Image.open(source / folder / name).convert("RGB")
            img = ImageOps.contain(img, (width, height))

            x = margin + col * (width + margin)

            canvas.paste(
                img,
                (x + (width - img.width) // 2,
                 y + (height - img.height) // 2)
            )

        draw.text(
            (margin, y + height + 8),
            f"Held-out test image: {name}",
            fill="black"
        )

    output = DEST / f"{scene}_comparison.png"
    canvas.save(output)
    print(f"Saved {output}")
