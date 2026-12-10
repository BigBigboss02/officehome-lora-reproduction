"""Render the OfficeHome accuracy summary as a standalone PNG."""

from PIL import Image, ImageDraw, ImageFont


def _font(size):
    for filename in ("segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(filename, size)
        except OSError:
            continue
    return ImageFont.load_default()


def save_accuracy_chart(path, means, labels, *, full):
    """Plot each selected method's mean accuracy on a shared 0–100% scale."""
    bar_left, bar_right = 344, 832
    bar_width = bar_right - bar_left
    first_row, row_height = 91, 52
    axis_y = first_row + (len(means) - 1) * row_height + 23
    ink, muted = "#172335", "#4c5d73"
    image = Image.new("RGB", (960, axis_y + 48), "white")
    draw = ImageDraw.Draw(image)
    title_font, label_font, tick_font = _font(30), _font(20), _font(16)

    title = "OfficeHome mean test accuracy" if full else "OfficeHome accuracy (partial evaluation)"
    draw.text((32, 24), title, fill=ink, font=title_font, anchor="lt")
    for percent in range(0, 101, 25):
        x = bar_left + round(bar_width * percent / 100)
        draw.line((x, first_row - 23, x, axis_y), fill="#dce3ec")
        draw.text((x, axis_y + 12), f"{percent}%", fill=muted, font=tick_font, anchor="mt")

    for index, (method, accuracy) in enumerate(means.items()):
        y = first_row + index * row_height
        draw.text((32, y), labels[method], fill=ink, font=label_font, anchor="lm")
        draw.rectangle((bar_left, y - 11, bar_right, y + 11), fill="#eef2f7")
        width = round(bar_width * accuracy / 100)
        if width:
            draw.rectangle((bar_left, y - 11, bar_left + width, y + 11), fill="#2463b1")
        draw.text((928, y), f"{accuracy:.2f}%", fill=ink, font=label_font, anchor="rm")

    image.save(path, format="PNG")
