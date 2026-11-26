"""macOS-style frosted-glass header + project cards for the GitHub profile README.

usage: python3 glass.py SRC_DIR OUT_DIR
SRC_DIR needs hero-dark.webp, hero-light.webp, fork.gif, cave_demo.gif, kolmogorov.webp, wakes.png
"""
import sys, os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageSequence

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
SF = "/System/Library/Fonts/SFNS.ttf"
EMOJI = "/System/Library/Fonts/Apple Color Emoji.ttc"


def wallpaper(w, h, mode="dark", seed=3):
    """soft macOS-ish gradient: a few big coloured blobs."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    if mode == "dark":
        base = np.array([14, 16, 32], np.float32)
        cols = [(88, 60, 210), (210, 70, 150), (40, 120, 230), (240, 140, 70), (120, 40, 170)]
    else:
        base = np.array([238, 238, 250], np.float32)
        cols = [(170, 150, 255), (255, 170, 210), (140, 200, 255), (255, 205, 150), (200, 160, 250)]
    img = np.tile(base, (h, w, 1))
    for i, c in enumerate(cols):
        cx, cy = rng.uniform(0, w), rng.uniform(-0.2 * h, 1.2 * h)
        s = rng.uniform(0.35, 0.6) * max(w, h)
        g = np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s)))[..., None]
        img = img * (1 - 0.75 * g) + np.array(c, np.float32) * 0.75 * g
    return img


def rounded_mask(w, h, r, scale=4):
    m = Image.new("L", (w * scale, h * scale), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, w * scale - 1, h * scale - 1], r * scale, fill=255)
    return m.resize((w, h), Image.LANCZOS)


def glass(bg, box, r=22, tint=(255, 255, 255), alpha=0.16, blur=18, shadow=True):
    """paint a frosted-glass panel onto bg (RGB PIL image) inside box=(x0,y0,x1,y1)."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    out = bg.copy()
    if shadow:
        sh = Image.new("L", bg.size, 0)
        ImageDraw.Draw(sh).rounded_rectangle([x0, y0 + 8, x1, y1 + 8], r, fill=90)
        sh = sh.filter(ImageFilter.GaussianBlur(16))
        out = Image.composite(Image.new("RGB", bg.size, (0, 0, 0)), out, sh)
    pad = blur * 2
    crop = bg.crop((x0 - pad, y0 - pad, x1 + pad, y1 + pad)).filter(ImageFilter.GaussianBlur(blur))
    crop = crop.crop((pad, pad, pad + w, pad + h))
    a = np.asarray(crop, np.float32)
    a = a * (1 - alpha) + np.array(tint, np.float32) * alpha
    # soft top highlight
    hl = np.linspace(0.10, 0.0, h, dtype=np.float32)[:, None, None]
    a = a * (1 - hl) + 255 * hl
    panel = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    mask = rounded_mask(w, h, r)
    out.paste(panel, (x0, y0), mask)
    # hairline border
    bl = Image.new("RGBA", out.size, (0, 0, 0, 0))
    ImageDraw.Draw(bl).rounded_rectangle([x0, y0, x1 - 1, y1 - 1], r, outline=(255, 255, 255, 90), width=1)
    out = Image.alpha_composite(out.convert("RGBA"), bl).convert("RGB")
    return out


def frames(path):
    im = Image.open(path)
    fs, ds = [], []
    for f in ImageSequence.Iterator(im):
        fs.append(f.convert("RGBA"))
        ds.append(f.info.get("duration", im.info.get("duration", 80)) or 80)
    return fs, ds


def save_anim(fs, ds, path, q=78):
    fs[0].save(path, save_all=True, append_images=fs[1:], duration=ds, loop=0, quality=q, method=6)
    print(path, f"{os.path.getsize(path)/1e6:.2f} MB", len(fs), "frames")


# ---------------- header ----------------
def header(mode):
    fs, ds = frames(f"{SRC}/hero-{mode}.webp")
    W, H = fs[0].size
    wp = wallpaper(W, H, mode)
    bgc = np.array([17, 18, 27] if mode == "dark" else [251, 252, 255], np.float32)
    box = (28, 52, 470, 198)
    title = ImageFont.truetype(SF, 34)
    title.set_variation_by_name("Bold") if hasattr(title, "set_variation_by_name") else None
    sub = ImageFont.truetype(SF, 16)
    try:
        emo = ImageFont.truetype(EMOJI, 32)
    except Exception:
        emo = None
    fg = (255, 255, 255) if mode == "dark" else (24, 24, 40)
    fg2 = (225, 225, 240) if mode == "dark" else (60, 60, 85)
    out = []
    for f in fs:
        a = np.asarray(f.convert("RGB"), np.float32)
        # replace the flat background with the wallpaper, keep the particles
        d = np.abs(a - bgc).sum(-1, keepdims=True) / 120.0
        m = np.clip(d, 0, 1)
        if mode == "dark":
            comp = np.clip(wp * 0.55 + a, 0, 255) * (1 - m) + np.clip(a + wp * 0.25, 0, 255) * m
        else:
            comp = (wp * 0.9 + a * 0.1) * (1 - m) + (a * wp / 255.0) * m
        img = Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8))
        img = glass(img, box, r=24, alpha=0.18 if mode == "dark" else 0.35, blur=14)
        dr = ImageDraw.Draw(img)
        dr.text((box[0] + 26, box[1] + 30), "hey, i'm shyaam", font=title, fill=fg)
        tw = dr.textlength("hey, i'm shyaam", font=title)
        if emo:
            dr.text((box[0] + 34 + tw, box[1] + 30), "👋", font=emo, embedded_color=True)
        dr.text((box[0] + 28, box[1] + 88), "love immersive problems relating to", font=sub, fill=fg2)
        dr.text((box[0] + 28, box[1] + 110), "computational modelling :)", font=sub, fill=fg2)
        out.append(img)
    save_anim(out, ds, f"{OUT}/hero-glass-{mode}.webp", q=80)


# ---------------- project cards ----------------
CARD_W = 600


def card(path, name, seed, static=False):
    if static:
        fs, ds = [Image.open(path).convert("RGBA")], [0]
    else:
        fs, ds = frames(path)
    w0, h0 = fs[0].size
    mw = CARD_W - 2 * 16
    mh = round(h0 * mw / w0)
    bar, pad, margin = 30, 16, 26
    cw, ch = CARD_W, bar + mh + pad
    W, H = cw + 2 * margin, ch + 2 * margin
    wp = Image.fromarray(np.clip(wallpaper(W, H, "dark", seed), 0, 255).astype(np.uint8))
    box = (margin, margin, margin + cw, margin + ch)
    base = glass(wp, box, r=18, alpha=0.14, blur=20)
    dr = ImageDraw.Draw(base)
    for i, c in enumerate([(255, 95, 87), (254, 188, 46), (40, 200, 64)]):
        cx, cy = margin + 18 + i * 20, margin + bar // 2
        dr.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=c)
    f13 = ImageFont.truetype(SF, 13)
    tw = dr.textlength(name, font=f13)
    dr.text((margin + (cw - tw) / 2, margin + 8), name, font=f13, fill=(235, 235, 245))
    mmask = rounded_mask(mw, mh, 10)
    out = []
    for f in fs:
        m = f.resize((mw, mh), Image.LANCZOS)
        img = base.copy()
        bgm = Image.new("RGBA", (mw, mh), (255, 255, 255, 255))
        m = Image.alpha_composite(bgm, m) if m.mode == "RGBA" and np.asarray(m)[..., 3].min() < 255 else m
        img.paste(m.convert("RGB"), (margin + pad, margin + bar), mmask)
        out.append(img)
    if static:
        out[0].save(f"{OUT}/card-{name}.png", optimize=True)
        print(f"{OUT}/card-{name}.png", f"{os.path.getsize(f'{OUT}/card-{name}.png')/1e6:.2f} MB")
    else:
        save_anim(out, ds, f"{OUT}/card-{name}.webp", q=75)


if __name__ == "__main__":
    what = sys.argv[3] if len(sys.argv) > 3 else "all"
    if what in ("all", "header"):
        header("dark"); header("light")
    if what in ("all", "cards"):
        card(f"{SRC}/fork.gif", "go2-fall-risk", 3)
        card(f"{SRC}/cave_demo.gif", "Sybil4Drones", 7)
        card(f"{SRC}/kolmogorov.webp", "reynolds-grid-study", 11)
        card(f"{SRC}/wakes.png", "cfdml", 5, static=True)
