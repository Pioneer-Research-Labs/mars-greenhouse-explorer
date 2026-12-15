"""
Favicon for the explorer (notes/DECISIONS.md W25): a small greenhouse in the style of
reference/Greenhouse.jpg (dark outline, orange roof, green glass, one plant), drawn here
as original shapes so it stays legible at 16-32 px and carries no third-party licence.

Writes app/mockup/favicon.svg, favicon-32.png and apple-touch-icon.png (180 px).
Usage: python make_favicon.py
"""
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent / 'mockup'
INK, ROOF, BEAM, GLASS, LEAF, SOIL = '#26343b', '#e0703a', '#f2b562', '#b5dcb0', '#3f8f3e', '#c4532f'
# shapes on a 64 x 64 box: (kind, points or box, fill)
SHAPES = [
    ('poly', [(8, 28), (32, 8), (56, 28)], ROOF),                       # roof
    ('poly', [(20, 28), (32, 18), (44, 28)], '#f6d2b8'),                # lighter inner gable
    ('rect', (8, 28, 56, 34), BEAM),                                    # beam
    ('rect', (8, 34, 56, 58), GLASS),                                   # glass
    ('rect', (8, 53, 56, 58), SOIL),                                    # soil bed
    ('poly', [(32, 36), (36, 41), (32, 46), (28, 41)], LEAF),           # top leaf
    ('poly', [(31, 48), (27, 43), (22, 46), (26, 50)], LEAF),           # left leaf
    ('poly', [(33, 48), (37, 43), (42, 46), (38, 50)], LEAF),           # right leaf
]
LINES = [  # (points, width): stem, mullions, outline, ground line
    ([(32, 45), (32, 56)], 3), ([(20, 34), (20, 58)], 3), ([(44, 34), (44, 58)], 3),
    ([(8, 34), (56, 34)], 3), ([(8, 58), (8, 28), (32, 8), (56, 28), (56, 58)], 4),
    ([(4, 59), (60, 59)], 4),
]


def svg():
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">']
    for kind, pts, fill in SHAPES:
        if kind == 'rect':
            x0, y0, x1, y1 = pts
            parts.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="{fill}"/>')
        else:
            parts.append(f'<polygon points="{" ".join(f"{x},{y}" for x, y in pts)}" fill="{fill}"/>')
    for pts, w in LINES:
        parts.append(f'<polyline points="{" ".join(f"{x},{y}" for x, y in pts)}" fill="none" stroke="{INK}" '
                     f'stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round"/>')
    parts.append('</svg>')
    return '\n'.join(parts) + '\n'


def png(size):
    k = 16                                                  # draw large, then shrink for smooth edges
    im = Image.new('RGBA', (64 * k, 64 * k), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for kind, pts, fill in SHAPES:
        if kind == 'rect':
            d.rectangle([c * k for c in pts], fill=fill)
        else:
            d.polygon([(x * k, y * k) for x, y in pts], fill=fill)
    for pts, w in LINES:
        P = [(x * k, y * k) for x, y in pts]
        d.line(P, fill=INK, width=w * k, joint='curve')
        for x, y in (P[0], P[-1]):                          # round caps
            r = w * k / 2
            d.ellipse([x - r, y - r, x + r, y + r], fill=INK)
    return im.resize((size, size), Image.LANCZOS)


def main():
    (OUT / 'favicon.svg').write_text(svg())
    png(32).save(OUT / 'favicon-32.png')
    bg = Image.new('RGBA', (180, 180), '#fbfaf7')           # iOS home screen: opaque, with a margin
    bg.alpha_composite(png(150), (15, 15))
    bg.convert('RGB').save(OUT / 'apple-touch-icon.png')
    print('wrote favicon.svg, favicon-32.png, apple-touch-icon.png to', OUT)


if __name__ == '__main__':
    main()
