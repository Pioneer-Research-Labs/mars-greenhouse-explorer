"""
Build the static site for GitHub Pages (TASK.md Phase 4; notes/DECISIONS.md W24) into app/site/.

The mockup page (app/mockup/index.html) is written for the artifact host, which adds the
document skeleton; GitHub Pages serves files as they are, so this script wraps it in a
full HTML document and copies the data and photos beside it. Run after build_data.py.

Usage: python build_site.py [out dir]   (default app/site; export_repo.py uses repo/docs)
"""
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC, SITE = HERE / 'mockup', HERE / 'site'
FILES = ['data.json', 'slab_0.9.txt', 'slab_0.1.txt', 'panels.txt',
         'favicon.svg', 'favicon-32.png', 'apple-touch-icon.png']   # icons: make_favicon.py
TITLE = 'Mars Greenhouse Explorer'
DESCRIPTION = ('How much light a greenhouse cover lets through against how well it holds heat, '
               'and how long a brine pond under it on Mars stays liquid. Pioneer Labs.')


def main(out=None):
    OUT = Path(out) if out else SITE
    page = (SRC / 'index.html').read_text()
    head, body = page.split('<main>', 1)
    head = '\n'.join(l for l in head.splitlines()
                     if not l.startswith('<title>') and 'claude:' not in l)
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{TITLE}</title>
<meta name="description" content="{DESCRIPTION}">
{head.strip()}
</head>
<body>
<main>{body.rstrip()}
</body>
</html>
"""
    if OUT.exists():                                 # clear the old build, keep the git repo
        for q in OUT.iterdir():
            if q.name != '.git':
                shutil.rmtree(q) if q.is_dir() else q.unlink()
    (OUT / 'img').mkdir(parents=True, exist_ok=True)
    (OUT / 'index.html').write_text(html)
    for f in FILES:
        shutil.copy2(SRC / f, OUT / f)
    for f in sorted((SRC / 'img').glob('bin*.jpg')):
        shutil.copy2(f, OUT / 'img' / f.name)
    (OUT / '.nojekyll').write_text('')
    (OUT / 'README.md').write_text(f"""# {TITLE}

Interactive figure for the Pioneer Labs post on warming Mars with biology. Pick a
greenhouse cover, or click the map, to see the temperature of a brine pond under it at
40°N over four Mars years and how much of the year it has liquid water.

Static site built by `app/build_site.py`; see the repository README for the model and
how to rebuild. Photos are from Wikimedia Commons, credited on the page.
""")
    files = [p for p in OUT.rglob('*') if p.is_file() and '.git' not in p.relative_to(OUT).parts]
    print(f'site written to {OUT}: {len(files)} files, {sum(p.stat().st_size for p in files)/1e6:.1f} MB')


if __name__ == '__main__':
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)
