"""Run trusted project notebooks in individual IPython processes without sockets."""

from pathlib import Path
import subprocess, sys
from IPython.core.interactiveshell import InteractiveShell
import nbformat


def run(file):
    n = nbformat.read(file, 4)
    nbformat.validate(n)
    shell = InteractiveShell.instance()
    shell.display_pub.publish = lambda *args, **kwargs: None
    shell.displayhook.write_format_data = lambda *args, **kwargs: None
    count = 0
    for cell in n.cells:
        if cell.cell_type != "code":
            continue
        shell.run_cell(cell.source, store_history=False).raise_error()
        count += 1
    print(file.name, count, "cells passed", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(Path(sys.argv[1]))
    else:
        for file in sorted(Path("notebooks").glob("*.ipynb")):
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), file.name],
                cwd=file.parent,
                check=True,
            )
