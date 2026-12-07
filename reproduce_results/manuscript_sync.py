"""
Mirror every exported figure/table into the manuscript (Overleaf) project.

Each file written to reproduce_results/combined_figures/ is also copied into the manuscript project:
  - to the exact path a manuscript includes it from (\\includegraphics / \\input{tables/...}), found by
    scanning the top-level .tex files and icde_format/*.tex of the manuscript project (paths are
    relative to the project root, as Overleaf compiles from there);
  - otherwise to figures/<name> (images) or tables/<name> (.tex), so new outputs are ready to include.

Importing this module hooks matplotlib's Figure.savefig, so every saved figure is mirrored
automatically; scripts that write .tex tables call mirror(path) themselves.

The manuscript project defaults to <repo>/aVUSi_overleaf; set AVUSI_MANUSCRIPT_DIR to use another
location, or AVUSI_MANUSCRIPT_DIR="" to disable mirroring. If the directory does not exist (e.g. a
fresh clone without the Overleaf sub-project), mirroring is skipped.
"""
import glob
import os
import shutil

import matplotlib.figure

from check_manuscript import included_files

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(CURRENT_DIR)
GENERATED_DIR = os.path.join(CURRENT_DIR, 'combined_figures')
MANUSCRIPT_DIR = os.environ.get('AVUSI_MANUSCRIPT_DIR', os.path.join(REPO_DIR, 'aVUSi_overleaf'))
MANUSCRIPT_FILES = ['*.tex', 'icde_format/*.tex']

_include_index = None


def _index():
    """basename -> set of paths (relative to the manuscript project) the manuscripts include it from."""
    global _include_index
    if _include_index is None:
        _include_index = {}
        for pattern in MANUSCRIPT_FILES:
            for tex in glob.glob(os.path.join(MANUSCRIPT_DIR, pattern)):
                # Overleaf compiles every document from the project root, so include paths are
                # relative to the root even for icde_format/main_icde.tex
                for rel in included_files(tex):
                    _include_index.setdefault(os.path.basename(rel), set()).add(os.path.normpath(rel))
    return _include_index


def mirror(path):
    """Copy a generated file into the manuscript project; returns the destination paths."""
    path = os.path.abspath(str(path))
    if not MANUSCRIPT_DIR or not os.path.isdir(MANUSCRIPT_DIR):
        return []
    if os.path.dirname(path) != GENERATED_DIR or not os.path.isfile(path):
        return []  # only outputs of the reproduce_results scripts
    name = os.path.basename(path)
    default = os.path.join('tables' if name.endswith('.tex') else 'figures', name)
    destinations = []
    for rel in sorted(_index().get(name, {default})):
        dest = os.path.join(MANUSCRIPT_DIR, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copyfile(path, dest)
        destinations.append(dest)
        print(f'  -> {os.path.relpath(dest, REPO_DIR)}')
    return destinations


_original_savefig = matplotlib.figure.Figure.savefig


def _savefig_and_mirror(self, fname, *args, **kwargs):
    result = _original_savefig(self, fname, *args, **kwargs)
    if isinstance(fname, (str, os.PathLike)):
        mirror(fname)
    return result


if matplotlib.figure.Figure.savefig is not _savefig_and_mirror:
    matplotlib.figure.Figure.savefig = _savefig_and_mirror
