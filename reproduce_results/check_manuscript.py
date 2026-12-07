"""
Compare the figures and tables a manuscript includes with the outputs in combined_figures/.

    python reproduce_results/check_manuscript.py                       # default: aVUSi_overleaf/main_ECML_PKDD.tex
    python reproduce_results/check_manuscript.py path/to/main.tex --sync

For every uncommented \\includegraphics and \\input{tables/...}, the included file is compared byte
by byte with the file of the same name in combined_figures/:
    SAME           identical
    DIFF           both exist but differ (with --sync the generated file is copied over)
    NOT GENERATED  no script output with that name (draw.io composites, literature tables, ...)
    MISSING        the manuscript refers to a file that does not exist
Exit status is 1 if any file is DIFF (without --sync) or MISSING.
"""
import argparse
import filecmp
import os
import re
import shutil
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(CURRENT_DIR)
GENERATED_DIR = os.path.join(CURRENT_DIR, 'combined_figures')
DEFAULT_MANUSCRIPT = os.path.join(REPO_DIR, 'aVUSi_overleaf', 'main_ECML_PKDD.tex')

INCLUDE_RE = re.compile(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}|\\input\{(tables/[^}]+)\}')


def included_files(tex_path):
    files = []
    with open(tex_path) as f:
        for line in f:
            line = re.split(r'(?<!\\)%', line, maxsplit=1)[0]  # drop comments
            for graphic, table in INCLUDE_RE.findall(line):
                path = graphic or table
                if table and not path.endswith('.tex'):
                    path += '.tex'
                files.append(path)
    return list(dict.fromkeys(files))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('manuscript', nargs='?', default=DEFAULT_MANUSCRIPT)
    parser.add_argument('--sync', action='store_true', help='copy generated files over differing manuscript files')
    parser.add_argument('--root', help='directory include paths are relative to (default: the project root, '
                                       'i.e. the parent of icde_format/ etc., as on Overleaf)')
    args = parser.parse_args()

    root = args.root or os.path.dirname(os.path.abspath(args.manuscript))
    if not args.root and os.path.basename(root).endswith('_format'):
        root = os.path.dirname(root)  # e.g. icde_format/main_icde.tex is compiled from the project root
    counts, problems = {}, False
    for rel in included_files(args.manuscript):
        target = os.path.join(root, rel)
        generated = os.path.join(GENERATED_DIR, os.path.basename(rel))
        if not os.path.exists(target):
            status, problems = 'MISSING', True
        elif not os.path.exists(generated):
            status = 'NOT GENERATED'
        elif filecmp.cmp(target, generated, shallow=False):
            status = 'SAME'
        elif args.sync:
            shutil.copyfile(generated, target)
            status = 'SYNCED'
        else:
            status, problems = 'DIFF', True
        counts[status] = counts.get(status, 0) + 1
        print(f'{status:14s} {rel}')

    print('\n' + ', '.join(f'{n} {s}' for s, n in counts.items()))
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
