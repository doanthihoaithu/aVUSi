"""
Regenerate every figure and table of the manuscript into reproduce_results/combined_figures/.

    python reproduce_results/make_all.py              # run all scripts
    python reproduce_results/make_all.py --only fig3 tables

Scripts run with SOURCE_DATE_EPOCH=0, so matplotlib writes PDFs without a changing creation date
and a re-run produces byte-identical files. Each output is also copied into the manuscript project
(aVUSi_overleaf/) by manuscript_sync.py; check_manuscript.py then confirms the manuscript uses them.
"""
import argparse
import os
import subprocess
import sys
import time

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(CURRENT_DIR)

# key -> (script, what it produces)
SCRIPTS = {
    'fig1ab': ('plot_motivating_example.py', 'Fig. 1 (a)+(b): MTS and S/I sequences of DAE, RBF, TranAD'),
    'fig2': ('plot_figures_for_avusi_pipeline.py', 'Fig. 2: plot inside the aVUSi pipeline diagram'),
    'fig3': ('plot_dcm_heatmap.py', 'Fig. 3: DCM heatmaps and NDCG@2'),
    'fig4': ('plot_synthetic_scenarios.py', 'Fig. 4 and Table 3: synthetic scenarios'),
    'paper': ('plot_figures_for_the_paper.py', 'Fig. 1 (c), Fig. 5-9 and supplementary figures'),
    'tables': ('make_dataset_summary_table.py', 'Table 2: dataset summary'),
    'table_a1': ('make_synthetic_parameters_table.py', 'Appendix table: synthetic generation parameters'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--only', nargs='+', choices=SCRIPTS, help='run only these scripts')
    args = parser.parse_args()

    env = {**os.environ, 'SOURCE_DATE_EPOCH': '0', 'MPLBACKEND': 'Agg'}
    failed = []
    for key in args.only or SCRIPTS:
        script, description = SCRIPTS[key]
        print(f'\n=== {key}: {description} ({script})', flush=True)
        start = time.time()
        result = subprocess.run([sys.executable, os.path.join(CURRENT_DIR, script)], cwd=REPO_DIR, env=env)
        status = 'ok' if result.returncode == 0 else f'FAILED (exit {result.returncode})'
        print(f'=== {key}: {status} in {time.time() - start:.0f}s', flush=True)
        if result.returncode != 0:
            failed.append(key)

    if failed:
        print(f'\nFailed: {", ".join(failed)}')
        sys.exit(1)
    print('\nAll outputs written to reproduce_results/combined_figures/')


if __name__ == '__main__':
    main()
