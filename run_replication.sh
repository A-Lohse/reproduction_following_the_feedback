#!/usr/bin/env bash
# Reproduce the statistical analysis and record the execution log.
# Run from the replication package root with Python and R available.
set -euo pipefail

usage() {
    echo 'Usage: bash run_replication.sh [--overwrite]'
    echo '  --overwrite  Delete reproduced/ and replication.log before starting a fresh run.'
    echo '  -h, --help   Show this help and exit.'
    echo 'Set BOOTSTRAP_WORKERS to a positive integer (default 16).'
}

overwrite=0
if (( $# > 1 )); then
    usage >&2
    exit 2
fi
case "${1-}" in
    '') if (( $# )); then usage >&2; exit 2; fi ;;
    --overwrite) overwrite=1 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ -L reproduced || -L replication.log ||
      ( -e reproduced && ! -d reproduced ) ||
      ( -e replication.log && ! -f replication.log ) ]]; then
    echo 'Expected a real directory at reproduced/ and a regular file at replication.log.' >&2
    exit 1
fi
if (( ! overwrite )) && [[ -e reproduced || -e replication.log ]]; then
    echo 'Existing reproduced/ or replication.log found. Move them or rerun with --overwrite.' >&2
    exit 1
fi

for file in 01_prepare_stacked.py 02_fit_stacked_parallel.R \
    03_plot_stacked_effects.py 04_make_stacked_tables.py 05_create_appendix.py \
    data/posts.parquet data/topic_prediction.csv data/stacked_models.csv; do
    if [[ ! -f "$file" ]]; then
        echo "Missing required file: $file" >&2
        exit 1
    fi
done
for dir in models_jop tables_jop plots_jop; do
    if [[ ! -d "$dir" ]]; then
        echo "Missing reference directory: $dir" >&2
        exit 1
    fi
done
command -v python >/dev/null
command -v Rscript >/dev/null

export BOOTSTRAP_WORKERS="${BOOTSTRAP_WORKERS:-16}"
if [[ ! "$BOOTSTRAP_WORKERS" =~ ^[1-9][0-9]*$ ]]; then
    echo 'BOOTSTRAP_WORKERS must be a positive integer.' >&2
    exit 1
fi

if (( overwrite )); then
    rm -rf -- ./reproduced
    rm -f -- ./replication.log
fi

bash -e -o pipefail <<'REPLICATION' 2>&1 |
export PYTHONUNBUFFERED=1
trap 'rc=$?; echo "REPLICATION FAILED at line $LINENO (exit status $rc)"; exit "$rc"' ERR

echo '======================================================'
echo 'REPLICATION LOG'
SECONDS=0
echo 'Feedback-Aligned Issue Attention among Politicians on Social Media'
echo '======================================================'
echo
echo '=== SOFTWARE ENVIRONMENT ==='
uname -sm
python --version
python - <<'PY'
from importlib.metadata import version

for package in ['numpy', 'pandas', 'pyarrow', 'matplotlib']:
    print(f'{package}=={version(package)}')
PY
Rscript -e 'cat(R.version.string, "\n"); for (p in c("data.table", "fixest")) cat(p, as.character(packageVersion(p)), "\n")'

mkdir -p reproduced/{data,models_jop,plots_jop,tables_jop}

set -x

echo '=== 01: ANALYTICAL DATASET CONSTRUCTION ==='
python 01_prepare_stacked.py \
    --posts data/posts.parquet \
    --topics data/topic_prediction.csv \
    --out reproduced/data/stacked_models.csv
cmp data/stacked_models.csv reproduced/data/stacked_models.csv
echo 'PASS: Analytical datasets are identical.'

echo '=== 02: MODEL ESTIMATION AND BOOTSTRAP ==='
Rscript 02_fit_stacked_parallel.R \
    reproduced/data/stacked_models.csv \
    reproduced/models_jop \
    --threads=1 \
    --bootstrap-workers="$BOOTSTRAP_WORKERS" \
    --bootstrap-reps=1000 \
    --bootstrap-seed=20261123

echo '=== 03: MAIN MANUSCRIPT FIGURES ==='
python 03_plot_stacked_effects.py \
    --results reproduced/models_jop \
    --out reproduced/plots_jop

echo '=== 04: MAIN REGRESSION TABLE ==='
python 04_make_stacked_tables.py \
    --models reproduced/models_jop \
    --out reproduced/tables_jop

echo '=== 05: APPENDIX TABLES AND FIGURES ==='
python 05_create_appendix.py \
    --models reproduced/models_jop \
    --data reproduced/data/stacked_models.csv \
    --posts data/posts.parquet \
    --topics data/topic_prediction.csv \
    --out reproduced/tables_jop \
    --figures-out reproduced/plots_jop

set +x
echo
echo '=== VERIFICATION OF REPRODUCED RESULTS ==='

python - <<'PY'
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.image as mpimg

root = Path('reproduced')
errors = []

draws = pd.read_csv(root / 'models_jop/stacked_bootstrap_draws.csv')
counts = draws.groupby('replicate').size()
assert len(draws) == 84000
assert set(counts.index) == set(range(1, 1001))
assert counts.eq(84).all()
assert np.isfinite(draws['estimate']).all()
keys = ['replicate', 'feedback', 'model', 'term', 'comparison',
        'election_period', 'topic_id']
assert not draws.duplicated(keys).any()
print('PASS: All 84,000 bootstrap estimates are present, finite and unique.')
print('PASS: All 1,000 bootstrap replications are complete.')

# Require all publication outputs, not just files found in a directory.
expected = {
    'models_jop': [
        'stacked_average_comparisons.csv', 'stacked_bootstrap_draws.csv',
        'stacked_coefficients.csv', 'stacked_diagnostics.csv',
        'stacked_election_ame_differences.csv',
        'stacked_election_interactions.csv', 'stacked_election_slopes.csv',
        'stacked_standard_deviations.csv',
        'stacked_topic_average_comparisons.csv', 'stacked_topic_effects.csv',
    ],
    'tables_jop': [
        'appendix_alternative_ame_bootstrap.tex', 'appendix_alternative_logit.tex',
        'appendix_ame_pooled_bootstrap.tex', 'appendix_ame_topics_bootstrap.tex',
        'appendix_logit_pooled.tex', 'appendix_logit_topics.tex',
        'Main_tabel.tex', 'sample_construction.tex', 'topic_share.tex',
        'variable_standard_deviations.tex',
    ],
    'plots_jop': [
        'stacked_election_marginal_effects.png',
        'stacked_feedback_alignment_composite.png', 'topic_timeline_stacked.png',
    ],
}

for directory, filenames in expected.items():
    for filename in filenames:
        original = Path(directory) / filename
        reproduced = root / original
        try:
            if directory == 'models_jop':
                a = pd.read_csv(original).drop(columns=['fit_seconds'], errors='ignore')
                b = pd.read_csv(reproduced).drop(columns=['fit_seconds'], errors='ignore')
                if filename == 'stacked_bootstrap_draws.csv':
                    # Match draws by their identifiers rather than file order.
                    a = a.sort_values(keys).reset_index(drop=True)
                    b = b.sort_values(keys).reset_index(drop=True)
                pd.testing.assert_frame_equal(
                    a, b, check_dtype=False, check_exact=False,
                    rtol=1e-8, atol=1e-10,
                )
            elif directory == 'tables_jop':
                assert original.read_bytes() == reproduced.read_bytes(), 'Table content differs'
            else:
                np.testing.assert_array_equal(mpimg.imread(original), mpimg.imread(reproduced))
            print(f'PASS: {original}')
        except Exception as exc:
            errors.append(str(original))
            print(f'DIFFERENCE: {original}')
            print(exc)

if errors:
    print('\nDifferences requiring inspection:')
    for error in errors:
        print(f'  {error}')
    raise SystemExit(1)

print('\nAll reproduction checks passed.')
PY

echo
echo '======================================================'
echo "Elapsed time in seconds: $SECONDS"
echo 'REPLICATION COMPLETED SUCCESSFULLY'
echo '======================================================'
REPLICATION
python -u -c '
import os
import sys

# Replace local project and home paths in the captured output.
root = os.getcwd()
home = os.path.expanduser("~")
for line in sys.stdin:
    if root != "/":
        line = line.replace(root, ".")
    if home != "/":
        line = line.replace(home, "[home]")
    print(line, end="", flush=True)
' | tee replication.log
