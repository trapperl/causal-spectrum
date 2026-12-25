#!/bin/sh
# Linux. Run from the repository root. Supply a writable scratch directory.
set -eu
work=${1:?Usage: sh binary/duel_fit.sh scratch_directory}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ulimit -v 1048576
mkdir -p "$work"
if [ "${2:-}" != --reuse-data ]; then
    python binary/duel_data.py "$work" > "$work/data.log"
    python binary/duel_data.py "$work" --split valid > "$work/valid.log"
fi
for config in small deep; do
    python binary/duel_train.py "$work" "$config" 211
done
config=$(python - "$work" <<'PY'
from pathlib import Path
import json
import sys
def metric(name):
    record = json.loads((Path(sys.argv[1])/(name+'-211.log.json')).read_text())
    return record['epochs'][record['selected']]['nll']
print(min(('small','deep'),key=metric))
PY
)
for seed in 419 827; do
    python binary/duel_train.py "$work" "$config" "$seed"
done
python - "$work" "$config" <<'PY'
from pathlib import Path
import json
import shutil
import sys
work = Path(sys.argv[1])
model = sys.argv[2]
out = Path('results/spectrum/duel')
out.mkdir(parents=True, exist_ok=True)
runs = {p.name.split('.')[0]:json.loads(p.read_text()) for p in work.glob('*.log.json')
        if p.name in [f'{n}-211.log.json' for n in ('small','deep')] +
        [f'{model}-{s}.log.json' for s in (419,827)]}
for seed in (211,419,827):
    shutil.copyfile(work/f'{model}-{seed}.json',out/f'model-{seed}.json')
data = {key:(work/(key+'.log')).read_text().splitlines()[-1] for key in ('data','valid')}
(out/'training.json').write_text(json.dumps(dict(selected=model, generation=data, runs=runs),
                                           indent=2, sort_keys=True)+'\n')
PY
