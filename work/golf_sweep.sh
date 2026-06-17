#!/bin/zsh
# Token-free golf sweep: run golf_one over evaluable tasks ranked by expected
# fractional slack (work/scheduler.py), parallel 4.
# usage: ./work/golf_sweep.sh [N_TASKS] [SECONDS_EACH]
cd "$(dirname "$0")/.." || exit 1
N=${1:-250}
SECS=${2:-60}
python3 - "$N" <<'EOF' > /tmp/ng/golf_targets.txt
import json, sys, csv
sys.path.insert(0, 'work')
import scheduler
costs = {int(k): v for k, v in json.load(open('work/costs.json')).items()}
sb = {int(r['task']): float(r['cost']) for r in csv.DictReader(open('scoreboard.csv'))
      if r['cost']}
# only tasks with NO pending swap (work/best == verified baseline): golfing an
# unverified blend net would propagate hidden-set risk into a "structural" tag
ok = {n for n, v in costs.items()
      if v.get('cost') and n in sb and abs(v['cost'] - sb[n]) < 0.5}
# slack-ranked order (skips walls/unevaluable/claimed, decays dry-golfed tasks)
for r in scheduler.rank()[:int(sys.argv[1])]:
    if r['task'] in ok:
        print(r['task'])
EOF
wc -l /tmp/ng/golf_targets.txt
cat /tmp/ng/golf_targets.txt | xargs -P 4 -I {} python3 work/golf_one.py {} --seconds "$SECS"
echo GOLF SWEEP DONE
