#!/bin/bash
# Copies the small adjoint-optimization results into the repository snapshot. Usage: export_adjoint.sh <target dir>
T="$1"; mkdir -p "$T"; cd ~/pavana-xcheck/adjoint || exit 0
cp -f README.md opt_airfoil.py opt_airfoil.sh "$T"/ 2>/dev/null
for d in cases/*/; do n=$(basename "$d"); for f in result.json optimized_airfoil.dat; do [ -f "$d$f" ] && cp -f "$d$f" "$T/$n-$f"; done; done
for f in cases/resolve/*.json; do [ -f "$f" ] && cp -f "$f" "$T/resolve-$(basename "$f")"; done
for f in cases/*.log; do [ -f "$f" ] && tail -n 60 "$f" > "$T/tail-$(basename "$f")"; done
[ -f cases/rae2822_opt_L1_clean/history.csv ] && cp -f cases/rae2822_opt_L1_clean/history.csv "$T/clean-run-history.csv"; cp -f cases/rae2822_opt_L1_clean/SLSQP_r*.out "$T"/ 2>/dev/null
S=/mnt/c/Users/Monish/Documents/Codex/2026-11-07/hi/work/pavana_ml_rebuild/su2-same-grid; mkdir -p "$T/../su2-same-grid"; cp -f $S/*.json $S/*.log "$T/../su2-same-grid"/ 2>/dev/null
mkdir -p "$T/../audit"; cp -f cases/audit/opt_*.json cases/audit/base_*.json cases/audit/ffd42_*.json "$T/../audit"/ 2>/dev/null; cp -f /mnt/c/Users/Monish/Documents/Codex/2026-11-07/hi/work/pavana_ml_rebuild/audit-michigan.md "$T/../audit/audit.md" 2>/dev/null
cp -f cases/audit/queue.log "$T/../audit/queue.log" 2>/dev/null; for f in $(ls -t cases/audit/*.log | head -n 4); do tail -n 60 "$f" > "$T/../audit/tail-$(basename "$f")"; done
for r in rae2822_te_free rae2822_te_sharp rae2822_ffd42_L1; do [ -f cases/$r/history.csv ] && cp -f cases/$r/history.csv "$T/../audit/$r-history.csv"; done
{ echo "utc $(date -u +%FT%TZ)"; echo "running:"; ps -eo etimes,args | grep -E 'opt_airfoil|run_airfoil.py' | grep -v grep | grep -v lab-opt-adflow | cut -c1-200; } > "$T/progress.txt"