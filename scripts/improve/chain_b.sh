#!/bin/bash
# B1 and B2 on 2022-23, after the older roster moves are in. Low priority (the scripts set it), at most 6 processes at a time.
cd "$(dirname "$0")/../.."
export PYTHONPATH=src PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=".venv/Scripts/python.exe -u -W ignore scripts/improve"
until grep -q "^done" logs/improve_moves.txt; do sleep 15; done
set -e
$P/build.py moves > logs/b_build.txt 2>&1
$P/harness.py moves > logs/b_now.txt 2>&1
$P/lineup_model.py log moves > logs/b_lineup.txt 2>&1
for k in 0 1 2 3 4 5; do $P/lineup_model.py cand moves $k 6 >> logs/b_lineup.txt 2>&1 & done; wait
$P/lineup_fit.py chances moves >> logs/b_lineup.txt 2>&1
$P/lineup_fit.py predict moves >> logs/b_lineup.txt 2>&1 &
($P/b2_arms.py run moves same; $P/b2_arms.py run moves w_up; $P/b2_arms.py run moves w_down) > logs/b_b2a.txt 2>&1 &
($P/b2_arms.py run moves reset_3; $P/b2_arms.py run moves reset_6; $P/b2_arms.py run moves reset_9) > logs/b_b2b.txt 2>&1 &
wait
$P/lineup_fit.py report moves > logs/b1_2022.txt 2>&1
$P/b2_measure.py moves 2022-23 > logs/b2_2022.txt 2>&1
$P/b2_arms.py report moves >> logs/b2_2022.txt 2>&1
echo finished > logs/b_chain_done.txt
