#!/bin/bash
# The rest of chain_b.sh, from the lineup chances on. B1 and the two halves of B2 don't depend on each other.
cd "$(dirname "$0")/../.."
export PYTHONPATH=src PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=".venv/Scripts/python.exe -u -W ignore scripts/improve"
($P/lineup_fit.py chances moves > logs/b_b1.txt 2>&1 && $P/lineup_fit.py predict moves >> logs/b_b1.txt 2>&1 && $P/lineup_fit.py report moves > logs/b1_2022.txt 2>&1; echo "B1 exit $?" >> logs/b_chain.txt) &
(for a in same w_up w_down; do $P/b2_arms.py run moves $a || exit 1; done > logs/b_b2a.txt 2>&1; echo "B2a exit $?" >> logs/b_chain.txt) &
(for a in reset_3 reset_6 reset_9; do $P/b2_arms.py run moves $a || exit 1; done > logs/b_b2b.txt 2>&1; echo "B2b exit $?" >> logs/b_chain.txt) &
$P/b2_measure.py moves 2022-23 > logs/b2_2022.txt 2>&1
wait
$P/b2_arms.py report moves >> logs/b2_2022.txt 2>&1
echo finished > logs/b_chain_done.txt
