#!/bin/bash
# BatchedSmallMatMul 测试脚本
set -euo pipefail

source /usr/local/Ascend/cann-9.1.0-beta.1/set_env.sh
cd /data/c50061807/operators/BatchedSmallMatMul/build

echo "=== BatchedSmallMatMul Test Suite ==="

tests=(
    "4 10 0"    # T1: Basic D=4, Batch=10, no mod
    "2 100 0"   # T3: Small D=2, Batch=100
    "8 50 0"    # T4: Medium D=8, Batch=50
    "1 1000 0"  # T6: Degenerate D=1
    "4 1 0"     # T7: Single batch
    "4 100 0"   # Medium batch test
    "4 10 1"    # T2: with modulo
)

passed=0
failed=0

for t in "${tests[@]}"; do
    read D Batch Mod <<< "$t"
    echo -n "  T: D=$D Batch=$Batch Mod=$Mod ... "
    python3 ../scripts/gen_data.py $D $Batch $Mod > /dev/null 2>&1
    rm -f output/output.bin
    ./batched_small_matmul $D $Batch $Mod > /dev/null 2>&1
    if python3 ../scripts/verify_result.py output/output.bin output/golden.bin $D $Batch > /dev/null 2>&1; then
        echo "PASSED"
        ((passed++))
    else
        echo "FAILED"
        ((failed++))
    fi
done

echo "=== Results: $passed passed, $failed failed ==="
