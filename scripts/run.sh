#!/usr/bin/env bash
# Vision Intelligence Pipeline — One-shot runner
# Usage:
#   scripts/run.sh /path/to/file.pdf       # process one file
#   scripts/run.sh --test                   # smoke test with all sample files
#   scripts/run.sh --watch /dir/            # watch directory (batch mode)

set -euo pipefail

SKILL_DIR="$(cd "$(dirname "$0")/.." && pwd)"
REF_DIR="$SKILL_DIR/references"
LOG_DIR="/tmp/hermes_extract"
mkdir -p "$LOG_DIR"

run_one() {
    local file="$1"
    echo "▶ Processing: $file"

    python3 -c "
import sys, json
sys.path.insert(0, '$REF_DIR')
from config.pipeline import RecognitionPipeline

p = RecognitionPipeline()
result = p.process_file('$file')
print(json.dumps({
    'file': '$file',
    'scene': result.get('scene', 'unknown'),
    'gate': result.get('gate', 'N/A'),
    'status': result.get('status', 'unknown'),
    'records': result.get('record_count', 0),
}, indent=2, ensure_ascii=False))
" 2>&1 | tee -a "$LOG_DIR/run.log"
}

run_test() {
    echo "=== Smoke Test ==="

    # Test files
    SAMPLES=(
        "/root/.hermes/cache/documents/doc_fc8824501a66_26442000004233545086_广州天丰通信科技有限公司.pdf"
        "/root/.hermes/cache/documents/doc_a9a60c4a9e73_附件_1.pdf"
        "/root/.hermes/cache/documents/doc_1307e2f3eda0_附件_2.pdf"
        "/root/.hermes/cache/documents/doc_90e5c8cdf677_PDF合并.pdf"
    )

    PASS=0
    FAIL=0

    for f in "${SAMPLES[@]}"; do
        if [ -f "$f" ]; then
            if run_one "$f"; then
                ((PASS++))
            else
                ((FAIL++))
            fi
        else
            echo "⚠  Skipping missing: $f"
        fi
    done

    echo ""
    echo "Results: $PASS passed, $FAIL failed"
    [ "$FAIL" -eq 0 ] && echo "✅ All tests passed" || echo "❌ Some tests failed"
}

case "${1:-}" in
    --test)
        run_test
        ;;
    --watch)
        dir="${2:-/tmp/incoming}"
        echo "Watching $dir for new files..."
        inotifywait -m "$dir" -e close_write | while read -r dir action file; do
            echo "New file: $dir$file"
            run_one "$dir$file"
        done
        ;;
    *)
        if [ -z "${1:-}" ]; then
            echo "Usage: $0 <file> | --test | --watch <dir>"
            exit 1
        fi
        run_one "$1"
        ;;
esac