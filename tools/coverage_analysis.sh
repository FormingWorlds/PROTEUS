#!/bin/bash
# Script to analyze coverage by module and identify priorities
# Run from repository root: bash tools/coverage_analysis.sh

set -e

echo "[+] Analyzing test coverage by module..."
echo ""

# Check if coverage is installed
if ! command -v coverage &> /dev/null; then
    echo "Error: coverage not installed. Run: pip install coverage[toml]"
    exit 1
fi

# Run tests with coverage
echo "Running tests with coverage..."
pytest --cov=src --cov-report= --quiet tests/ 2>/dev/null || true

echo ""
echo "=========================================="
echo "Coverage by Module:"
echo "=========================================="

at_least() {
    awk -v value="$1" -v limit="$2" 'BEGIN { exit !(value+0 >= limit) }'
}

is_number() {
    [[ "$1" =~ ^[0-9]+(\.[0-9]+)?$ ]]
}

# Generate coverage report by module
coverage report --include="src/proteus/*" --omit="*/tests/*,*/__pycache__/*" | awk '$1 != "TOTAL" && $NF ~ /%$/' | while read -r line; do
    # Extract filename and coverage percentage
    file=$(echo "$line" | awk '{print $1}')
    coverage=$(echo "$line" | awk '{print $NF}' | tr -d '%')

    # Color code based on coverage
    if is_number "$coverage"; then
        if at_least "$coverage" 80; then
            color="\033[0;32m"  # Green
            status="OK"
        elif at_least "$coverage" 50; then
            color="\033[1;33m"  # Yellow
            status="WARN"
        else
            color="\033[0;31m"  # Red
            status="LOW"
        fi

        echo -e "${color}${status} ${file}: ${coverage}%\033[0m"
    fi
done

echo ""
echo "=========================================="
echo "Priority Modules (Coverage < 50%):"
echo "=========================================="

# List modules needing attention
coverage report --include="src/proteus/*" --omit="*/tests/*,*/__pycache__/*" | awk '$1 != "TOTAL" && $NF ~ /%$/' | while read -r line; do
    file=$(echo "$line" | awk '{print $1}')
    coverage=$(echo "$line" | awk '{print $NF}' | tr -d '%')

    if is_number "$coverage" && ! at_least "$coverage" 50; then
        echo "- $file (${coverage}%)"
    fi
done

echo ""
echo "=========================================="
echo "Overall Coverage:"
echo "=========================================="
coverage report --include="src/proteus/*" --omit="*/tests/*,*/__pycache__/*" | tail -n 1

echo ""
echo "Tips:"
echo "  - View detailed report: open htmlcov/index.html"
echo "  - Test specific module: pytest tests/[module]/"
echo "  - Check missing lines: coverage report --show-missing"
