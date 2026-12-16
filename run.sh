set -e
cd -- "$(dirname -- "$0")"
if .venv/bin/python src/main.py 2>error.log; then
    exit 0
else
    launch_exit=$?
    cat error.log
    exit "$launch_exit"
fi
