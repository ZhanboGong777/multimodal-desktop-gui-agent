#!/bin/sh
set -eu

case "${WEEK8_X11_SIZE:-1600x900x24}" in
    1024x768x24|1600x900x24) ;;
    *) echo "WEEK8_X11_SIZE must be 1024x768x24 or 1600x900x24" >&2; exit 2 ;;
esac

export DISPLAY=:77
XAUTHORITY=$(mktemp)
export XAUTHORITY

wait_until_ready() {
    for attempt in 1 2 3 4 5 6 7 8 9 10; do
        if "$@" >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    echo "The isolated display is not ready: $*" >&2
    return 1
}

Xvfb "$DISPLAY" -screen 0 "${WEEK8_X11_SIZE:-1600x900x24}" -ac -nolisten tcp &
xvfb_pid=$!
trap 'kill "$xvfb_pid" 2>/dev/null || true; rm -f "$XAUTHORITY"' EXIT
wait_until_ready xdotool getdisplaygeometry
openbox >/tmp/week8-openbox.log 2>&1 &
openbox_pid=$!
trap 'kill "$openbox_pid" "$xvfb_pid" 2>/dev/null || true; rm -f "$XAUTHORITY"' EXIT
wait_until_ready xdotool get_desktop

WEEK8_ISOLATED_X11=1 python scripts/week8_native_input_supplement.py --execute "$@"
