#!/bin/sh
# shot.sh <url> <out.png> <width> <height>: picture of the page from headless Chrome
exec google-chrome --headless=new --disable-gpu --hide-scrollbars --no-first-run --user-data-dir=/tmp/go2_app_chrome_$$ \
  --default-background-color=00000000 --window-size=$3,$4 --virtual-time-budget=2500 --screenshot="$2" "$1" >/dev/null 2>&1
