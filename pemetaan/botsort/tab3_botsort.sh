#!/usr/bin/env bash
# YOLO + BoT-SORT + peta pohon (terminal 3)
# pakai: bash tab3_botsort.sh [cek]
set -e
cd "$(dirname "$(readlink -f "$0")")"
BOBOT="${BOBOT:-../yolo/best.pt}"
[ -f "$BOBOT" ] || { echo "GAGAL: best.pt tidak ada di $BOBOT"; exit 1; }
[ -f "$HOME/venv-yolo/bin/activate" ] && source "$HOME/venv-yolo/bin/activate"
export AREA_SECTORS=2 YOLO_AUTOINSTALL=false
if [ "$1" = "cek" ]; then
    exec python3 terbang_botsort.py cek "$BOBOT"
fi
exec python3 terbang_botsort.py live "$BOBOT" --assoc-h 2.0 --min-hits 2 --min-ripe 1 --ripe-margin 0.1 --video "$@"
