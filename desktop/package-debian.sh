#!/bin/sh
# Usage: sh package-debian.sh <installed-linux-x64-directory> <output.deb>
set -eu
src=${1:?missing installation directory}
output=${2:?missing output file}
readelf -h "$src/ninfer-desktop" | grep -q 'X86-64'
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/DEBIAN" "$stage/usr/bin" "$stage/usr/share/applications" \
    "$stage/usr/share/doc/ninfer-desktop"
install -m 755 "$src/ninfer-desktop" "$stage/usr/bin/"
install -D -m 644 "$(dirname "$0")/../site/logo.svg" "$stage/usr/share/icons/hicolor/scalable/apps/ninfer-desktop.svg"
# Minimal installations can exclude all documentation except the package copyright.
(
    cd "$src/licenses"
    cat LICENSE
    find . -type f ! -path ./LICENSE -print | LC_ALL=C sort | while IFS= read -r notice; do
        printf '\n\n===== %s =====\n\n' "${notice#./}"
        cat "$notice"
    done
) >"$stage/usr/share/doc/ninfer-desktop/copyright"
cat >"$stage/usr/share/applications/ninfer-desktop.desktop" <<'ENTRY'
[Desktop Entry]
Name=NInfer-all
Comment=Configure and run a local inference server
Exec=ninfer-desktop
Icon=ninfer-desktop
Type=Application
Terminal=false
Categories=Utility;
StartupNotify=true
ENTRY
version=$(cat "$src/licenses/desktop-version.txt")
cat >"$stage/DEBIAN/control" <<CONTROL
Package: ninfer-desktop
Version: $version
Section: utils
Priority: optional
Architecture: amd64
Maintainer: NInfer-all <iamwavecut@users.noreply.github.com>
Depends: libc6 (>= 2.39), libstdc++6 (>= 13.2), libgcc-s1, libdbus-1-3, libwayland-client0
Suggests: libayatana-appindicator3-1, libdecor-0-plugin-1-gtk
Description: Desktop launcher for the local NInfer-all inference server
CONTROL
dpkg-deb --root-owner-group --build "$stage" "$output"
