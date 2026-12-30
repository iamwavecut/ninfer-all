#!/bin/sh
# Usage: sh package-debian.sh <installed-linux-directory> <output.deb>
set -eu
src=${1:?missing installation directory}
output=${2:?missing output file}
case "$(LC_ALL=C readelf -h "$src/ninfer-desktop" | grep 'Machine:')" in
    *X86-64*) arch=amd64 ;;
    *AArch64*) arch=arm64 ;;
    *) echo "Unsupported desktop architecture" >&2; exit 1 ;;
esac
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/DEBIAN" "$stage/usr/bin" "$stage/usr/share/applications" \
    "$stage/usr/share/doc/ninfer-desktop"
install -m 755 "$src/ninfer-desktop" "$stage/usr/bin/"
logo="$(dirname "$0")/../site/logo.svg"
icons="$stage/usr/share/icons/hicolor"
install -D -m 644 "$logo" "$icons/scalable/apps/ninfer-desktop.svg"
# Minimal desktops can lack the GdkPixbuf SVG loader. Center the 47 by 32 logo
# on a square canvas without stretching it.
for size in 16 22 24 32 48 64 128 256; do
    dir="$icons/${size}x${size}/apps"
    mkdir -p "$dir"
    top=$(( (size * (47 - 32) + 47) / (2 * 47) ))
    rsvg-convert --width "$size" --page-width "$size" --page-height "$size" --top "$top" \
        --output "$dir/ninfer-desktop.png" "$logo"
done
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
Architecture: $arch
Maintainer: NInfer-all <iamwavecut@users.noreply.github.com>
Depends: libc6 (>= 2.39), libstdc++6 (>= 13.2), libgcc-s1, libdbus-1-3, libwayland-client0
Suggests: libayatana-appindicator3-1, libdecor-0-plugin-1-gtk
Description: Desktop launcher for the local NInfer-all inference server
CONTROL
dpkg-deb --root-owner-group --build "$stage" "$output"
