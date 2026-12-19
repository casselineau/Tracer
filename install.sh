#!/usr/bin/env bash
# Tracer installer for Ubuntu/Debian (also under WSL).
#
#   ./install.sh                 headless: virtual environment + Tracer with all pip extras
#   ./install.sh --viz           also the 3D viewer (Coin3D/pivy and PySide2 from apt)
#
# Options:
#   --venv DIR      virtual environment to create or reuse (default: .venv next to this script)
#   --viz           install the 3D viewer dependencies (uses sudo apt-get)
#   --dev           editable install (pip install -e): code changes apply without reinstalling
#   --extras LIST   pip extras, comma separated (default: all; use "" for the core only)
#   -h, --help      this help
#
# The viewer's pivy and PySide2 are not on PyPI: they come from apt and are linked into the
# virtual environment, which must then use the system python3 they were built for.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
venv="$here/.venv"
viz=0
dev=0
extras="all"

usage() { sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
	case "$1" in
		--venv) venv="$(realpath -m "$2")"; shift 2 ;;
		--viz) viz=1; shift ;;
		--dev) dev=1; shift ;;
		--extras) extras="$2"; shift 2 ;;
		-h|--help) usage; exit 0 ;;
		*) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
	esac
done

say() { printf '\n==> %s\n' "$*"; }
die() { printf 'Error: %s\n' "$*" >&2; exit 1; }

[ -f "$here/pyproject.toml" ] || die "run install.sh from a Tracer source tree (pyproject.toml not found in $here)"

python=/usr/bin/python3
[ -x "$python" ] || python="$(command -v python3 || true)"
[ -n "$python" ] || die "python3 not found: sudo apt-get install python3"
"$python" -c 'import sys; sys.exit(sys.version_info < (3, 10))' || die "Tracer needs Python 3.10 or newer ($("$python" --version))"

apt_install() {
	# Install the apt packages given that are not installed yet.
	local missing=()
	for p in "$@"; do
		dpkg -s "$p" >/dev/null 2>&1 || missing+=("$p")
	done
	if [ ${#missing[@]} -gt 0 ]; then
		command -v apt-get >/dev/null || die "apt-get not found: install ${missing[*]} with your package manager"
		say "Installing system packages: ${missing[*]}"
		sudo apt-get update
		sudo apt-get install -y "${missing[@]}"
	fi
}

if ! "$python" -c 'import ensurepip, venv' >/dev/null 2>&1; then
	pyver="$("$python" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
	apt_install "python${pyver}-venv"
fi

if [ ! -x "$venv/bin/python" ]; then
	say "Creating virtual environment $venv"
	"$python" -m venv "$venv"
fi
vpy="$venv/bin/python"

say "Installing Tracer"
"$vpy" -m pip install --upgrade pip
target="$here"
[ -n "$extras" ] && target="$here[$extras]"
# Install from outside the source tree so a stale Tracer.egg-info there is not taken as installed.
if [ $dev -eq 1 ]; then
	(cd / && env -u PYTHONPATH "$vpy" -m pip install -e "$target")
else
	(cd / && env -u PYTHONPATH "$vpy" -m pip install "$target")
fi

if [ $viz -eq 1 ]; then
	apt_install python3-pivy python3-pyside2.qtcore python3-pyside2.qtgui python3-pyside2.qtwidgets python3-pyside2.qtopengl

	sysver="$(/usr/bin/python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
	venvver="$("$vpy" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
	[ "$sysver" = "$venvver" ] || die "the viewer's apt packages are built for Python $sysver but $venv uses Python $venvver: recreate it with /usr/bin/python3"

	say "Linking the viewer packages into the virtual environment"
	site="$("$vpy" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
	dist=/usr/lib/python3/dist-packages
	for pkg in pivy PySide2 shiboken2; do
		[ -e "$dist/$pkg" ] || die "$dist/$pkg not found after installing the apt packages"
		if [ -e "$site/$pkg" ] && [ ! -L "$site/$pkg" ]; then
			echo "Keeping $site/$pkg (not a link: installed some other way)"
		else
			ln -sfn "$dist/$pkg" "$site/$pkg"
		fi
	done
fi

say "Checking the installation"
(cd / && env -u PYTHONPATH "$vpy" - <<'EOF'
import tracer, ray_trace_utils.optical_constants as oc, numpy as N
print('Tracer from', tracer.__path__[0])
print('BK7 n at 550 nm: %.4f' % oc.get_from_Sopra('BK7').m(N.array([550e-9])).real[0])
EOF
)
if [ $viz -eq 1 ]; then
	(cd / && env -u PYTHONPATH "$vpy" -c 'from pivy import coin; from PySide2 import QtCore, QtGui, QtWidgets; print("3D viewer: pivy and PySide2 OK")')
fi

if [ -n "${PYTHONPATH:-}" ]; then
	installed="$(cd / && env -u PYTHONPATH "$vpy" -c 'import tracer; print(tracer.__path__[0])')"
	imported="$(cd / && "$vpy" -c 'import tracer; print(tracer.__path__[0])' 2>/dev/null || true)"
	if [ "$installed" != "$imported" ]; then
		printf '\nWarning: with your PYTHONPATH (%s),\nPython imports Tracer from %s instead of the installed\n%s. Remove that folder from PYTHONPATH (for example in ~/.bashrc).\n' "$PYTHONPATH" "${imported:-?}" "$installed"
	fi
fi

say "Done. Activate the environment with:  source \"$venv/bin/activate\""
