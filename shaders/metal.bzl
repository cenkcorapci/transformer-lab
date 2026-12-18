"""Compile .metal sources into a .metallib via xcrun.

If the Metal toolchain is unavailable (CLT-only install, unaccepted Xcode
license, or missing MetalToolchain component), writes an empty metallib so
CPU targets still build. Runtime code must treat a failed library load as
"Metal kernels unavailable".
"""

def metal_library(name, srcs, visibility = None):
    """Produces a `<name>.metallib` file group target named `name`."""
    metallib = name + ".metallib"
    native.genrule(
        name = name + "_compile",
        srcs = srcs,
        outs = [metallib],
        cmd = """
set -euo pipefail
if [[ -z "$${DEVELOPER_DIR:-}" ]]; then
  if [[ -d /Applications/Xcode.app/Contents/Developer ]]; then
    export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
  fi
fi
AIR_DIR=$$(mktemp -d)
trap 'rm -rf "$$AIR_DIR"' EXIT
if ! xcrun -sdk macosx metal -v >/dev/null 2>&1; then
  echo "warning: metal compiler unavailable; writing empty $$@" >&2
  : > "$@"
  exit 0
fi
for src in $(SRCS); do
  base=$$(basename "$$src" .metal)
  if ! xcrun -sdk macosx metal -c "$$src" -o "$$AIR_DIR/$$base.air"; then
    echo "warning: metal compile failed; writing empty $$@" >&2
    : > "$@"
    exit 0
  fi
done
if ! xcrun -sdk macosx metallib "$$AIR_DIR"/*.air -o "$@"; then
  echo "warning: metallib link failed; writing empty $@" >&2
  : > "$@"
  exit 0
fi
""",
        visibility = ["//visibility:private"],
    )
    native.filegroup(
        name = name,
        srcs = [":" + name + "_compile"],
        visibility = visibility,
    )
