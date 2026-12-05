# Shared by the experiment scripts; they work on Linux (CI) and macOS.
# Usage: source experiments/lib.sh

# Generate the default random and teacher games unless they exist,
# e.g. restored from the experiment workflow's cache or left from an
# earlier local run.
ensure_games() {
  [ -f data/transitions.npz ] || python -m morris_world_model generate
  [ -f data/teacher.npz ] || python -m morris_world_model teacher
}

# Print files base64-encoded between BEGIN/END markers, with their
# SHA-256, so they can be copied out of a CI log where artifact
# downloads cannot be reached. Python instead of base64/sha256sum:
# their options differ between Linux and macOS.
print_files() {
  for file in "$@"; do
    python - "${file}" <<'PY'
import base64, hashlib, sys
data = open(sys.argv[1], "rb").read()
print(hashlib.sha256(data).hexdigest(), sys.argv[1])
print("BEGIN-BASE64", sys.argv[1])
print(base64.b64encode(data).decode())
print("END-BASE64", sys.argv[1])
PY
  done
}
