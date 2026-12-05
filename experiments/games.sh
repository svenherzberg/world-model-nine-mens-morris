# Shared by experiment scripts: generate the default random and teacher
# games unless the experiment workflow restored them from its cache.
# Usage: source experiments/games.sh
ensure_games() {
  [ -f data/transitions.npz ] || python -m morris_world_model generate
  [ -f data/teacher.npz ] || python -m morris_world_model teacher
}
