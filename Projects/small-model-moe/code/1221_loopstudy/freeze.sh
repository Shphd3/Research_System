set -eu
source Projects/small-model-moe/code/1221_loopstudy/env.sh
dest=$Z/"$1"; mkdir "$dest"
shift
cp "$@" "$dest/"
sha256sum "$@" >"$dest"/inputs.sha256
date -u >"$dest"/time.txt
