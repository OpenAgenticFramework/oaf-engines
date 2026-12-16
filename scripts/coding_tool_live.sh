#!/usr/bin/env bash
# Build one ACP coding tool's image locally and run the live check in it.
#
#   OAF_LIVE_KEY=... OAF_LIVE_MODEL=... bash scripts/coding_tool_live.sh <tool>
#
# BASE_IMAGE: the engine-a image to build on (default: built here from this checkout).
# OAF_LIVE_PROVIDER: openrouter (default) or a direct provider for the tool's protocol.
# Prints one line: EXIT-LINE acp_<tool>_edits_file_and_saves_artifact: PASS | FAIL -- why |
# NOT RUN -- why. The images are local only and removed on every exit path; nothing is pushed.
set -u
set -o pipefail
cd "$(dirname "$0")/.." || exit 1
REPO=$PWD
name=${1:-}
line=$(tr - _ <<<"acp_${name}_edits_file_and_saves_artifact")
out() { echo "EXIT-LINE $line: $*"; }
[ -n "$name" ] || { echo "usage: $0 <tool>" >&2; exit 2; }
command -v docker >/dev/null || { out "NOT RUN -- docker not found"; exit 1; }

tag="oaf-acp-live-$$"
ctx=$(mktemp -d) || { out "NOT RUN -- mktemp"; exit 1; }
built_base=""
cleanup() {
  docker rmi -f "$tag-$name" >/dev/null 2>&1
  [ -n "$built_base" ] && docker rmi -f "$built_base" >/dev/null 2>&1
  rm -rf "$ctx"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

base=${BASE_IMAGE:-}
if [ -z "$base" ]; then
  built_base="$tag-base"
  docker build -q -f images/engine-a/Dockerfile -t "$built_base" . >"$ctx/base.log" 2>&1 \
    || { tail -20 "$ctx/base.log"; out "NOT RUN -- the engine-a image did not build"; exit 1; }
  base=$built_base
fi
docker run --rm "$base" --print-coding-tool "$name" >"$ctx/coding-tool.yaml" \
  || { out "NOT RUN -- $base knows no coding tool named $name"; exit 1; }
field() { sed -n "s/^$1: *\"\{0,1\}\([^\"]*\)\"\{0,1\} *$/\1/p" "$ctx/coding-tool.yaml" | head -1; }
package=$(field package); version=$(field version); platform=$(field platform_package)
protocol=$(field protocol)

if ! docker build -f images/coding-tool/Dockerfile \
    --build-arg BASE_IMAGE="$base" --build-arg TOOL_PACKAGE="$package" \
    --build-arg TOOL_VERSION="$version" --build-arg TOOL_PLATFORM_PACKAGE="$platform" \
    -t "$tag-$name" "$ctx" >"$ctx/build.log" 2>&1; then
  tail -20 "$ctx/build.log"
  out "FAIL -- the $name image did not build"; exit 1
fi
selftest=$(docker run --rm --read-only "$tag-$name" --self-test 2>&1)
[ "$selftest" = "ok" ] || { echo "$selftest"; out "FAIL -- --self-test: $selftest"; exit 1; }
echo "coding_tool_live: $package@$version built on $base, self-test ok"

[ -n "${OAF_LIVE_KEY:-}" ] || { out "NOT RUN -- no key (OAF_LIVE_KEY)"; exit 0; }
[ -n "${OAF_LIVE_MODEL:-}" ] || { out "NOT RUN -- no OAF_LIVE_MODEL"; exit 0; }
case "${OAF_LIVE_PROVIDER:-openrouter}/$protocol" in
  openrouter/openai_chat) upstream=https://openrouter.ai/api/v1 ;;
  openrouter/anthropic_messages) upstream=https://openrouter.ai/api ;;
  openai/openai_chat) upstream=https://api.openai.com/v1 ;;
  anthropic/anthropic_messages) upstream=https://api.anthropic.com ;;
  *) out "NOT RUN -- no route for ${OAF_LIVE_PROVIDER:-openrouter} on $protocol"; exit 0 ;;
esac

log="$ctx/live.log"
docker run --rm --user 10001:10001 \
  -e OAF_LIVE_KEY -e OAF_LIVE_MODEL -e OAF_LIVE_UPSTREAM="$upstream" \
  -v "$REPO:/src:ro" --tmpfs /tmp:exec,mode=1777 --tmpfs /w:uid=10001,gid=10001 \
  --entrypoint sh "$tag-$name" -c '
    set -e
    /usr/local/bin/python3 -m pip install -q --no-cache-dir --target /tmp/pydeps \
      pytest==9.2.0 pytest-asyncio==1.4.1.post1 >/dev/null
    mkdir -p /w/home && cd /src
    PYTHONPATH=/tmp/pydeps:/src /opt/oaf/venv/bin/python -m pytest \
      tests/acp/test_live.py -v -s -rA -p no:cacheprovider' >"$log" 2>&1
rc=$?
grep -E '^tests/acp/test_live.py::|artifact sha256|^scan|passed|failed|Error' "$log" | head -12
key_lines=$(grep -cF -- "$OAF_LIVE_KEY" "$log")
echo "coding_tool_live: the key is in $key_lines log lines"
if [ "$rc" = 0 ] && grep -q "1 passed" "$log" && [ "$key_lines" = 0 ]; then
  out PASS
else
  # The log is removed with the build directory, so its tail is printed here. The key was
  # counted above; a line holding it is never printed.
  grep -vF -- "$OAF_LIVE_KEY" "$log" | grep -E '^log:' | head -80
  grep -vF -- "$OAF_LIVE_KEY" "$log" | grep -vE '^log:' | tail -30
  out "FAIL -- see the lines above (pytest exit $rc, key in $key_lines log lines)"
  exit 1
fi
