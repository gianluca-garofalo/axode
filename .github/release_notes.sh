#!/usr/bin/env bash
# Prints the text for the release of a version on GitHub, which is its section of CHANGELOG.md.
#
#   bash .github/release_notes.sh <version>
#
# GitHub shows every line break in it, so a paragraph has to be one line. Links to files need the
# complete address, because a release is another page.
set -euo pipefail
cd "$(dirname "$0")/.."
address="https://github.com/${GITHUB_REPOSITORY:-}/blob/v$1"  # GitHub sets this variable

section="$(awk -v title="## $1" '/^## / { is_in_section = ($0 == title); next }
                                 is_in_section' CHANGELOG.md)"
if [ -z "$section" ]; then
  echo "CHANGELOG.md has no section '## $1'" >&2
  exit 1
fi
sed -E "s#\]\(([^):]+)\)#]($address/\1)#g" <<< "$section" | awk '
  /^ *```/ { is_code = !is_code }
  {
    is_new = is_code || !is_open || /^ *$/ || /^ *([-*>#]+|[0-9]+\.) / || /^ *(\||```)/
    if (!is_new) sub(/^ */, " ")
    printf "%s%s", (is_new && NR > 1 ? "\n" : ""), $0
    is_open = !is_code && !/^ *$/ && !/^ *(#|\||```)/
  }
  END { print "" }'
