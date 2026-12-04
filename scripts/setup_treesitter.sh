#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p vendor build
for spec in 'c v0.20.8' 'cpp v0.20.5'; do
 read -r lang version <<< "$spec"
 if [[ ! -d vendor/tree-sitter-$lang/.git ]]; then
  git clone --depth 1 --branch "$version" "https://github.com/tree-sitter/tree-sitter-$lang" "vendor/tree-sitter-$lang"
 else
  git -C "vendor/tree-sitter-$lang" checkout "$version"
 fi
done
printf '#!/bin/sh\nexec gcc -std=c11 -include assert.h "$@"\n' > build/tree_sitter_cc
chmod +x build/tree_sitter_cc
rm -f build/my-languages.so
CC="$PWD/build/tree_sitter_cc" python -m src.dfg.build_languages --output build/my-languages.so --repos vendor/tree-sitter-c vendor/tree-sitter-cpp
