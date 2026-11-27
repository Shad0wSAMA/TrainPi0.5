#!/usr/bin/env bash
# Source this file to activate the existing environment in the current shell.
# No environments, packages, datasets, or model weights are installed here.
_h200_setup_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "$_h200_setup_root/venv/bin/activate" || ! -x "$_h200_setup_root/venv/bin/python" ]]; then
  echo "Existing environment not found: $_h200_setup_root/venv" >&2
  unset _h200_setup_root
  return 1 2>/dev/null || exit 1
fi
source "$_h200_setup_root/venv/bin/activate"
unset _h200_setup_root
echo "Using existing environment: $VIRTUAL_ENV"
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo 'To activate it in your terminal, use: source setup_h200.sh'
fi
