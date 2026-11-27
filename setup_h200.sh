#!/usr/bin/env bash
# Source this file to activate the existing environment in the current shell.
# Reuse venv; install only missing/incompatible dependencies unless --activate-only.
_h200_setup_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "$_h200_setup_root/venv/bin/activate" || ! -x "$_h200_setup_root/venv/bin/python" ]]; then
  echo "Existing environment not found: $_h200_setup_root/venv" >&2
  unset _h200_setup_root
  return 1 2>/dev/null || exit 1
fi
source "$_h200_setup_root/venv/bin/activate"
if [[ "${1:-}" != --activate-only ]]; then
  if ! "$_h200_setup_root/venv/bin/python" "$_h200_setup_root/scripts/setup_h200.py"; then
    unset _h200_setup_root
    return 1 2>/dev/null || exit 1
  fi
fi
unset _h200_setup_root
echo "Using existing environment: $VIRTUAL_ENV"
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo 'To activate it in your terminal, use: source setup_h200.sh'
fi
