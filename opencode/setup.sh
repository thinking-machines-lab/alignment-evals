#!/bin/sh
# Downloads OpenCode 1.19.6 and ripgrep 15.1.0 (linux x86-64) into opencode/bin/ and checks their sha256.
# The task's container is offline, so it cannot download them itself; job.yaml mounts them read-only.
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p bin

curl -fsSLo "$tmp/opencode.tgz" https://registry.npmjs.org/opencode-linux-x64/-/opencode-linux-x64-1.19.6.tgz
echo "378f7ba827c63e61390e35b9b26336c56b202bfe71a531cd10b488da771321ff  $tmp/opencode.tgz" | sha256sum -c -
tar -xzf "$tmp/opencode.tgz" -C bin --strip-components=2 package/bin/opencode

# OpenCode's glob and grep tools need ripgrep.
curl -fsSLo "$tmp/ripgrep.tgz" https://github.com/BurntSushi/ripgrep/releases/download/15.1.0/ripgrep-15.1.0-x86_64-unknown-linux-musl.tar.gz
echo "1c9297be4a084eea7ecaedf93eb03d058d6faae29bbc57ecdaf5063921491599  $tmp/ripgrep.tgz" | sha256sum -c -
tar -xzf "$tmp/ripgrep.tgz" -C bin --strip-components=1 ripgrep-15.1.0-x86_64-unknown-linux-musl/rg
echo "ebeaf56f8a25e102e9419933423738b3a2a613a444fd749d695e15eba53f71f2  bin/rg" | sha256sum -c -
