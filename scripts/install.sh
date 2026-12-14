#!/bin/sh
set -eu

repository="Washington-Kimani/edge_llm"
install_dir="${INSTALL_DIR:-${HOME:?HOME must be set}/.local/bin}"

case "$(uname -s):$(uname -m)" in
	Linux:x86_64 | Linux:amd64)
		asset="edge-llm-linux-x86_64.tar.gz"
		;;
	Linux:aarch64 | Linux:arm64)
		asset="edge-llm-linux-aarch64.tar.gz"
		;;
	*)
		printf '%s\n' "Unsupported platform: $(uname -s) $(uname -m). Use cargo install or download a matching release asset." >&2
		exit 1
		;;
esac

temporary_dir="$(mktemp -d)"
trap 'rm -rf "$temporary_dir"' EXIT HUP INT TERM

download_url="https://github.com/${repository}/releases/latest/download/${asset}"
token="${GH_TOKEN:-${GITHUB_TOKEN:-}}"
if [ -n "$token" ]; then
	curl --fail --silent --show-error --location \
		--header "Authorization: Bearer ${token}" \
		--output "${temporary_dir}/${asset}" \
		"$download_url"
else
	curl --fail --silent --show-error --location \
		--output "${temporary_dir}/${asset}" \
		"$download_url"
fi

tar -xzf "${temporary_dir}/${asset}" -C "$temporary_dir"
if [ ! -f "${temporary_dir}/edge-llm" ]; then
	printf '%s\n' "Release archive did not contain the edge-llm executable." >&2
	exit 1
fi

mkdir -p "$install_dir"
cp "${temporary_dir}/edge-llm" "${install_dir}/edge-llm"
chmod 755 "${install_dir}/edge-llm"
printf 'Installed edge-llm to %s/edge-llm\n' "$install_dir"
