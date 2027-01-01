# Nilix Rolling Kernel Trust Keys

This directory defines the Ed25519 trust anchors installed into `/etc/nilix/keys/`
and consumed by `nilixctl kernel update` to verify signed rolling channel indexes
(`index.json` + `index.json.sig`).

- `dev.pub`: Development and CI test public key installed on dev/preview builds
  so every local and CI kernel-update workflow runs the complete RFC 8032 Ed25519
  verification path without any unsigned-bypass flag.
- `release.pub`: Production release signing key (managed offline; added at release
  signing time).

## Format

```text
nilix-ed25519-pub-v1:<64-lowercase-hex-bytes>
```

Generate a fresh ephemeral development keypair for local/CI testing:

```sh
python3 scripts/distro/nkpkg.py keygen --out-dir /tmp/nilix-dev-keys --name dev
```

Never commit `*.key` private keys to the repository.

## Upstream package indexes

The ISO builders use the public keys under `upstream/`. Each substrate
pins the key file by SHA-256. Rotate the key and the substrate metadata
together after independently checking the new signing identity.

- `debian-trixie.gpg` is a minimal OpenPGP export of the
  [Debian archive keys](https://ftp-master.debian.org/keys.html)
  `archive-key-12.asc`, `archive-key-13.asc`, and `release-13.asc`.
  This lets `gpgv` check the co-signed Trixie InRelease. The builder also
  requires a valid signature from the Debian 13 automatic archive key
  named by `upstream.index_signer`.
- The [Alpine x86_64 public key](https://alpinelinux.org/keys/alpine-devel@lists.alpinelinux.org-6165ee59.rsa.pub)
  matches the checksum in [Alpine 3.22's alpine-keys package](https://gitlab.alpinelinux.org/alpine/aports/-/blob/3.22-stable/main/alpine-keys/APKBUILD).
  Alpine APK v2 index verification uses `pycryptodomex` from
  `requirements-ci.txt`.

An explicit `upstream.index_sha256` pins the compressed Debian Packages.xz
or the combined Alpine snapshot. For Alpine, hash each repository name,
a NUL byte, and its entire APKINDEX.tar.gz in substrate component order.
Both builders verify cache hits. To refresh a Debian cache after a mirror
update, remove the cached InRelease and Packages.xz together.
