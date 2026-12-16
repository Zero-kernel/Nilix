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
