#!/usr/bin/env bash
# S7 (#685): Mechanized lint preventing regression back to bespoke per-UID /
# per-namespace quota maps or duplicated host-UID resolver helpers.
#
# All per-UID, per-namespace, and cgroup resource quotas MUST use
# `mm::resource_ledger` (`ResourceLedger` / `StaticAtomicLedger`) and
# `kernel_core::resource_owner` rather than hand-rolled `AdmittedMap<u32, ...>`
# / `BTreeMap<u32, ...>` counter tables.
#
# Pure POSIX grep/awk/find (no ripgrep).
#
# Suppression:
#   Add `// lint-quota-maps: allow (<reason>)` on the line or up to 3 lines above.
#
# Usage:  scripts/tools/lint_quota_maps.sh <dir-or-file> [more...]
# Prints  file:line:content  for each unsuppressed candidate; exit 1 if any, else 0.
set -u

status=0
files=$(find "$@" -name '*.rs' \
    -not -path '*/tests/*' \
    -not -path '*/regression_tests/*' \
    -not -path '*/resource_ledger.rs' \
    -not -path '*/resource_owner.rs' \
    -not -path '*/heap_uid.rs' \
    2>/dev/null | sort)

for f in $files; do
    out=$(awk '
    { line=$0; sub(/\r$/,"",line); a[NR]=line }
    END {
        # 1) Bespoke per-UID / per-namespace map fields or statics.
        NAMED_MAP="(uid_counts|uid_socket_counts|uid_bytes|by_uid|ns_counts|per_uid_counts|quota_counts|user_counts)[[:space:]]*:[[:space:]]*(AdmittedMap|BTreeMap|FallibleOrderedMap|HashMap)<"
        # 2) Raw UID-to-integer counter maps (AdmittedMap/BTreeMap/FallibleOrderedMap<u32, usize|u64|u32|u16>).
        RAW_UID_MAP="(AdmittedMap|BTreeMap|FallibleOrderedMap)<[[:space:]]*u32[[:space:]]*,[[:space:]]*(usize|u64|u32|u16)[[:space:]]*>"
        # 3) Retired bespoke quota table struct names.
        RETIRED_STRUCT="struct[[:space:]]+(UidCounterTable|PerUidKindTable|NsCountMap|MqUserBytesTable|InFlightQuotaState)([^A-Za-z0-9_]|$)"
        # 4) Duplicated ad-hoc host-UID credential resolvers (must use kernel_core::resource_owner).
        DUP_RESOLVER="fn[[:space:]]+(resolve_process_host_euid|current_caller_host_uid)[[:space:]]*\\("
        ALLOW="lint-quota-maps:[[:space:]]*allow[[:space:]]*\\([^)]*[^ ()][^)]*\\)"

        for (i = 1; i <= NR; i++) {
            l = a[i]
            # Strip pure comments and trailing // comments.
            if (l ~ /^[[:space:]]*\/\//) continue
            code = l
            sub(/\/\/.*$/, "", code)

            hit = 0
            if (code ~ NAMED_MAP) hit = 1
            else if (code ~ RAW_UID_MAP) hit = 1
            else if (code ~ RETIRED_STRUCT) hit = 1
            else if (code ~ DUP_RESOLVER) hit = 1
            if (!hit) continue

            # Check suppression on this line or up to 3 lines above.
            suppressed = 0
            lo = (i > 3) ? i - 3 : 1
            for (k = lo; k <= i; k++) {
                if (a[k] ~ ALLOW) {
                    suppressed = 1
                    break
                }
            }
            if (suppressed) continue

            printf "%s:%d:%s\n", FILENAME, i, l
        }
    }' "$f")
    if [ -n "$out" ]; then
        printf '%s\n' "$out"
        status=1
    fi
done

exit "$status"
