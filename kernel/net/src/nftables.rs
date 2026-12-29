//! Linux `nf_tables` packet-filtering datapath engine (`NETLINK_NETFILTER`).
//!
//! Compiles standard Linux `NFTA_RULE_EXPRESSIONS` netlink expression byte streams
//! (`payload`, `meta`, `cmp`, `bitwise`, `immediate`, `counter`, `ct`, `reject`,
//! `byteorder`) into an immutable per-namespace [`NsNftSnapshot`] stored behind
//! `Arc` for lock-free, allocation-free packet evaluation across all 5 netfilter
//! hooks (`PRE_ROUTING`, `LOCAL_IN`, `FORWARD`, `LOCAL_OUT`, `POST_ROUTING`).
//!
//! # Fast-Path & Lock Ordering
//!
//! - When no `nf_tables` base chains are registered (`NFT_ACTIVE_BASE_CHAINS == 0`),
//!   [`evaluate_hook`] returns [`NftVerdict::Accept`] after a single `Acquire`
//!   atomic load (zero lock acquisitions, zero overhead on default traffic).
//! - Packet evaluation briefly takes `NFT_DATAPATH.read()` ONLY to clone the
//!   per-namespace `Arc<NsNftSnapshot>`, drops the lock immediately, and executes
//!   the register VM strictly lock-free (updating rule counters via `AtomicU64`).
//! - `NFT_DATAPATH` is a strict leaf `RwLock` inside crate `net`.

use alloc::sync::Arc;
use core::cmp::Ordering as CmpOrdering;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use spin::RwLock;

use mm::fallible_map::FallibleOrderedMap;
use mm::{AdmittedString, AdmittedVec, HeapClass};

// ============================================================================
// Linux UAPI Constants (`uapi/linux/netfilter.h`, `nf_tables.h`)
// ============================================================================

/// Address families (`NFPROTO_*`).
pub const NFPROTO_UNSPEC: u8 = 0;
pub const NFPROTO_INET: u8 = 1;
pub const NFPROTO_IPV4: u8 = 2;
pub const NFPROTO_IPV6: u8 = 10;

/// Netfilter inet hooks (`NF_INET_*`).
pub const NF_INET_PRE_ROUTING: u32 = 0;
pub const NF_INET_LOCAL_IN: u32 = 1;
pub const NF_INET_FORWARD: u32 = 2;
pub const NF_INET_LOCAL_OUT: u32 = 3;
pub const NF_INET_POST_ROUTING: u32 = 4;
pub const NF_INET_NUMHOOKS: usize = 5;

/// Netfilter base verdicts (`NF_*`).
pub const NF_DROP: u32 = 0;
pub const NF_ACCEPT: u32 = 1;
pub const NF_STOLEN: u32 = 2;
pub const NF_QUEUE: u32 = 3;
pub const NF_REPEAT: u32 = 4;

/// `nf_tables` extended verdicts (`NFT_*`, encoded as signed `i32`).
pub const NFT_CONTINUE: i32 = -1;
pub const NFT_BREAK: i32 = -2;
pub const NFT_JUMP: i32 = -3;
pub const NFT_GOTO: i32 = -4;
pub const NFT_RETURN: i32 = -5;

/// `NFTA_TABLE_FLAGS` bit indicating the table is dormant (disabled on datapath).
pub const NFT_TABLE_F_DORMANT: u32 = 1 << 0;

/// Netlink attribute flags mask (strips `NLA_F_NESTED` / `NLA_F_NET_BYTEORDER`).
const NLA_TYPE_MASK: u16 = 0x3fff;

/// `NFTA_LIST_*` / `NFTA_EXPR_*` / `NFTA_DATA_*` / `NFTA_VERDICT_*`.
const NFTA_LIST_ELEM: u16 = 1;
const NFTA_EXPR_NAME: u16 = 1;
const NFTA_EXPR_DATA: u16 = 2;
const NFTA_DATA_VALUE: u16 = 1;
const NFTA_DATA_VERDICT: u16 = 2;
const NFTA_VERDICT_CODE: u16 = 1;
const NFTA_VERDICT_CHAIN: u16 = 2;

/// `NFTA_PAYLOAD_*`.
const NFTA_PAYLOAD_DREG: u16 = 1;
const NFTA_PAYLOAD_BASE: u16 = 2;
const NFTA_PAYLOAD_OFFSET: u16 = 3;
const NFTA_PAYLOAD_LEN: u16 = 4;
pub const NFT_PAYLOAD_LL_HEADER: u32 = 0;
pub const NFT_PAYLOAD_NETWORK_HEADER: u32 = 1;
pub const NFT_PAYLOAD_TRANSPORT_HEADER: u32 = 2;

/// `NFTA_META_*`.
const NFTA_META_DREG: u16 = 1;
const NFTA_META_KEY: u16 = 2;
pub const NFT_META_LEN: u32 = 0;
pub const NFT_META_PROTOCOL: u32 = 1;
pub const NFT_META_PRIORITY: u32 = 2;
pub const NFT_META_MARK: u32 = 3;
pub const NFT_META_IIF: u32 = 4;
pub const NFT_META_OIF: u32 = 5;
pub const NFT_META_IIFNAME: u32 = 6;
pub const NFT_META_OIFNAME: u32 = 7;
pub const NFT_META_NFPROTO: u32 = 15;
pub const NFT_META_L4PROTO: u32 = 16;

/// `NFTA_CMP_*`.
const NFTA_CMP_SREG: u16 = 1;
const NFTA_CMP_OP: u16 = 2;
const NFTA_CMP_DATA: u16 = 3;
pub const NFT_CMP_EQ: u32 = 0;
pub const NFT_CMP_NEQ: u32 = 1;
pub const NFT_CMP_LT: u32 = 2;
pub const NFT_CMP_LTE: u32 = 3;
pub const NFT_CMP_GT: u32 = 4;
pub const NFT_CMP_GTE: u32 = 5;

/// `NFTA_BITWISE_*`.
const NFTA_BITWISE_SREG: u16 = 1;
const NFTA_BITWISE_DREG: u16 = 2;
const NFTA_BITWISE_LEN: u16 = 3;
const NFTA_BITWISE_MASK: u16 = 4;
const NFTA_BITWISE_XOR: u16 = 5;

/// `NFTA_IMMEDIATE_*`.
const NFTA_IMMEDIATE_DREG: u16 = 1;
const NFTA_IMMEDIATE_DATA: u16 = 2;

/// `NFTA_COUNTER_*`.
pub const NFTA_COUNTER_BYTES: u16 = 1;
pub const NFTA_COUNTER_PACKETS: u16 = 2;

/// `NFTA_CT_*`.
const NFTA_CT_DREG: u16 = 1;
const NFTA_CT_KEY: u16 = 2;
pub const NFT_CT_STATE: u32 = 0;
pub const NFT_CT_L3PROTOCOL: u32 = 2;
pub const NFT_CT_PROTOCOL: u32 = 3;

/// Linux `NF_CT_STATE_*_BIT` values for `NFT_CT_STATE`.
pub const NF_CT_STATE_INVALID_BIT: u32 = 1 << 0;
pub const NF_CT_STATE_ESTABLISHED_BIT: u32 = 1 << 1;
pub const NF_CT_STATE_RELATED_BIT: u32 = 1 << 2;
pub const NF_CT_STATE_NEW_BIT: u32 = 1 << 3;

/// `NFTA_REJECT_*`.
const NFTA_REJECT_TYPE: u16 = 1;
const NFTA_REJECT_ICMP_CODE: u16 = 2;

/// `NFTA_BYTEORDER_*`.
const NFTA_BYTEORDER_SREG: u16 = 1;
const NFTA_BYTEORDER_DREG: u16 = 2;
const NFTA_BYTEORDER_OP: u16 = 3;
const NFTA_BYTEORDER_LEN: u16 = 4;
const NFTA_BYTEORDER_SIZE: u16 = 5;
pub const NFT_BYTEORDER_NTOH: u32 = 0;
pub const NFT_BYTEORDER_HTON: u32 = 1;

/// `NFT_REG_*` register IDs.
pub const NFT_REG_VERDICT: u32 = 0;
pub const NFT_REG_1: u32 = 1;
pub const NFT_REG_4: u32 = 4;
pub const NFT_REG32_00: u32 = 8;
pub const NFT_REG32_15: u32 = 23;

const MAX_NFT_REG_BYTES: usize = 64;
const MAX_NFT_OP_LEN: usize = 16;
const MAX_NFT_EXPRS_PER_RULE: usize = 64;
const MAX_NFT_JUMP_DEPTH: usize = 16;
const MAX_NFT_EVAL_STEPS: usize = 1024;
const MAX_NFT_DATAPATH_NAMESPACES: usize = 64;

// ============================================================================
// Public Control-Plane Input & Datapath Types
// ============================================================================

/// Error returned when compiling or publishing `nf_tables` rules into the datapath.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NftError {
    Invalid,
    Loop,
    NoMemory,
    NoSpace,
}

/// Netfilter hook verdict returned by [`evaluate_hook`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NftVerdict {
    Accept,
    Drop,
    Reject {
        reject_type: u32,
        icmp_code: Option<u8>,
    },
}

/// Packet metadata and zero-copy header slices presented to [`evaluate_hook`].
///
/// The network-layer packet is represented as a zero-copy split `(l3_hdr, l4)`
/// pair so callers with parsed IPv4/IPv6 headers and arbitrary-length payloads
/// never truncate packets into a fixed stack staging buffer.
pub struct NftPacket<'a> {
    /// Address family of this packet (`NFPROTO_IPV4` or `NFPROTO_IPV6`).
    pub family: u8,
    /// Network-layer header bytes (IPv4 header + options, or IPv6 header + extension headers).
    pub l3_hdr: &'a [u8],
    /// Full L4 transport header + payload bytes following `l3_hdr`.
    pub l4: &'a [u8],
    /// Optional L2 Ethernet header bytes (if available).
    pub ll: &'a [u8],
    /// L4 protocol number (`6` TCP, `17` UDP, `1` ICMP, `58` ICMPv6, ...).
    pub l4_proto: u8,
    /// Ingress interface index (`0` on locally generated egress).
    pub iif: u32,
    /// Egress interface index (`0` on ingress before routing).
    pub oif: u32,
    /// Optional ingress interface name (e.g., `"lo"`, `"eth0"`, `"veth0"`).
    pub iifname: &'a str,
    /// Optional egress interface name.
    pub oifname: &'a str,
    /// Packet mark (`SO_MARK`).
    pub mark: u32,
    /// Conntrack state bitmask (`NF_CT_STATE_*_BIT`, or `0` if untracked).
    pub ct_state_bits: u32,
}

impl<'a> NftPacket<'a> {
    /// Total IP packet length in bytes (`l3_hdr.len() + l4.len()`).
    #[inline]
    pub fn total_l3_len(&self) -> usize {
        self.l3_hdr.len().saturating_add(self.l4.len())
    }
}

/// Control-plane description of one table for snapshot compilation.
pub struct NftTableSpec<'a> {
    pub family: u8,
    pub name: &'a str,
    pub flags: u32,
}

/// Control-plane description of one chain for snapshot compilation.
pub struct NftChainSpec<'a> {
    pub family: u8,
    pub table: &'a str,
    pub name: &'a str,
    pub hook: Option<(u32, i32)>,
    pub policy: u32,
    pub handle: u64,
}

/// Control-plane description of one rule for snapshot compilation.
pub struct NftRuleSpec<'a> {
    pub family: u8,
    pub table: &'a str,
    pub chain: &'a str,
    pub handle: u64,
    pub expressions: &'a [u8],
}

// ============================================================================
// Compiled Expression Representation
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CmpOp {
    Eq,
    Neq,
    Lt,
    Lte,
    Gt,
    Gte,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CompiledVerdict {
    Accept,
    Drop,
    Continue,
    Break,
    Return,
    Jump(usize),
    Goto(usize),
}

#[derive(Debug)]
enum CompiledExpr {
    Payload {
        dreg_off: u8,
        base: u8,
        offset: u16,
        len: u8,
    },
    Meta {
        dreg_off: u8,
        key: u32,
    },
    Cmp {
        sreg_off: u8,
        op: CmpOp,
        data: [u8; MAX_NFT_OP_LEN],
        len: u8,
    },
    Bitwise {
        sreg_off: u8,
        dreg_off: u8,
        len: u8,
        mask: [u8; MAX_NFT_OP_LEN],
        xor: [u8; MAX_NFT_OP_LEN],
    },
    ImmediateValue {
        dreg_off: u8,
        data: [u8; MAX_NFT_OP_LEN],
        len: u8,
    },
    ImmediateVerdict {
        verdict: CompiledVerdict,
        target_chain: Option<AdmittedString>,
    },
    Counter {
        packets: Arc<AtomicU64>,
        bytes: Arc<AtomicU64>,
    },
    Ct {
        dreg_off: u8,
        key: u32,
    },
    Reject {
        reject_type: u32,
        icmp_code: Option<u8>,
    },
    Byteorder {
        sreg_off: u8,
        dreg_off: u8,
        op: u8,
        len: u8,
        size: u8,
    },
}

struct CompiledRule {
    handle: u64,
    exprs: AdmittedVec<CompiledExpr>,
    /// All counter handles in expression order for `read_rule_counters` & preservation.
    counters: AdmittedVec<(Arc<AtomicU64>, Arc<AtomicU64>)>,
}

struct CompiledChain {
    family: u8,
    table: AdmittedString,
    name: AdmittedString,
    handle: u64,
    hook: Option<(u32, i32)>,
    policy: u32,
    dormant: bool,
    rules: AdmittedVec<CompiledRule>,
}

/// Immutable compiled per-namespace `nf_tables` ruleset snapshot.
pub struct NsNftSnapshot {
    chains: AdmittedVec<CompiledChain>,
    /// Indices into `chains` for active (non-dormant) base chains at each hook,
    /// pre-sorted in ascending `(priority, handle)` order.
    hooks: [AdmittedVec<usize>; NF_INET_NUMHOOKS],
    active_base_chains: usize,
}

static NFT_ACTIVE_BASE_CHAINS: AtomicUsize = AtomicUsize::new(0);
static NFT_SNAPSHOT_GEN: AtomicU64 = AtomicU64::new(1);
static NFT_DATAPATH: RwLock<FallibleOrderedMap<u64, Arc<NsNftSnapshot>>> =
    RwLock::new(FallibleOrderedMap::new());

/// Zero-lock fast check indicating whether ANY namespace has an active `nf_tables` base chain.
#[inline]
pub fn has_active_hooks() -> bool {
    NFT_ACTIVE_BASE_CHAINS.load(Ordering::Acquire) > 0
}

/// Returns `true` iff `ns_id` itself currently has at least one active `nf_tables` base chain.
/// Fast-paths to `false` with a single atomic load when no namespace has active hooks.
#[inline]
pub fn has_active_hooks_for_ns(ns_id: u64) -> bool {
    if !has_active_hooks() {
        return false;
    }
    NFT_DATAPATH
        .read()
        .get(&ns_id)
        .is_some_and(|snap| snap.active_base_chains > 0)
}

/// Monotonic snapshot generation bumped whenever any namespace's `nf_tables`
/// datapath changes. Used by deferred/prepared reply paths to avoid double-firing
/// hooks when the ruleset has not changed while still re-evaluating on mutation.
#[inline]
pub fn current_generation() -> u64 {
    NFT_SNAPSHOT_GEN.load(Ordering::Acquire)
}

// ============================================================================
// Netlink Attribute Parsing Helpers (Safe, Bounds-Checked)
// ============================================================================

struct NlaSliceIter<'a> {
    buf: &'a [u8],
}

impl<'a> NlaSliceIter<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf }
    }
}

impl<'a> Iterator for NlaSliceIter<'a> {
    type Item = Result<(u16, &'a [u8]), NftError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.buf.is_empty() {
            return None;
        }
        if self.buf.len() < 4 {
            self.buf = &[];
            return Some(Err(NftError::Invalid));
        }
        let nla_len = u16::from_ne_bytes([self.buf[0], self.buf[1]]) as usize;
        let nla_type = u16::from_ne_bytes([self.buf[2], self.buf[3]]) & NLA_TYPE_MASK;
        if nla_len < 4 || nla_len > self.buf.len() {
            self.buf = &[];
            return Some(Err(NftError::Invalid));
        }
        let val = &self.buf[4..nla_len];
        let aligned = (nla_len + 3) & !3;
        if aligned >= self.buf.len() {
            self.buf = &[];
        } else {
            self.buf = &self.buf[aligned..];
        }
        Some(Ok((nla_type, val)))
    }
}

fn read_be32(val: &[u8]) -> Result<u32, NftError> {
    if val.len() != 4 {
        return Err(NftError::Invalid);
    }
    Ok(u32::from_be_bytes([val[0], val[1], val[2], val[3]]))
}

fn read_be64(val: &[u8]) -> Result<u64, NftError> {
    if val.len() != 8 {
        return Err(NftError::Invalid);
    }
    Ok(u64::from_be_bytes([
        val[0], val[1], val[2], val[3], val[4], val[5], val[6], val[7],
    ]))
}

fn parse_strz(val: &[u8]) -> Result<&str, NftError> {
    let end = val.iter().position(|&b| b == 0).unwrap_or(val.len());
    if end == 0 || end > 64 {
        return Err(NftError::Invalid);
    }
    core::str::from_utf8(&val[..end]).map_err(|_| NftError::Invalid)
}

fn admitted_str(s: &str) -> Result<AdmittedString, NftError> {
    let mut out = AdmittedString::new(HeapClass::NetnsConfig);
    out.try_push_str(s).map_err(|_| NftError::NoMemory)?;
    Ok(out)
}

/// Map a Linux `NFT_REG_*` / `NFT_REG32_*` register number + byte length to a
/// validated byte offset within the 64-byte register bank.
fn validate_reg_offset(reg: u32, len: usize) -> Result<u8, NftError> {
    if len == 0 || len > MAX_NFT_OP_LEN {
        return Err(NftError::Invalid);
    }
    let off = if (NFT_REG_1..=NFT_REG_4).contains(&reg) {
        ((reg - NFT_REG_1) as usize) * 16
    } else if (NFT_REG32_00..=NFT_REG32_15).contains(&reg) {
        ((reg - NFT_REG32_00) as usize) * 4
    } else {
        return Err(NftError::Invalid);
    };
    if off
        .checked_add(len)
        .is_none_or(|end| end > MAX_NFT_REG_BYTES)
    {
        return Err(NftError::Invalid);
    }
    Ok(off as u8)
}

fn parse_data_value(nested: &[u8]) -> Result<([u8; MAX_NFT_OP_LEN], u8), NftError> {
    let mut found: Option<&[u8]> = None;
    for item in NlaSliceIter::new(nested) {
        let (ty, val) = item?;
        if ty == NFTA_DATA_VALUE {
            found = Some(val);
        }
    }
    let bytes = found.ok_or(NftError::Invalid)?;
    if bytes.is_empty() || bytes.len() > MAX_NFT_OP_LEN {
        return Err(NftError::Invalid);
    }
    let mut out = [0u8; MAX_NFT_OP_LEN];
    out[..bytes.len()].copy_from_slice(bytes);
    Ok((out, bytes.len() as u8))
}

fn compile_single_expr(
    name: &str,
    data: &[u8],
    preserved_counter: Option<&(Arc<AtomicU64>, Arc<AtomicU64>)>,
) -> Result<CompiledExpr, NftError> {
    match name {
        "payload" => {
            let mut dreg = None;
            let mut base = None;
            let mut offset = None;
            let mut len = None;
            for item in NlaSliceIter::new(data) {
                let (ty, val) = item?;
                match ty {
                    NFTA_PAYLOAD_DREG => dreg = Some(read_be32(val)?),
                    NFTA_PAYLOAD_BASE => base = Some(read_be32(val)?),
                    NFTA_PAYLOAD_OFFSET => offset = Some(read_be32(val)?),
                    NFTA_PAYLOAD_LEN => len = Some(read_be32(val)?),
                    _ => {}
                }
            }
            let dreg = dreg.ok_or(NftError::Invalid)?;
            let base = base.ok_or(NftError::Invalid)?;
            let offset = offset.ok_or(NftError::Invalid)?;
            let len = len.ok_or(NftError::Invalid)?;
            if base > NFT_PAYLOAD_TRANSPORT_HEADER || offset > u16::MAX as u32 {
                return Err(NftError::Invalid);
            }
            let dreg_off = validate_reg_offset(dreg, len as usize)?;
            Ok(CompiledExpr::Payload {
                dreg_off,
                base: base as u8,
                offset: offset as u16,
                len: len as u8,
            })
        }
        "meta" => {
            let mut dreg = None;
            let mut key = None;
            for item in NlaSliceIter::new(data) {
                let (ty, val) = item?;
                match ty {
                    NFTA_META_DREG => dreg = Some(read_be32(val)?),
                    NFTA_META_KEY => key = Some(read_be32(val)?),
                    _ => {}
                }
            }
            let dreg = dreg.ok_or(NftError::Invalid)?;
            let key = key.ok_or(NftError::Invalid)?;
            let expected_len = match key {
                NFT_META_LEN | NFT_META_PRIORITY | NFT_META_MARK | NFT_META_IIF | NFT_META_OIF => 4,
                NFT_META_PROTOCOL => 2,
                NFT_META_NFPROTO | NFT_META_L4PROTO => 1,
                NFT_META_IIFNAME | NFT_META_OIFNAME => 16,
                _ => return Err(NftError::Invalid),
            };
            let dreg_off = validate_reg_offset(dreg, expected_len)?;
            Ok(CompiledExpr::Meta { dreg_off, key })
        }
        "cmp" => {
            let mut sreg = None;
            let mut op = None;
            let mut cmp_data = None;
            for item in NlaSliceIter::new(data) {
                let (ty, val) = item?;
                match ty {
                    NFTA_CMP_SREG => sreg = Some(read_be32(val)?),
                    NFTA_CMP_OP => op = Some(read_be32(val)?),
                    NFTA_CMP_DATA => cmp_data = Some(parse_data_value(val)?),
                    _ => {}
                }
            }
            let sreg = sreg.ok_or(NftError::Invalid)?;
            let op = match op.ok_or(NftError::Invalid)? {
                NFT_CMP_EQ => CmpOp::Eq,
                NFT_CMP_NEQ => CmpOp::Neq,
                NFT_CMP_LT => CmpOp::Lt,
                NFT_CMP_LTE => CmpOp::Lte,
                NFT_CMP_GT => CmpOp::Gt,
                NFT_CMP_GTE => CmpOp::Gte,
                _ => return Err(NftError::Invalid),
            };
            let (bytes, len) = cmp_data.ok_or(NftError::Invalid)?;
            let sreg_off = validate_reg_offset(sreg, len as usize)?;
            Ok(CompiledExpr::Cmp {
                sreg_off,
                op,
                data: bytes,
                len,
            })
        }
        "bitwise" => {
            let mut sreg = None;
            let mut dreg = None;
            let mut len = None;
            let mut mask = None;
            let mut xor = None;
            for item in NlaSliceIter::new(data) {
                let (ty, val) = item?;
                match ty {
                    NFTA_BITWISE_SREG => sreg = Some(read_be32(val)?),
                    NFTA_BITWISE_DREG => dreg = Some(read_be32(val)?),
                    NFTA_BITWISE_LEN => len = Some(read_be32(val)?),
                    NFTA_BITWISE_MASK => mask = Some(parse_data_value(val)?),
                    NFTA_BITWISE_XOR => xor = Some(parse_data_value(val)?),
                    _ => {}
                }
            }
            let sreg = sreg.ok_or(NftError::Invalid)?;
            let dreg = dreg.ok_or(NftError::Invalid)?;
            let len = len.ok_or(NftError::Invalid)? as usize;
            let (mask_bytes, mask_len) = mask.ok_or(NftError::Invalid)?;
            let (xor_bytes, xor_len) = xor.ok_or(NftError::Invalid)?;
            if mask_len as usize != len || xor_len as usize != len {
                return Err(NftError::Invalid);
            }
            let sreg_off = validate_reg_offset(sreg, len)?;
            let dreg_off = validate_reg_offset(dreg, len)?;
            Ok(CompiledExpr::Bitwise {
                sreg_off,
                dreg_off,
                len: len as u8,
                mask: mask_bytes,
                xor: xor_bytes,
            })
        }
        "immediate" => {
            let mut dreg = None;
            let mut imm_data: Option<&[u8]> = None;
            for item in NlaSliceIter::new(data) {
                let (ty, val) = item?;
                match ty {
                    NFTA_IMMEDIATE_DREG => dreg = Some(read_be32(val)?),
                    NFTA_IMMEDIATE_DATA => imm_data = Some(val),
                    _ => {}
                }
            }
            let dreg = dreg.ok_or(NftError::Invalid)?;
            let imm_nested = imm_data.ok_or(NftError::Invalid)?;
            if dreg == NFT_REG_VERDICT {
                let mut verdict_nested: Option<&[u8]> = None;
                for item in NlaSliceIter::new(imm_nested) {
                    let (ty, val) = item?;
                    if ty == NFTA_DATA_VERDICT {
                        verdict_nested = Some(val);
                    }
                }
                let vn = verdict_nested.ok_or(NftError::Invalid)?;
                let mut code = None;
                let mut target_chain: Option<AdmittedString> = None;
                for item in NlaSliceIter::new(vn) {
                    let (ty, val) = item?;
                    match ty {
                        NFTA_VERDICT_CODE => code = Some(read_be32(val)? as i32),
                        NFTA_VERDICT_CHAIN => {
                            target_chain = Some(admitted_str(parse_strz(val)?)?);
                        }
                        _ => {}
                    }
                }
                let code = code.ok_or(NftError::Invalid)?;
                let verdict = match code {
                    c if c == NF_ACCEPT as i32 => {
                        if target_chain.is_some() {
                            return Err(NftError::Invalid);
                        }
                        CompiledVerdict::Accept
                    }
                    c if c == NF_DROP as i32 => {
                        if target_chain.is_some() {
                            return Err(NftError::Invalid);
                        }
                        CompiledVerdict::Drop
                    }
                    NFT_CONTINUE => {
                        if target_chain.is_some() {
                            return Err(NftError::Invalid);
                        }
                        CompiledVerdict::Continue
                    }
                    NFT_BREAK => {
                        if target_chain.is_some() {
                            return Err(NftError::Invalid);
                        }
                        CompiledVerdict::Break
                    }
                    NFT_RETURN => {
                        if target_chain.is_some() {
                            return Err(NftError::Invalid);
                        }
                        CompiledVerdict::Return
                    }
                    NFT_JUMP => {
                        if target_chain.is_none() {
                            return Err(NftError::Invalid);
                        }
                        CompiledVerdict::Jump(usize::MAX)
                    }
                    NFT_GOTO => {
                        if target_chain.is_none() {
                            return Err(NftError::Invalid);
                        }
                        CompiledVerdict::Goto(usize::MAX)
                    }
                    _ => return Err(NftError::Invalid),
                };
                Ok(CompiledExpr::ImmediateVerdict {
                    verdict,
                    target_chain,
                })
            } else {
                let (bytes, len) = parse_data_value(imm_nested)?;
                let dreg_off = validate_reg_offset(dreg, len as usize)?;
                Ok(CompiledExpr::ImmediateValue {
                    dreg_off,
                    data: bytes,
                    len,
                })
            }
        }
        "counter" => {
            let mut init_bytes = 0u64;
            let mut init_packets = 0u64;
            for item in NlaSliceIter::new(data) {
                let (ty, val) = item?;
                match ty {
                    NFTA_COUNTER_BYTES => init_bytes = read_be64(val)?,
                    NFTA_COUNTER_PACKETS => init_packets = read_be64(val)?,
                    _ => {}
                }
            }
            if let Some((pkts, bytes)) = preserved_counter {
                Ok(CompiledExpr::Counter {
                    packets: Arc::clone(pkts),
                    bytes: Arc::clone(bytes),
                })
            } else {
                let packets =
                    Arc::try_new(AtomicU64::new(init_packets)).map_err(|_| NftError::NoMemory)?;
                let bytes =
                    Arc::try_new(AtomicU64::new(init_bytes)).map_err(|_| NftError::NoMemory)?;
                Ok(CompiledExpr::Counter { packets, bytes })
            }
        }
        "ct" => {
            let mut dreg = None;
            let mut key = None;
            for item in NlaSliceIter::new(data) {
                let (ty, val) = item?;
                match ty {
                    NFTA_CT_DREG => dreg = Some(read_be32(val)?),
                    NFTA_CT_KEY => key = Some(read_be32(val)?),
                    _ => {}
                }
            }
            let dreg = dreg.ok_or(NftError::Invalid)?;
            let key = key.ok_or(NftError::Invalid)?;
            let len = match key {
                NFT_CT_STATE => 4,
                NFT_CT_L3PROTOCOL | NFT_CT_PROTOCOL => 1,
                _ => return Err(NftError::Invalid),
            };
            let dreg_off = validate_reg_offset(dreg, len)?;
            Ok(CompiledExpr::Ct { dreg_off, key })
        }
        "reject" => {
            let mut reject_type = 0u32;
            let mut icmp_code: Option<u8> = None;
            for item in NlaSliceIter::new(data) {
                let (ty, val) = item?;
                match ty {
                    NFTA_REJECT_TYPE => reject_type = read_be32(val)?,
                    NFTA_REJECT_ICMP_CODE if val.len() == 1 => icmp_code = Some(val[0]),
                    NFTA_REJECT_ICMP_CODE => return Err(NftError::Invalid),
                    _ => {}
                }
            }
            // Linux `nft_reject_init`:
            // 0 = NFT_REJECT_ICMP_UNREACH, 1 = NFT_REJECT_TCP_RST (forbids ICMP_CODE),
            // 2 = NFT_REJECT_ICMPX_UNREACH (codes 0..=3: NO_ROUTE, PORT_UNREACH, HOST_UNREACH, ADMIN_PROHIBITED).
            match reject_type {
                0 => {}
                1 => {
                    if icmp_code.is_some() {
                        return Err(NftError::Invalid);
                    }
                }
                2 => {
                    if let Some(code) = icmp_code {
                        if code > 3 {
                            return Err(NftError::Invalid);
                        }
                    }
                }
                _ => return Err(NftError::Invalid),
            }
            Ok(CompiledExpr::Reject {
                reject_type,
                icmp_code,
            })
        }
        "byteorder" => {
            let mut sreg = None;
            let mut dreg = None;
            let mut op = None;
            let mut len = None;
            let mut size = None;
            for item in NlaSliceIter::new(data) {
                let (ty, val) = item?;
                match ty {
                    NFTA_BYTEORDER_SREG => sreg = Some(read_be32(val)?),
                    NFTA_BYTEORDER_DREG => dreg = Some(read_be32(val)?),
                    NFTA_BYTEORDER_OP => op = Some(read_be32(val)?),
                    NFTA_BYTEORDER_LEN => len = Some(read_be32(val)?),
                    NFTA_BYTEORDER_SIZE => size = Some(read_be32(val)?),
                    _ => {}
                }
            }
            let sreg = sreg.ok_or(NftError::Invalid)?;
            let dreg = dreg.ok_or(NftError::Invalid)?;
            let op = op.ok_or(NftError::Invalid)?;
            let len = len.ok_or(NftError::Invalid)? as usize;
            let size = size.ok_or(NftError::Invalid)? as usize;
            if op > NFT_BYTEORDER_HTON || (size != 2 && size != 4 && size != 8) || len % size != 0 {
                return Err(NftError::Invalid);
            }
            let sreg_off = validate_reg_offset(sreg, len)?;
            let dreg_off = validate_reg_offset(dreg, len)?;
            Ok(CompiledExpr::Byteorder {
                sreg_off,
                dreg_off,
                op: op as u8,
                len: len as u8,
                size: size as u8,
            })
        }
        _ => Err(NftError::Invalid),
    }
}

fn compile_rule_exprs_internal(
    raw_exprs: &[u8],
    preserved_counters: Option<&[(Arc<AtomicU64>, Arc<AtomicU64>)]>,
) -> Result<
    (
        AdmittedVec<CompiledExpr>,
        AdmittedVec<(Arc<AtomicU64>, Arc<AtomicU64>)>,
    ),
    NftError,
> {
    let mut out = AdmittedVec::new(HeapClass::NetnsConfig);
    let mut rule_counters = AdmittedVec::new(HeapClass::NetnsConfig);
    let mut counter_ordinal = 0usize;
    for elem in NlaSliceIter::new(raw_exprs) {
        let (ty, elem_val) = elem?;
        if ty != NFTA_LIST_ELEM {
            return Err(NftError::Invalid);
        }
        if out.len() >= MAX_NFT_EXPRS_PER_RULE {
            return Err(NftError::Invalid);
        }
        let mut expr_name: Option<&str> = None;
        let mut expr_data: &[u8] = &[];
        for attr in NlaSliceIter::new(elem_val) {
            let (aty, aval) = attr?;
            match aty {
                NFTA_EXPR_NAME => expr_name = Some(parse_strz(aval)?),
                NFTA_EXPR_DATA => expr_data = aval,
                _ => {}
            }
        }
        let name = expr_name.ok_or(NftError::Invalid)?;
        let use_preserved = if name == "counter" {
            let p = preserved_counters.and_then(|s| s.get(counter_ordinal));
            counter_ordinal += 1;
            p
        } else {
            None
        };
        let compiled = compile_single_expr(name, expr_data, use_preserved)?;
        if let CompiledExpr::Counter {
            ref packets,
            ref bytes,
        } = compiled
        {
            rule_counters
                .try_push((Arc::clone(packets), Arc::clone(bytes)))
                .map_err(|_| NftError::NoMemory)?;
        }
        out.try_push(compiled).map_err(|_| NftError::NoMemory)?;
    }
    Ok((out, rule_counters))
}

/// Validate a raw `NFTA_RULE_EXPRESSIONS` netlink byte slice at `NFT_MSG_NEWRULE` time.
///
/// Empty slices are valid (unconditional match). Any unknown or malformed
/// expression attribute is rejected with `NftError::Invalid`.
pub fn validate_rule_expressions(raw_exprs: &[u8]) -> Result<(), NftError> {
    if raw_exprs.is_empty() {
        return Ok(());
    }
    let _ = compile_rule_exprs_internal(raw_exprs, None)?;
    Ok(())
}

// ============================================================================
// Namespace Snapshot Compilation & Publication
// ============================================================================

fn find_preserved_counters(
    old: Option<&NsNftSnapshot>,
    rule_handle: u64,
) -> Option<&[(Arc<AtomicU64>, Arc<AtomicU64>)]> {
    let snap = old?;
    for c in snap.chains.as_slice() {
        for r in c.rules.as_slice() {
            if r.handle == rule_handle {
                return Some(r.counters.as_slice());
            }
        }
    }
    None
}

/// Validate that the resolved `JUMP`/`GOTO` call graph across `chains` is acyclic,
/// never exceeds `MAX_NFT_JUMP_DEPTH` (matching Linux `nft_check_loops`), and never
/// reaches a `reject` expression from `PRE_ROUTING` or `POST_ROUTING` base chains
/// (matching Linux `nft_reject_validate`).
///
/// Runs in strict **O(V + E)** time via 3-color iterative DFS with memoized subtree
/// max-height and reject-reachability so adversarial diamond DAGs can never trigger
/// exponential traversal under `NFT_STATE.write()`.
fn validate_chain_call_graph(chains: &[CompiledChain]) -> Result<(), NftError> {
    const UNVISITED: u8 = 0;
    const VISITING: u8 = 1;
    const VISITED: u8 = 2;

    let n = chains.len();
    let mut color = AdmittedVec::new(HeapClass::NetnsConfig);
    let mut max_height = AdmittedVec::new(HeapClass::NetnsConfig);
    let mut has_reject = AdmittedVec::new(HeapClass::NetnsConfig);
    color.try_reserve_exact(n).map_err(|_| NftError::NoMemory)?;
    max_height
        .try_reserve_exact(n)
        .map_err(|_| NftError::NoMemory)?;
    has_reject
        .try_reserve_exact(n)
        .map_err(|_| NftError::NoMemory)?;
    for c in chains {
        color.try_push(UNVISITED).map_err(|_| NftError::NoMemory)?;
        max_height.try_push(0u8).map_err(|_| NftError::NoMemory)?;
        let direct_reject = c.rules.as_slice().iter().any(|r| {
            r.exprs
                .as_slice()
                .iter()
                .any(|e| matches!(e, CompiledExpr::Reject { .. }))
        });
        has_reject
            .try_push(direct_reject)
            .map_err(|_| NftError::NoMemory)?;
    }

    #[derive(Clone, Copy)]
    struct Frame {
        chain_idx: usize,
        rule_idx: usize,
        expr_idx: usize,
        best_h: u8,
        reaches_reject: bool,
    }
    let mut stack = [Frame {
        chain_idx: 0,
        rule_idx: 0,
        expr_idx: 0,
        best_h: 0,
        reaches_reject: false,
    }; MAX_NFT_JUMP_DEPTH + 1];

    for start in 0..n {
        if color.as_slice()[start] != UNVISITED {
            continue;
        }
        color.as_mut_slice()[start] = VISITING;
        let mut sp = 1usize;
        stack[0] = Frame {
            chain_idx: start,
            rule_idx: 0,
            expr_idx: 0,
            best_h: 0,
            reaches_reject: has_reject.as_slice()[start],
        };
        while sp > 0 {
            let cur_idx = sp - 1;
            let chain_idx = stack[cur_idx].chain_idx;
            let rules = chains[chain_idx].rules.as_slice();
            if stack[cur_idx].rule_idx >= rules.len() {
                let finished_h = stack[cur_idx].best_h;
                let finished_rej = stack[cur_idx].reaches_reject;
                color.as_mut_slice()[chain_idx] = VISITED;
                max_height.as_mut_slice()[chain_idx] = finished_h;
                has_reject.as_mut_slice()[chain_idx] = finished_rej;
                sp -= 1;
                if sp > 0 {
                    let parent = &mut stack[sp - 1];
                    let via_child = finished_h.saturating_add(1);
                    if via_child as usize >= MAX_NFT_JUMP_DEPTH {
                        return Err(NftError::Loop);
                    }
                    if via_child > parent.best_h {
                        parent.best_h = via_child;
                    }
                    parent.reaches_reject |= finished_rej;
                }
                continue;
            }
            let exprs = rules[stack[cur_idx].rule_idx].exprs.as_slice();
            if stack[cur_idx].expr_idx >= exprs.len() {
                stack[cur_idx].rule_idx += 1;
                stack[cur_idx].expr_idx = 0;
                continue;
            }
            let expr = &exprs[stack[cur_idx].expr_idx];
            stack[cur_idx].expr_idx += 1;
            let target = match *expr {
                CompiledExpr::ImmediateVerdict {
                    verdict: CompiledVerdict::Jump(idx) | CompiledVerdict::Goto(idx),
                    ..
                } => idx,
                _ => continue,
            };
            if target >= n {
                return Err(NftError::Invalid);
            }
            match color.as_slice()[target] {
                VISITING => return Err(NftError::Loop),
                VISITED => {
                    let via_child = max_height.as_slice()[target].saturating_add(1);
                    // Depth from root of current stack to deepest leaf under `target`.
                    if cur_idx.saturating_add(via_child as usize) >= MAX_NFT_JUMP_DEPTH {
                        return Err(NftError::Loop);
                    }
                    if via_child > stack[cur_idx].best_h {
                        stack[cur_idx].best_h = via_child;
                    }
                    stack[cur_idx].reaches_reject |= has_reject.as_slice()[target];
                }
                _ => {
                    if sp >= MAX_NFT_JUMP_DEPTH {
                        return Err(NftError::Loop);
                    }
                    color.as_mut_slice()[target] = VISITING;
                    stack[sp] = Frame {
                        chain_idx: target,
                        rule_idx: 0,
                        expr_idx: 0,
                        best_h: 0,
                        reaches_reject: has_reject.as_slice()[target],
                    };
                    sp += 1;
                }
            }
        }
    }

    // Linux `nft_reject_validate`: forbid `reject` expressions reachable from
    // PRE_ROUTING or POST_ROUTING base chains.
    for (idx, c) in chains.iter().enumerate() {
        if let Some((hooknum, _)) = c.hook {
            if (hooknum == NF_INET_PRE_ROUTING || hooknum == NF_INET_POST_ROUTING)
                && has_reject.as_slice()[idx]
            {
                return Err(NftError::Invalid);
            }
        }
    }
    Ok(())
}

/// Compile and publish an updated `nf_tables` datapath snapshot for `ns_id`.
///
/// Existing rule `(packets, bytes)` counters are preserved by `(rule.handle, ordinal)`
/// across control-plane updates. Base chains are pre-sorted in ascending
/// `(priority, handle)` order per hook, cyclic or overly deep jump graphs are
/// rejected with `NftError::Loop`, and `NFT_ACTIVE_BASE_CHAINS` / `NFT_SNAPSHOT_GEN`
/// are updated atomically.
pub fn sync_namespace(
    ns_id: u64,
    tables: &[NftTableSpec<'_>],
    chains: &[NftChainSpec<'_>],
    rules: &[NftRuleSpec<'_>],
) -> Result<(), NftError> {
    // Zero-allocation fast path when deleting the final table/chain in a namespace.
    if chains.is_empty() {
        remove_ns(ns_id);
        return Ok(());
    }

    let prev_snap = { NFT_DATAPATH.read().get(&ns_id).cloned() };

    let mut compiled_chains: AdmittedVec<CompiledChain> = AdmittedVec::new(HeapClass::NetnsConfig);
    for c in chains {
        let table_flags = tables
            .iter()
            .find(|t| t.family == c.family && t.name == c.table)
            .map(|t| t.flags)
            .unwrap_or(0);
        let dormant = (table_flags & NFT_TABLE_F_DORMANT) != 0;
        let mut chain_rules: AdmittedVec<CompiledRule> = AdmittedVec::new(HeapClass::NetnsConfig);
        for r in rules {
            if r.family == c.family && r.table == c.table && r.chain == c.name {
                let preserved = find_preserved_counters(prev_snap.as_deref(), r.handle);
                let (exprs, counters) = compile_rule_exprs_internal(r.expressions, preserved)?;
                chain_rules
                    .try_push(CompiledRule {
                        handle: r.handle,
                        exprs,
                        counters,
                    })
                    .map_err(|_| NftError::NoMemory)?;
            }
        }
        compiled_chains
            .try_push(CompiledChain {
                family: c.family,
                table: admitted_str(c.table)?,
                name: admitted_str(c.name)?,
                handle: c.handle,
                hook: c.hook,
                policy: c.policy,
                dormant,
                rules: chain_rules,
            })
            .map_err(|_| NftError::NoMemory)?;
    }

    // Resolve JUMP/GOTO target chain indices within the same (family, table).
    let chain_count = compiled_chains.len();
    for ci in 0..chain_count {
        let fam = compiled_chains.as_slice()[ci].family;
        let tbl_name = admitted_str(compiled_chains.as_slice()[ci].table.as_str())?;
        let rule_count = compiled_chains.as_slice()[ci].rules.len();
        for ri in 0..rule_count {
            let expr_count = compiled_chains.as_slice()[ci].rules.as_slice()[ri]
                .exprs
                .len();
            for ei in 0..expr_count {
                let target_idx = {
                    let expr = &compiled_chains.as_slice()[ci].rules.as_slice()[ri]
                        .exprs
                        .as_slice()[ei];
                    match expr {
                        CompiledExpr::ImmediateVerdict {
                            verdict: CompiledVerdict::Jump(_) | CompiledVerdict::Goto(_),
                            target_chain: Some(ref tname),
                        } => compiled_chains
                            .as_slice()
                            .iter()
                            .position(|tc| {
                                tc.family == fam
                                    && tc.table.as_str() == tbl_name.as_str()
                                    && tc.name.as_str() == tname.as_str()
                                    && tc.hook.is_none()
                            })
                            .ok_or(NftError::Invalid)?,
                        _ => continue,
                    }
                };
                let expr_mut = &mut compiled_chains.as_mut_slice()[ci].rules.as_mut_slice()[ri]
                    .exprs
                    .as_mut_slice()[ei];
                if let CompiledExpr::ImmediateVerdict { verdict, .. } = expr_mut {
                    match verdict {
                        CompiledVerdict::Jump(idx) => *idx = target_idx,
                        CompiledVerdict::Goto(idx) => *idx = target_idx,
                        _ => {}
                    }
                }
            }
        }
    }

    // Reject cyclic or overly deep JUMP/GOTO graphs at rule-insert time (`ELOOP`).
    validate_chain_call_graph(compiled_chains.as_slice())?;

    // Build pre-sorted per-hook base-chain index lists.
    let mut hooks: [AdmittedVec<usize>; NF_INET_NUMHOOKS] = [
        AdmittedVec::new(HeapClass::NetnsConfig),
        AdmittedVec::new(HeapClass::NetnsConfig),
        AdmittedVec::new(HeapClass::NetnsConfig),
        AdmittedVec::new(HeapClass::NetnsConfig),
        AdmittedVec::new(HeapClass::NetnsConfig),
    ];
    let mut active_base_chains = 0usize;
    for (idx, c) in compiled_chains.as_slice().iter().enumerate() {
        if c.dormant {
            continue;
        }
        if let Some((hooknum, _prio)) = c.hook {
            let h = hooknum as usize;
            if h < NF_INET_NUMHOOKS {
                hooks[h].try_push(idx).map_err(|_| NftError::NoMemory)?;
                active_base_chains += 1;
            }
        }
    }
    for h_vec in &mut hooks {
        let chains_ref = compiled_chains.as_slice();
        h_vec.as_mut_slice().sort_by(|&a, &b| {
            let pa = chains_ref[a].hook.map(|(_, p)| p).unwrap_or(0);
            let pb = chains_ref[b].hook.map(|(_, p)| p).unwrap_or(0);
            pa.cmp(&pb)
                .then_with(|| chains_ref[a].handle.cmp(&chains_ref[b].handle))
        });
    }

    let snapshot = Arc::try_new(NsNftSnapshot {
        chains: compiled_chains,
        hooks,
        active_base_chains,
    })
    .map_err(|_| NftError::NoMemory)?;

    // Swap snapshot under write lock, pre-reserving capacity BEFORE moving `snapshot`
    // so neither `snapshot` nor the replaced `Arc<NsNftSnapshot>` can ever drop
    // while `NFT_DATAPATH.write()` is held.
    let mut maybe_snapshot = Some(snapshot);
    let insert_res: Result<Option<Arc<NsNftSnapshot>>, NftError> = {
        let mut reg = NFT_DATAPATH.write();
        if reg.get(&ns_id).is_none() {
            if reg.len() >= MAX_NFT_DATAPATH_NAMESPACES {
                Err(NftError::NoSpace)
            } else if reg.try_reserve(1).is_err() {
                Err(NftError::NoMemory)
            } else {
                let snap = maybe_snapshot.take().expect("snapshot present");
                let prev = reg
                    .try_insert(ns_id, snap)
                    .map_err(|_| NftError::NoMemory)?;
                let total_active: usize = reg.values().map(|s| s.active_base_chains).sum();
                NFT_ACTIVE_BASE_CHAINS.store(total_active, Ordering::Release);
                // Monotonic ruleset generation counter (not a security identity). lint-fetch-add: allow
                NFT_SNAPSHOT_GEN.fetch_add(1, Ordering::AcqRel);
                Ok(prev)
            }
        } else {
            let snap = maybe_snapshot.take().expect("snapshot present");
            let prev = reg
                .try_insert(ns_id, snap)
                .map_err(|_| NftError::NoMemory)?;
            let total_active: usize = reg.values().map(|s| s.active_base_chains).sum();
            NFT_ACTIVE_BASE_CHAINS.store(total_active, Ordering::Release);
            // Monotonic ruleset generation counter (not a security identity). lint-fetch-add: allow
            NFT_SNAPSHOT_GEN.fetch_add(1, Ordering::AcqRel);
            Ok(prev)
        }
    };
    drop(maybe_snapshot);
    let replaced = insert_res?;
    drop(replaced);
    drop(prev_snap);
    Ok(())
}

/// Read all live `(packets, bytes)` counters for `rule_handle` in `ns_id` into `out`.
/// Returns the number of counters written (preserving expression order).
pub fn read_rule_counters(ns_id: u64, rule_handle: u64, out: &mut [(u64, u64)]) -> usize {
    let Some(snap) = ({ NFT_DATAPATH.read().get(&ns_id).cloned() }) else {
        return 0;
    };
    for c in snap.chains.as_slice() {
        for r in c.rules.as_slice() {
            if r.handle == rule_handle {
                let n = r.counters.len().min(out.len());
                for (i, (p, b)) in r.counters.as_slice()[..n].iter().enumerate() {
                    out[i] = (p.load(Ordering::Relaxed), b.load(Ordering::Relaxed));
                }
                return n;
            }
        }
    }
    0
}

/// Read the first live `(packets, bytes)` counter for `rule_handle` in `ns_id`, if any.
pub fn read_rule_counter(ns_id: u64, rule_handle: u64) -> Option<(u64, u64)> {
    let mut one = [(0u64, 0u64); 1];
    if read_rule_counters(ns_id, rule_handle, &mut one) >= 1 {
        Some(one[0])
    } else {
        None
    }
}

/// Opaque handle to a compiled per-namespace `nf_tables` datapath snapshot
/// captured before a control-plane mutation so rollback is allocation-free.
pub struct NftNamespaceSnapshot(Option<Arc<NsNftSnapshot>>);

/// Capture the current compiled `nf_tables` datapath snapshot for `ns_id`.
pub fn snapshot_namespace(ns_id: u64) -> NftNamespaceSnapshot {
    NftNamespaceSnapshot(NFT_DATAPATH.read().get(&ns_id).cloned())
}

/// Restore a previously captured `nf_tables` datapath snapshot for `ns_id`
/// without heap allocation on rollback after a failed `sync_namespace` follow-up.
pub fn restore_namespace_snapshot(ns_id: u64, prev: NftNamespaceSnapshot) {
    let displaced = {
        let mut reg = NFT_DATAPATH.write();
        let old = match prev.0 {
            Some(snap) => {
                if let Some(slot) = reg.get_mut(&ns_id) {
                    Some(core::mem::replace(slot, snap))
                } else {
                    let _ = reg.try_insert(ns_id, snap);
                    None
                }
            }
            None => reg.remove(&ns_id),
        };
        let total_active: usize = reg.values().map(|s| s.active_base_chains).sum();
        NFT_ACTIVE_BASE_CHAINS.store(total_active, Ordering::Release);
        // Monotonic ruleset generation counter (not a security identity). lint-fetch-add: allow
        NFT_SNAPSHOT_GEN.fetch_add(1, Ordering::AcqRel);
        old
    };
    drop(displaced);
}

/// Remove all `nf_tables` datapath state when network namespace `ns_id` is destroyed.
pub fn remove_ns(ns_id: u64) {
    let removed = {
        let mut reg = NFT_DATAPATH.write();
        let old = reg.remove(&ns_id);
        let total_active: usize = reg.values().map(|s| s.active_base_chains).sum();
        NFT_ACTIVE_BASE_CHAINS.store(total_active, Ordering::Release);
        if old.is_some() {
            // Monotonic ruleset generation counter (not a security identity). lint-fetch-add: allow
            NFT_SNAPSHOT_GEN.fetch_add(1, Ordering::AcqRel);
        }
        old
    };
    drop(removed);
}

// ============================================================================
// Register VM Execution Engine (Zero-Allocation, Lock-Free)
// ============================================================================

#[inline]
fn family_matches(chain_family: u8, pkt_family: u8) -> bool {
    chain_family == NFPROTO_INET || chain_family == pkt_family
}

fn eval_cmp(lhs: &[u8], rhs: &[u8], op: CmpOp) -> bool {
    match op {
        CmpOp::Eq => lhs == rhs,
        CmpOp::Neq => lhs != rhs,
        CmpOp::Lt => lhs.cmp(rhs) == CmpOrdering::Less,
        CmpOp::Lte => lhs.cmp(rhs) != CmpOrdering::Greater,
        CmpOp::Gt => lhs.cmp(rhs) == CmpOrdering::Greater,
        CmpOp::Gte => lhs.cmp(rhs) != CmpOrdering::Less,
    }
}

enum RuleVerdict {
    Continue,
    Break,
    Accept,
    Drop,
    Reject {
        reject_type: u32,
        icmp_code: Option<u8>,
    },
    Return,
    Jump(usize),
    Goto(usize),
}

/// Zero-pad trailing bytes up to the next 4-byte register word boundary
/// (matching Linux `nft_reg_store*` semantics so stale bytes from prior
/// expressions never leak into subsequent sub-word loads/comparisons).
#[inline]
fn zero_pad_reg_word(regs: &mut [u8; MAX_NFT_REG_BYTES], roff: usize, n: usize) {
    let end = roff + n;
    let word_end = ((end + 3) & !3).min(MAX_NFT_REG_BYTES);
    for b in &mut regs[end..word_end] {
        *b = 0;
    }
}

/// Copy `dst.len()` bytes starting at `start` from the logical concatenation
/// `l3_hdr ++ l4` without intermediate staging buffers.
#[inline]
fn copy_network_bytes(l3_hdr: &[u8], l4: &[u8], start: usize, dst: &mut [u8]) -> bool {
    let n = dst.len();
    let Some(end) = start.checked_add(n) else {
        return false;
    };
    let total = l3_hdr.len().saturating_add(l4.len());
    if end > total {
        return false;
    }
    if end <= l3_hdr.len() {
        dst.copy_from_slice(&l3_hdr[start..end]);
    } else if start >= l3_hdr.len() {
        let l4_start = start - l3_hdr.len();
        dst.copy_from_slice(&l4[l4_start..l4_start + n]);
    } else {
        let first = l3_hdr.len() - start;
        dst[..first].copy_from_slice(&l3_hdr[start..]);
        dst[first..].copy_from_slice(&l4[..n - first]);
    }
    true
}

fn eval_rule(rule: &CompiledRule, pkt: &NftPacket<'_>) -> RuleVerdict {
    let mut regs = [0u8; MAX_NFT_REG_BYTES];
    let total_l3_len = pkt.total_l3_len();
    for expr in rule.exprs.as_slice() {
        match *expr {
            CompiledExpr::Payload {
                dreg_off,
                base,
                offset,
                len,
            } => {
                let start = offset as usize;
                let n = len as usize;
                let roff = dreg_off as usize;
                match base as u32 {
                    NFT_PAYLOAD_LL_HEADER => {
                        let Some(end) = start.checked_add(n) else {
                            return RuleVerdict::Break;
                        };
                        if end > pkt.ll.len() {
                            return RuleVerdict::Break;
                        }
                        regs[roff..roff + n].copy_from_slice(&pkt.ll[start..end]);
                    }
                    NFT_PAYLOAD_NETWORK_HEADER => {
                        if !copy_network_bytes(pkt.l3_hdr, pkt.l4, start, &mut regs[roff..roff + n])
                        {
                            return RuleVerdict::Break;
                        }
                    }
                    NFT_PAYLOAD_TRANSPORT_HEADER => {
                        let Some(end) = start.checked_add(n) else {
                            return RuleVerdict::Break;
                        };
                        if end > pkt.l4.len() {
                            return RuleVerdict::Break;
                        }
                        regs[roff..roff + n].copy_from_slice(&pkt.l4[start..end]);
                    }
                    _ => return RuleVerdict::Break,
                }
                zero_pad_reg_word(&mut regs, roff, n);
            }
            CompiledExpr::Meta { dreg_off, key } => {
                let roff = dreg_off as usize;
                match key {
                    NFT_META_LEN => {
                        let v = (total_l3_len.min(u32::MAX as usize) as u32).to_ne_bytes();
                        regs[roff..roff + 4].copy_from_slice(&v);
                    }
                    NFT_META_PROTOCOL => {
                        let ethertype: u16 = if pkt.family == NFPROTO_IPV6 {
                            0x86dd
                        } else {
                            0x0800
                        };
                        regs[roff..roff + 2].copy_from_slice(&ethertype.to_be_bytes());
                        zero_pad_reg_word(&mut regs, roff, 2);
                    }
                    NFT_META_PRIORITY => {
                        regs[roff..roff + 4].copy_from_slice(&0u32.to_ne_bytes());
                    }
                    NFT_META_MARK => {
                        regs[roff..roff + 4].copy_from_slice(&pkt.mark.to_ne_bytes());
                    }
                    NFT_META_IIF => {
                        if pkt.iif == 0 {
                            return RuleVerdict::Break;
                        }
                        regs[roff..roff + 4].copy_from_slice(&pkt.iif.to_ne_bytes());
                    }
                    NFT_META_OIF => {
                        if pkt.oif == 0 {
                            return RuleVerdict::Break;
                        }
                        regs[roff..roff + 4].copy_from_slice(&pkt.oif.to_ne_bytes());
                    }
                    NFT_META_IIFNAME => {
                        if pkt.iif == 0 || pkt.iifname.is_empty() {
                            return RuleVerdict::Break;
                        }
                        let dst = &mut regs[roff..roff + 16];
                        dst.fill(0);
                        let bytes = pkt.iifname.as_bytes();
                        let n = bytes.len().min(15);
                        dst[..n].copy_from_slice(&bytes[..n]);
                    }
                    NFT_META_OIFNAME => {
                        if pkt.oif == 0 || pkt.oifname.is_empty() {
                            return RuleVerdict::Break;
                        }
                        let dst = &mut regs[roff..roff + 16];
                        dst.fill(0);
                        let bytes = pkt.oifname.as_bytes();
                        let n = bytes.len().min(15);
                        dst[..n].copy_from_slice(&bytes[..n]);
                    }
                    NFT_META_NFPROTO => {
                        regs[roff] = pkt.family;
                        zero_pad_reg_word(&mut regs, roff, 1);
                    }
                    NFT_META_L4PROTO => {
                        regs[roff] = pkt.l4_proto;
                        zero_pad_reg_word(&mut regs, roff, 1);
                    }
                    _ => return RuleVerdict::Break,
                }
            }
            CompiledExpr::Cmp {
                sreg_off,
                op,
                ref data,
                len,
            } => {
                let roff = sreg_off as usize;
                let n = len as usize;
                if !eval_cmp(&regs[roff..roff + n], &data[..n], op) {
                    return RuleVerdict::Break;
                }
            }
            CompiledExpr::Bitwise {
                sreg_off,
                dreg_off,
                len,
                ref mask,
                ref xor,
            } => {
                let soff = sreg_off as usize;
                let doff = dreg_off as usize;
                let n = len as usize;
                let mut tmp = [0u8; MAX_NFT_OP_LEN];
                for i in 0..n {
                    tmp[i] = (regs[soff + i] & mask[i]) ^ xor[i];
                }
                regs[doff..doff + n].copy_from_slice(&tmp[..n]);
                zero_pad_reg_word(&mut regs, doff, n);
            }
            CompiledExpr::ImmediateValue {
                dreg_off,
                ref data,
                len,
            } => {
                let doff = dreg_off as usize;
                let n = len as usize;
                regs[doff..doff + n].copy_from_slice(&data[..n]);
                zero_pad_reg_word(&mut regs, doff, n);
            }
            CompiledExpr::ImmediateVerdict { verdict, .. } => match verdict {
                CompiledVerdict::Accept => return RuleVerdict::Accept,
                CompiledVerdict::Drop => return RuleVerdict::Drop,
                CompiledVerdict::Continue => {}
                CompiledVerdict::Break => return RuleVerdict::Break,
                CompiledVerdict::Return => return RuleVerdict::Return,
                CompiledVerdict::Jump(target) => return RuleVerdict::Jump(target),
                CompiledVerdict::Goto(target) => return RuleVerdict::Goto(target),
            },
            CompiledExpr::Counter {
                ref packets,
                ref bytes,
            } => {
                // Non-identity packet/byte stats counter. lint-fetch-add: allow
                packets.fetch_add(1, Ordering::Relaxed);
                // Non-identity packet/byte stats counter. lint-fetch-add: allow
                bytes.fetch_add(total_l3_len as u64, Ordering::Relaxed);
            }
            CompiledExpr::Ct { dreg_off, key } => {
                let roff = dreg_off as usize;
                match key {
                    NFT_CT_STATE => {
                        regs[roff..roff + 4].copy_from_slice(&pkt.ct_state_bits.to_ne_bytes());
                    }
                    NFT_CT_L3PROTOCOL => {
                        regs[roff] = pkt.family;
                        zero_pad_reg_word(&mut regs, roff, 1);
                    }
                    NFT_CT_PROTOCOL => {
                        regs[roff] = pkt.l4_proto;
                        zero_pad_reg_word(&mut regs, roff, 1);
                    }
                    _ => return RuleVerdict::Break,
                }
            }
            CompiledExpr::Reject {
                reject_type,
                icmp_code,
            } => {
                return RuleVerdict::Reject {
                    reject_type,
                    icmp_code,
                };
            }
            CompiledExpr::Byteorder {
                sreg_off,
                dreg_off,
                op: _,
                len,
                size,
            } => {
                let soff = sreg_off as usize;
                let doff = dreg_off as usize;
                let n = len as usize;
                let s = size as usize;
                let mut tmp = [0u8; MAX_NFT_OP_LEN];
                let mut i = 0;
                while i + s <= n {
                    if s == 2 {
                        let v = u16::from_be_bytes([regs[soff + i], regs[soff + i + 1]]);
                        tmp[i..i + 2].copy_from_slice(&v.to_ne_bytes());
                    } else if s == 4 {
                        let v = u32::from_be_bytes([
                            regs[soff + i],
                            regs[soff + i + 1],
                            regs[soff + i + 2],
                            regs[soff + i + 3],
                        ]);
                        tmp[i..i + 4].copy_from_slice(&v.to_ne_bytes());
                    } else {
                        let v = u64::from_be_bytes([
                            regs[soff + i],
                            regs[soff + i + 1],
                            regs[soff + i + 2],
                            regs[soff + i + 3],
                            regs[soff + i + 4],
                            regs[soff + i + 5],
                            regs[soff + i + 6],
                            regs[soff + i + 7],
                        ]);
                        tmp[i..i + 8].copy_from_slice(&v.to_ne_bytes());
                    }
                    i += s;
                }
                regs[doff..doff + n].copy_from_slice(&tmp[..n]);
                zero_pad_reg_word(&mut regs, doff, n);
            }
        }
    }
    RuleVerdict::Continue
}

fn eval_base_chain(snap: &NsNftSnapshot, base_idx: usize, pkt: &NftPacket<'_>) -> NftVerdict {
    let chains = snap.chains.as_slice();
    let base_policy = chains[base_idx].policy;

    let mut stack: [(usize, usize); MAX_NFT_JUMP_DEPTH] = [(0, 0); MAX_NFT_JUMP_DEPTH];
    let mut sp = 0usize;
    let mut cur_chain = base_idx;
    let mut cur_rule = 0usize;
    let mut steps = 0usize;

    loop {
        if steps >= MAX_NFT_EVAL_STEPS {
            return NftVerdict::Drop;
        }
        let rules = chains[cur_chain].rules.as_slice();
        if cur_rule >= rules.len() {
            if sp == 0 {
                return if base_policy == NF_DROP {
                    NftVerdict::Drop
                } else {
                    NftVerdict::Accept
                };
            }
            sp -= 1;
            let (ret_chain, ret_rule) = stack[sp];
            cur_chain = ret_chain;
            cur_rule = ret_rule;
            continue;
        }
        steps += 1;
        match eval_rule(&rules[cur_rule], pkt) {
            RuleVerdict::Continue | RuleVerdict::Break => {
                cur_rule += 1;
            }
            RuleVerdict::Accept => return NftVerdict::Accept,
            RuleVerdict::Drop => return NftVerdict::Drop,
            RuleVerdict::Reject {
                reject_type,
                icmp_code,
            } => {
                return NftVerdict::Reject {
                    reject_type,
                    icmp_code,
                };
            }
            RuleVerdict::Return => {
                if sp == 0 {
                    return if base_policy == NF_DROP {
                        NftVerdict::Drop
                    } else {
                        NftVerdict::Accept
                    };
                }
                sp -= 1;
                let (ret_chain, ret_rule) = stack[sp];
                cur_chain = ret_chain;
                cur_rule = ret_rule;
            }
            RuleVerdict::Jump(target) => {
                if target >= chains.len() || sp >= MAX_NFT_JUMP_DEPTH {
                    return NftVerdict::Drop;
                }
                stack[sp] = (cur_chain, cur_rule + 1);
                sp += 1;
                cur_chain = target;
                cur_rule = 0;
            }
            RuleVerdict::Goto(target) => {
                if target >= chains.len() {
                    return NftVerdict::Drop;
                }
                cur_chain = target;
                cur_rule = 0;
            }
        }
    }
}

/// Evaluate all active `nf_tables` base chains attached to `hook` in `ns_id`.
///
/// Base chains are evaluated in ascending `(priority, handle)` order; `Accept`
/// in one base chain proceeds to the next base chain at the same hook, while
/// `Drop` or `Reject` immediately terminates hook evaluation.
pub fn evaluate_hook(ns_id: u64, hook: u32, pkt: &NftPacket<'_>) -> NftVerdict {
    if !has_active_hooks() {
        return NftVerdict::Accept;
    }
    let h = hook as usize;
    if h >= NF_INET_NUMHOOKS {
        return NftVerdict::Accept;
    }
    let Some(snap) = ({ NFT_DATAPATH.read().get(&ns_id).cloned() }) else {
        return NftVerdict::Accept;
    };
    let hook_chains = snap.hooks[h].as_slice();
    if hook_chains.is_empty() {
        return NftVerdict::Accept;
    }
    let chains = snap.chains.as_slice();
    for &chain_idx in hook_chains {
        if !family_matches(chains[chain_idx].family, pkt.family) {
            continue;
        }
        match eval_base_chain(&snap, chain_idx, pkt) {
            NftVerdict::Accept => continue,
            verdict @ (NftVerdict::Drop | NftVerdict::Reject { .. }) => return verdict,
        }
    }
    NftVerdict::Accept
}

/// Convert `conntrack::CtDecision` into Linux `NF_CT_STATE_*_BIT` bitmask.
#[inline]
pub fn ct_decision_to_nft_bits(ct: Option<crate::conntrack::CtDecision>) -> u32 {
    match ct {
        Some(crate::conntrack::CtDecision::Invalid) => NF_CT_STATE_INVALID_BIT,
        Some(crate::conntrack::CtDecision::Established) => NF_CT_STATE_ESTABLISHED_BIT,
        Some(crate::conntrack::CtDecision::Related) => NF_CT_STATE_RELATED_BIT,
        Some(crate::conntrack::CtDecision::New) => NF_CT_STATE_NEW_BIT,
        None => 0,
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    fn put_nla(out: &mut Vec<u8>, ty: u16, val: &[u8]) {
        let len = (4 + val.len()) as u16;
        out.extend_from_slice(&len.to_ne_bytes());
        out.extend_from_slice(&ty.to_ne_bytes());
        out.extend_from_slice(val);
        while out.len() % 4 != 0 {
            out.push(0);
        }
    }

    fn wrap_expr(name: &str, data: &[u8]) -> Vec<u8> {
        let mut inner = Vec::new();
        let mut name_z = Vec::from(name.as_bytes());
        name_z.push(0);
        put_nla(&mut inner, NFTA_EXPR_NAME, &name_z);
        put_nla(&mut inner, NFTA_EXPR_DATA | 0x8000, data);
        let mut elem = Vec::new();
        put_nla(&mut elem, NFTA_LIST_ELEM | 0x8000, &inner);
        elem
    }

    fn expr_payload(dreg: u32, base: u32, offset: u32, len: u32) -> Vec<u8> {
        let mut d = Vec::new();
        put_nla(&mut d, NFTA_PAYLOAD_DREG, &dreg.to_be_bytes());
        put_nla(&mut d, NFTA_PAYLOAD_BASE, &base.to_be_bytes());
        put_nla(&mut d, NFTA_PAYLOAD_OFFSET, &offset.to_be_bytes());
        put_nla(&mut d, NFTA_PAYLOAD_LEN, &len.to_be_bytes());
        wrap_expr("payload", &d)
    }

    fn expr_meta(dreg: u32, key: u32) -> Vec<u8> {
        let mut d = Vec::new();
        put_nla(&mut d, NFTA_META_DREG, &dreg.to_be_bytes());
        put_nla(&mut d, NFTA_META_KEY, &key.to_be_bytes());
        wrap_expr("meta", &d)
    }

    fn expr_bitwise(sreg: u32, dreg: u32, mask: &[u8], xor: &[u8]) -> Vec<u8> {
        let mut d = Vec::new();
        put_nla(&mut d, NFTA_BITWISE_SREG, &sreg.to_be_bytes());
        put_nla(&mut d, NFTA_BITWISE_DREG, &dreg.to_be_bytes());
        put_nla(&mut d, NFTA_BITWISE_LEN, &(mask.len() as u32).to_be_bytes());
        let mut mv = Vec::new();
        put_nla(&mut mv, NFTA_DATA_VALUE, mask);
        put_nla(&mut d, NFTA_BITWISE_MASK | 0x8000, &mv);
        let mut xv = Vec::new();
        put_nla(&mut xv, NFTA_DATA_VALUE, xor);
        put_nla(&mut d, NFTA_BITWISE_XOR | 0x8000, &xv);
        wrap_expr("bitwise", &d)
    }

    fn expr_cmp(sreg: u32, op: u32, val: &[u8]) -> Vec<u8> {
        let mut d = Vec::new();
        put_nla(&mut d, NFTA_CMP_SREG, &sreg.to_be_bytes());
        put_nla(&mut d, NFTA_CMP_OP, &op.to_be_bytes());
        let mut dv = Vec::new();
        put_nla(&mut dv, NFTA_DATA_VALUE, val);
        put_nla(&mut d, NFTA_CMP_DATA | 0x8000, &dv);
        wrap_expr("cmp", &d)
    }

    fn expr_counter() -> Vec<u8> {
        let mut d = Vec::new();
        put_nla(&mut d, NFTA_COUNTER_PACKETS, &0u64.to_be_bytes());
        put_nla(&mut d, NFTA_COUNTER_BYTES, &0u64.to_be_bytes());
        wrap_expr("counter", &d)
    }

    fn expr_verdict(code: i32, chain: Option<&str>) -> Vec<u8> {
        let mut v = Vec::new();
        put_nla(&mut v, NFTA_VERDICT_CODE, &(code as u32).to_be_bytes());
        if let Some(c) = chain {
            let mut cz = Vec::from(c.as_bytes());
            cz.push(0);
            put_nla(&mut v, NFTA_VERDICT_CHAIN, &cz);
        }
        let mut dv = Vec::new();
        put_nla(&mut dv, NFTA_DATA_VERDICT | 0x8000, &v);
        let mut d = Vec::new();
        put_nla(&mut d, NFTA_IMMEDIATE_DREG, &NFT_REG_VERDICT.to_be_bytes());
        put_nla(&mut d, NFTA_IMMEDIATE_DATA | 0x8000, &dv);
        wrap_expr("immediate", &d)
    }

    #[test]
    fn nftables_vm_cidr_dport_counter_jump_and_dormant_table() {
        mm::publish_heap_budgets();
        let ns_id = 91_001u64;
        remove_ns(ns_id);

        // Rule 1 in base chain `input`: match IPv4 + src 10.0.0.0/24 -> jump to `block_ports`.
        let mut r1 = Vec::new();
        r1.extend_from_slice(&expr_meta(NFT_REG_1, NFT_META_NFPROTO));
        r1.extend_from_slice(&expr_cmp(NFT_REG_1, NFT_CMP_EQ, &[NFPROTO_IPV4]));
        r1.extend_from_slice(&expr_payload(NFT_REG_1, NFT_PAYLOAD_NETWORK_HEADER, 12, 4));
        r1.extend_from_slice(&expr_bitwise(
            NFT_REG_1,
            NFT_REG_1,
            &[255, 255, 255, 0],
            &[0, 0, 0, 0],
        ));
        r1.extend_from_slice(&expr_cmp(NFT_REG_1, NFT_CMP_EQ, &[10, 0, 0, 0]));
        r1.extend_from_slice(&expr_verdict(NFT_JUMP, Some("block_ports")));

        // Rule 2 in `block_ports`: match L4=TCP + dport == 8080 -> counter + DROP.
        let mut r2 = Vec::new();
        r2.extend_from_slice(&expr_meta(NFT_REG_1, NFT_META_L4PROTO));
        r2.extend_from_slice(&expr_cmp(NFT_REG_1, NFT_CMP_EQ, &[6]));
        r2.extend_from_slice(&expr_payload(NFT_REG_1, NFT_PAYLOAD_TRANSPORT_HEADER, 2, 2));
        r2.extend_from_slice(&expr_cmp(NFT_REG_1, NFT_CMP_EQ, &8080u16.to_be_bytes()));
        r2.extend_from_slice(&expr_counter());
        r2.extend_from_slice(&expr_verdict(NF_DROP as i32, None));

        let tables = [NftTableSpec {
            family: NFPROTO_INET,
            name: "filter",
            flags: 0,
        }];
        let chains = [
            NftChainSpec {
                family: NFPROTO_INET,
                table: "filter",
                name: "input",
                hook: Some((NF_INET_LOCAL_IN, 0)),
                policy: NF_ACCEPT,
                handle: 1,
            },
            NftChainSpec {
                family: NFPROTO_INET,
                table: "filter",
                name: "block_ports",
                hook: None,
                policy: NF_ACCEPT,
                handle: 2,
            },
        ];
        let rules = [
            NftRuleSpec {
                family: NFPROTO_INET,
                table: "filter",
                chain: "input",
                handle: 10,
                expressions: &r1,
            },
            NftRuleSpec {
                family: NFPROTO_INET,
                table: "filter",
                chain: "block_ports",
                handle: 11,
                expressions: &r2,
            },
        ];
        sync_namespace(ns_id, &tables, &chains, &rules).expect("sync nft");
        assert!(has_active_hooks());

        // Craft a minimal 40-byte IPv4+TCP packet: src=10.0.0.42 -> dst=10.0.0.1:8080.
        let mut pkt_drop = [0u8; 40];
        pkt_drop[0] = 0x45;
        pkt_drop[9] = 6; // TCP
        pkt_drop[12..16].copy_from_slice(&[10, 0, 0, 42]);
        pkt_drop[16..20].copy_from_slice(&[10, 0, 0, 1]);
        pkt_drop[20..22].copy_from_slice(&12345u16.to_be_bytes());
        pkt_drop[22..24].copy_from_slice(&8080u16.to_be_bytes());

        let meta_drop = NftPacket {
            family: NFPROTO_IPV4,
            l3_hdr: &pkt_drop[..20],
            l4: &pkt_drop[20..],
            ll: &[],
            l4_proto: 6,
            iif: 2,
            oif: 0,
            iifname: "eth0",
            oifname: "",
            mark: 0,
            ct_state_bits: NF_CT_STATE_NEW_BIT,
        };
        assert_eq!(
            evaluate_hook(ns_id, NF_INET_LOCAL_IN, &meta_drop),
            NftVerdict::Drop
        );
        assert_eq!(read_rule_counter(ns_id, 11), Some((1, 40)));

        // Non-matching port (443) returns from `block_ports` and accepts via base policy.
        let mut pkt_ok = pkt_drop;
        pkt_ok[22..24].copy_from_slice(&443u16.to_be_bytes());
        let meta_ok = NftPacket {
            l3_hdr: &pkt_ok[..20],
            l4: &pkt_ok[20..],
            ..meta_drop
        };
        assert_eq!(
            evaluate_hook(ns_id, NF_INET_LOCAL_IN, &meta_ok),
            NftVerdict::Accept
        );
        assert_eq!(read_rule_counter(ns_id, 11), Some((1, 40)));

        // Re-syncing preserves live counter (1, 40) and dormant table disables filtering.
        let dormant_tables = [NftTableSpec {
            family: NFPROTO_INET,
            name: "filter",
            flags: NFT_TABLE_F_DORMANT,
        }];
        sync_namespace(ns_id, &dormant_tables, &chains, &rules).expect("sync dormant");
        assert_eq!(read_rule_counter(ns_id, 11), Some((1, 40)));
        assert_eq!(
            evaluate_hook(ns_id, NF_INET_LOCAL_IN, &meta_drop),
            NftVerdict::Accept
        );

        remove_ns(ns_id);
    }

    #[test]
    fn nftables_rejects_jump_cycles_and_supports_large_split_packets_and_multi_counters() {
        mm::publish_heap_budgets();
        let ns_id = 91_002u64;
        remove_ns(ns_id);

        // 1. Cyclic JUMP graph (`a -> b -> a`) MUST fail with `NftError::Loop`.
        let tables = [NftTableSpec {
            family: NFPROTO_INET,
            name: "t",
            flags: 0,
        }];
        let chains = [
            NftChainSpec {
                family: NFPROTO_INET,
                table: "t",
                name: "in",
                hook: Some((NF_INET_LOCAL_IN, 0)),
                policy: NF_ACCEPT,
                handle: 1,
            },
            NftChainSpec {
                family: NFPROTO_INET,
                table: "t",
                name: "a",
                hook: None,
                policy: NF_ACCEPT,
                handle: 2,
            },
            NftChainSpec {
                family: NFPROTO_INET,
                table: "t",
                name: "b",
                hook: None,
                policy: NF_ACCEPT,
                handle: 3,
            },
        ];
        let j_a = expr_verdict(NFT_JUMP, Some("a"));
        let j_b = expr_verdict(NFT_JUMP, Some("b"));
        let cyclic_rules = [
            NftRuleSpec {
                family: NFPROTO_INET,
                table: "t",
                chain: "in",
                handle: 10,
                expressions: &j_a,
            },
            NftRuleSpec {
                family: NFPROTO_INET,
                table: "t",
                chain: "a",
                handle: 11,
                expressions: &j_b,
            },
            NftRuleSpec {
                family: NFPROTO_INET,
                table: "t",
                chain: "b",
                handle: 12,
                expressions: &j_a,
            },
        ];
        assert_eq!(
            sync_namespace(ns_id, &tables, &chains, &cyclic_rules),
            Err(NftError::Loop)
        );

        // 2. Large split packet (>120 bytes), deep L4 offset (100), and dual counters.
        let mut r_big = Vec::new();
        r_big.extend_from_slice(&expr_counter());
        r_big.extend_from_slice(&expr_payload(
            NFT_REG_1,
            NFT_PAYLOAD_TRANSPORT_HEADER,
            100,
            4,
        ));
        r_big.extend_from_slice(&expr_cmp(NFT_REG_1, NFT_CMP_EQ, b"MAGI"));
        r_big.extend_from_slice(&expr_counter());
        r_big.extend_from_slice(&expr_verdict(NF_DROP as i32, None));
        let rules = [NftRuleSpec {
            family: NFPROTO_INET,
            table: "t",
            chain: "in",
            handle: 20,
            expressions: &r_big,
        }];
        sync_namespace(ns_id, &tables, &chains[..1], &rules).expect("sync big");

        let l3_hdr = [0u8; 20];
        let mut l4_match = [0u8; 120];
        l4_match[100..104].copy_from_slice(b"MAGI");
        let pkt_match = NftPacket {
            family: NFPROTO_IPV4,
            l3_hdr: &l3_hdr,
            l4: &l4_match,
            ll: &[],
            l4_proto: 17,
            iif: 2,
            oif: 0,
            iifname: "eth0",
            oifname: "",
            mark: 0,
            ct_state_bits: 0,
        };
        assert_eq!(
            evaluate_hook(ns_id, NF_INET_LOCAL_IN, &pkt_match),
            NftVerdict::Drop
        );

        let l4_miss = [0u8; 120];
        let pkt_miss = NftPacket {
            l4: &l4_miss,
            ..pkt_match
        };
        assert_eq!(
            evaluate_hook(ns_id, NF_INET_LOCAL_IN, &pkt_miss),
            NftVerdict::Accept
        );

        let mut cbuf = [(0u64, 0u64); 4];
        assert_eq!(read_rule_counters(ns_id, 20, &mut cbuf), 2);
        // First counter saw both 140-byte packets; second counter saw only the matching one.
        assert_eq!(cbuf[0], (2, 280));
        assert_eq!(cbuf[1], (1, 140));

        // Re-sync preserves BOTH counters independently.
        sync_namespace(ns_id, &tables, &chains[..1], &rules).expect("resync big");
        assert_eq!(read_rule_counters(ns_id, 20, &mut cbuf), 2);
        assert_eq!(cbuf[0], (2, 280));
        assert_eq!(cbuf[1], (1, 140));

        // 3. O(V+E) diamond DAG (15 levels x 4 parallel edges per chain = 4^14 paths)
        //    must validate instantaneously without exponential blowup.
        let mut dag_chains = Vec::new();
        let mut dag_rules = Vec::new();
        let names: [&str; 15] = [
            "d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11", "d12", "d13",
            "d14",
        ];
        for (i, &nm) in names.iter().enumerate() {
            dag_chains.push(NftChainSpec {
                family: NFPROTO_INET,
                table: "t",
                name: nm,
                hook: if i == 0 {
                    Some((NF_INET_LOCAL_IN, 0))
                } else {
                    None
                },
                policy: NF_ACCEPT,
                handle: 100 + i as u64,
            });
        }
        let mut jump_exprs = Vec::new();
        for &nm in &names[1..] {
            jump_exprs.push(expr_verdict(NFT_JUMP, Some(nm)));
        }
        let mut rhandle = 200u64;
        for i in 0..14 {
            for _ in 0..4 {
                dag_rules.push(NftRuleSpec {
                    family: NFPROTO_INET,
                    table: "t",
                    chain: names[i],
                    handle: rhandle,
                    expressions: &jump_exprs[i],
                });
                rhandle += 1;
            }
        }
        sync_namespace(ns_id, &tables, &dag_chains, &dag_rules).expect("diamond DAG O(V+E)");

        // Adding a 16th level (depth == 16 == MAX_NFT_JUMP_DEPTH) must fail with Loop.
        dag_chains.push(NftChainSpec {
            family: NFPROTO_INET,
            table: "t",
            name: "d15",
            hook: None,
            policy: NF_ACCEPT,
            handle: 115,
        });
        let j15 = expr_verdict(NFT_JUMP, Some("d15"));
        dag_rules.push(NftRuleSpec {
            family: NFPROTO_INET,
            table: "t",
            chain: "d14",
            handle: rhandle,
            expressions: &j15,
        });
        let j16 = expr_verdict(NFT_JUMP, Some("d16"));
        dag_chains.push(NftChainSpec {
            family: NFPROTO_INET,
            table: "t",
            name: "d16",
            hook: None,
            policy: NF_ACCEPT,
            handle: 116,
        });
        dag_rules.push(NftRuleSpec {
            family: NFPROTO_INET,
            table: "t",
            chain: "d15",
            handle: rhandle + 1,
            expressions: &j16,
        });
        assert_eq!(
            sync_namespace(ns_id, &tables, &dag_chains, &dag_rules),
            Err(NftError::Loop)
        );

        // 4. Absent iif/oif in `meta` must break out of the rule (`NFT_BREAK`) rather
        //    than comparing `0 != <idx>` or `"" != <name>` as true.
        let mut r_iifname_neq = Vec::new();
        r_iifname_neq.extend_from_slice(&expr_meta(NFT_REG_1, NFT_META_IIFNAME));
        let mut lo_name = [0u8; 16];
        lo_name[..2].copy_from_slice(b"lo");
        r_iifname_neq.extend_from_slice(&expr_cmp(NFT_REG_1, NFT_CMP_NEQ, &lo_name));
        r_iifname_neq.extend_from_slice(&expr_verdict(NF_DROP as i32, None));

        let mut r_oif_neq = Vec::new();
        r_oif_neq.extend_from_slice(&expr_meta(NFT_REG_1, NFT_META_OIF));
        r_oif_neq.extend_from_slice(&expr_cmp(NFT_REG_1, NFT_CMP_NEQ, &2u32.to_ne_bytes()));
        r_oif_neq.extend_from_slice(&expr_verdict(NF_DROP as i32, None));

        let meta_chains = [
            NftChainSpec {
                family: NFPROTO_INET,
                table: "t",
                name: "out",
                hook: Some((NF_INET_LOCAL_OUT, 0)),
                policy: NF_ACCEPT,
                handle: 300,
            },
            NftChainSpec {
                family: NFPROTO_INET,
                table: "t",
                name: "in_oif",
                hook: Some((NF_INET_LOCAL_IN, 0)),
                policy: NF_ACCEPT,
                handle: 301,
            },
        ];
        let meta_rules = [
            NftRuleSpec {
                family: NFPROTO_INET,
                table: "t",
                chain: "out",
                handle: 310,
                expressions: &r_iifname_neq,
            },
            NftRuleSpec {
                family: NFPROTO_INET,
                table: "t",
                chain: "in_oif",
                handle: 311,
                expressions: &r_oif_neq,
            },
        ];
        sync_namespace(ns_id, &tables, &meta_chains, &meta_rules).expect("sync meta break");
        let pkt_out = NftPacket {
            family: NFPROTO_IPV4,
            l3_hdr: &l3_hdr,
            l4: &l4_miss,
            ll: &[],
            l4_proto: 17,
            iif: 0,
            oif: 2,
            iifname: "",
            oifname: "eth0",
            mark: 0,
            ct_state_bits: 0,
        };
        assert_eq!(
            evaluate_hook(ns_id, NF_INET_LOCAL_OUT, &pkt_out),
            NftVerdict::Accept
        );
        let pkt_in = NftPacket {
            iif: 2,
            oif: 0,
            iifname: "eth0",
            oifname: "",
            ..pkt_out
        };
        assert_eq!(
            evaluate_hook(ns_id, NF_INET_LOCAL_IN, &pkt_in),
            NftVerdict::Accept
        );

        remove_ns(ns_id);
    }
}
