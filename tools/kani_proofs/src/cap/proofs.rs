//! Rules for the capability table.
//!
//! Most rules are inductive. They start from ANY table state that satisfies
//! `valid`, run one operation, and prove both the rule and that `valid` still
//! holds. Together with `a_new_table_is_valid` this covers operation sequences
//! of every length, for tables of up to `SLOTS` slots.
use super::*;

/// Slots in the symbolic table. Every rule is limited to tables of this size.
const SLOTS: usize = 3;
/// Slots for the rules that walk the whole table, which cost far more.
const WALK_SLOTS: usize = 2;
const MAX_GENERATION: u64 = 0x0000_FFFF_FFFF_FFFF;

#[derive(Clone, Copy)]
enum Kind {
    Endpoint,
    Socket,
    Namespace,
}

fn object_of(kind: Kind) -> CapObject {
    match kind {
        Kind::Endpoint => CapObject::Endpoint(kani::any()),
        Kind::Socket => CapObject::Socket(Socket::new(kani::any(), kani::any())),
        Kind::Namespace => CapObject::Namespace(NamespaceId(kani::any())),
    }
}

fn any_object() -> CapObject {
    object_of(match kani::any::<u8>() % 3 {
        0 => Kind::Endpoint,
        1 => Kind::Socket,
        _ => Kind::Namespace,
    })
}

fn any_entry() -> CapEntry {
    CapEntry {
        object: any_object(),
        rights: CapRights::from_bits_retain(kani::any()),
        flags: CapFlags::from_bits_retain(kani::any()),
        refcount: core::sync::atomic::AtomicUsize::new(kani::any()),
    }
}

/// Any entry of one fixed object kind.
fn entry_of(kind: Kind, flags: CapFlags) -> CapEntry {
    CapEntry {
        object: object_of(kind),
        rights: CapRights::from_bits_retain(kani::any()),
        flags,
        refcount: core::sync::atomic::AtomicUsize::new(kani::any()),
    }
}

/// Rights a slot adds to the ambient union: live and not path-only.
fn ambient(slot: &Option<CapSlot>) -> CapRights {
    match slot {
        Some(s) if !s.entry.flags.contains(CapFlags::O_PATH) && s.entry.refcount() > 0 => {
            s.entry.rights
        }
        _ => CapRights::empty(),
    }
}

/// The table invariant.
fn valid(t: &CapTableInner) -> bool {
    let len = t.slots.len();
    let mut ok =
        t.next_generation >= 1 && t.next_generation <= MAX_GENERATION && t.free.capacity() >= len;
    let mut live = 0;
    let mut union = CapRights::empty();
    let mut i = 0;
    while i < len {
        if let Some(slot) = &t.slots[i] {
            live += 1;
            // Every published generation was issued by this table's counter.
            ok &= slot.generation >= 1 && slot.generation < t.next_generation;
        }
        union |= ambient(&t.slots[i]);
        i += 1;
    }
    let mut a = 0;
    while a < SLOTS + 1 {
        if a < t.free.len() {
            let index = t.free[a] as usize;
            // The free list names vacant slots, each at most once.
            ok &= index < len && t.slots[index].is_none();
            let mut b = 0;
            while b < a {
                ok &= t.free[b] != t.free[a];
                b += 1;
            }
        }
        a += 1;
    }
    ok &= t.free.len() <= SLOTS + 1;
    // Each slot is exactly one of live, free or reserved.
    ok &= live + t.free.len() + t.reserved_allocations == len;
    ok && (t.ambient_rights_dirty || t.ambient_rights_union == union)
}

/// Any valid table with `SLOTS` slots, `free_len` of them on the free list.
///
/// The count is concrete so that each case is a separate, much smaller proof.
/// Which slots are free, live or reserved, and in what order, stays symbolic.
fn any_table(free_len: usize) -> CapTableInner {
    let mut slots = Vec::with_capacity(SLOTS);
    for _ in 0..SLOTS {
        slots.push(if kani::any() {
            Some(CapSlot {
                generation: kani::any(),
                entry: any_entry(),
            })
        } else {
            None
        });
    }
    any_table_with(slots, free_len)
}

/// Any valid table where `live` says which slots are occupied, all by `kind`.
///
/// A symbolic occupancy or kind makes Kani explore the destructor of every
/// `CapObject` variant for every slot, so the costly rules fix both and prove
/// each combination separately.
fn any_table_shaped<const N: usize>(live: [bool; N], kind: Kind, free_len: usize) -> CapTableInner {
    any_table_with(shaped_slots(live, kind, N), free_len)
}

fn shaped_slots<const N: usize>(
    live: [bool; N],
    kind: Kind,
    capacity: usize,
) -> Vec<Option<CapSlot>> {
    let mut slots = Vec::with_capacity(capacity);
    for occupied in live {
        slots.push(if occupied {
            Some(CapSlot {
                generation: kani::any(),
                entry: entry_of(kind, CapFlags::from_bits_retain(kani::any())),
            })
        } else {
            None
        });
    }
    slots
}

/// Any valid table with these slots. Neither vector has spare capacity, which
/// only `growth_is_all_or_nothing` depends on.
fn any_table_with(slots: Vec<Option<CapSlot>>, free_len: usize) -> CapTableInner {
    let len = slots.len();
    let mut free = Vec::with_capacity(len);
    for _ in 0..free_len {
        free.push(kani::any());
    }
    let table = CapTableInner {
        slots,
        free,
        slots_charge: None,
        free_charge: None,
        next_generation: kani::any(),
        reserved_allocations: kani::any(),
        ambient_rights_union: CapRights::from_bits_retain(kani::any()),
        ambient_rights_dirty: kani::any(),
    };
    kani::assume(table.reserved_allocations <= len);
    kani::assume(valid(&table));
    table
}

/// Prove `$rule(n)` separately for every listed free-list length `n`.
macro_rules! prove_for_free_slots {
    ($rule:ident: $($case:ident = $n:literal),+) => {
        mod $rule {
            $(
                #[kani::proof]
                #[kani::unwind(6)]
                fn $case() {
                    super::$rule($n);
                }
            )+
        }
    };
}

/// Prove `$rule(live, free_len)` for every shape of a `WALK_SLOTS` table.
macro_rules! prove_for_shapes {
    ($rule:ident) => {
        prove_for_shapes!($rule:
            none_free0 = [false, false], 0; none_free1 = [false, false], 1;
            none_free2 = [false, false], 2;
            first_free0 = [true, false], 0; first_free1 = [true, false], 1;
            second_free0 = [false, true], 0; second_free1 = [false, true], 1;
            both_free0 = [true, true], 0);
    };
    ($rule:ident: $($case:ident = $live:expr, $n:literal);+) => {
        mod $rule {
            $(
                #[kani::proof]
                #[kani::unwind(6)]
                fn $case() {
                    super::$rule($live, $n);
                }
            )+
        }
    };
}

/// What a holder can observe about one capability.
#[derive(Clone, Copy, PartialEq)]
struct Seen {
    object: (u8, u64, u64),
    rights: CapRights,
    flags: CapFlags,
    count: usize,
}

fn seen(entry: &CapEntry) -> Seen {
    let object = match &entry.object {
        CapObject::Endpoint(id) => (0, *id, 0),
        CapObject::Socket(socket) => (1, socket.socket_id, socket.net_ns_id),
        CapObject::Namespace(id) => (2, id.0, 0),
        _ => unreachable!("no rule makes another kind"),
    };
    Seen {
        object,
        rights: entry.rights,
        flags: entry.flags,
        count: entry.refcount(),
    }
}

/// What `id` stands for, if anything. A closed capability has count 0.
///
/// Most rules compare this before and after, for ANY id. That covers the
/// capability an operation is about, every other one, and every stale id.
fn observe(t: &CapTableInner, id: CapId) -> Option<Seen> {
    t.lookup_including_zero_refcount(id).ok().map(seen)
}

#[kani::proof]
#[kani::unwind(6)]
fn a_new_table_is_valid() {
    let table = CapTableInner::with_capacity(SLOTS);
    assert!(valid(&table));
    core::mem::forget(table);
}

#[kani::proof]
#[kani::unwind(6)]
fn a_new_charged_table_is_valid() {
    mm::assume_admitted();
    let result = CapTableInner::try_with_capacity(SLOTS);
    if let Ok(table) = &result {
        assert!(valid(table));
    }
    core::mem::forget(result);
}

/// Rule 1: a revoked capability never works again.
fn revoke_kills_the_id(free_len: usize) {
    let mut t = any_table(free_len);
    let (revoked, id) = (CapId(kani::any()), CapId(kani::any()));
    let known = observe(&t, revoked).is_some();
    let before = observe(&t, id);
    let result = t.revoke_retaining_capacity(revoked);
    assert_eq!(result.is_ok(), known);
    assert!(observe(&t, id) == if id == revoked { None } else { before });
    assert!(valid(&t));
    core::mem::forget(result);
    core::mem::forget(t);
}
prove_for_free_slots!(revoke_kills_the_id: free0 = 0, free1 = 1, free2 = 2, free3 = 3);

/// Rule 1, continued: reusing the slot does not bring an old id back.
fn allocate_never_revives_an_old_id(free_len: usize) {
    let mut t = any_table(free_len);
    let id = CapId(kani::any());
    let before = observe(&t, id);
    let unissued = t.next_generation;
    let entry = any_entry();
    let expected = seen(&entry);
    match t.allocate(entry) {
        Ok(new) if new == id => {
            assert!(new.generation() >= unissued);
            assert!(observe(&t, id) == Some(expected));
        }
        _ => assert!(observe(&t, id) == before),
    }
    assert!(valid(&t));
    core::mem::forget(t);
}
prove_for_free_slots!(allocate_never_revives_an_old_id: free1 = 1, free2 = 2, free3 = 3);

/// Rules 2 and 3: delegation never adds rights, drops a restriction flag or
/// reaches another object.
///
/// The new slot comes from the free list; `growth_is_all_or_nothing` covers a
/// table that must grow first.
fn delegation_only_restricts(live: [bool; SLOTS], kind: Kind) {
    let vacant = live.iter().filter(|live| !**live).count();
    let mut t = any_table_shaped(live, kind, vacant);
    let (source, id) = (CapId(kani::any()), CapId(kani::any()));
    let mask = CapRights::from_bits_retain(kani::any());
    let flags = CapFlags::from_bits_retain(kani::any());
    let from = observe(&t, source);
    let before = observe(&t, id);
    match t.delegate(source, mask, flags) {
        Ok(new) if new == id => {
            let from = from.unwrap();
            assert!(from.count > 0);
            assert!(!from.flags.contains(CapFlags::NOXFER));
            assert!(!matches!(kind, Kind::Namespace));
            let made = observe(&t, new).unwrap();
            assert!(made.object == from.object);
            assert!(from.rights.contains(made.rights));
            assert!(mask.contains(made.rights));
            assert!(made.flags.contains(from.flags | flags));
            assert!(made.count == 1);
            assert!(before.is_none());
        }
        _ => assert!(observe(&t, id) == before),
    }
    assert!(valid(&t));
    core::mem::forget(t);
}

mod delegation_only_restricts {
    use super::*;
    macro_rules! delegation {
        ($($case:ident = $live:expr, $kind:ident;)+) => {$(
            #[kani::proof]
            #[kani::unwind(6)]
            fn $case() {
                super::delegation_only_restricts($live, Kind::$kind);
            }
        )+};
    }
    delegation! {
        endpoint_1 = [true, false, false], Endpoint;
        endpoint_2 = [true, true, false], Endpoint;
        socket_1 = [true, false, false], Socket;
        socket_2 = [true, true, false], Socket;
        namespace_1 = [true, false, false], Namespace;
        namespace_2 = [true, true, false], Namespace;
    }
}

fn shared(inner: CapTableInner) -> CapTable {
    CapTable {
        inner: Mutex::new(inner),
        _arc_charge: None,
    }
}

/// Rule 4: a reserved identity is new, and stays invisible until installed.
fn reservation_is_invisible(free_len: usize) {
    let mut t = any_table(free_len);
    let id = CapId(kani::any());
    let before = observe(&t, id);
    let unissued = t.next_generation;
    if let Ok((_, generation)) = t.reserve_allocation() {
        assert!(generation >= unissued);
    }
    assert!(observe(&t, id) == before);
    assert!(valid(&t));
    core::mem::forget(t);
}
prove_for_free_slots!(reservation_is_invisible: free1 = 1, free2 = 2, free3 = 3);

/// Rule 4, continued: a new vector has the room asked for, or the caller learns
/// that it was refused, whether by the ledger or by the allocator.
#[kani::proof]
fn a_vector_is_ready_or_refused() {
    let capacity: usize = kani::any();
    kani::assume(capacity <= MAX_CAP_SLOTS);
    let result = prepare_cap_vec::<u16>(capacity);
    assert!(result.is_err() == mm::refused());
    if let Ok(prepared) = &result {
        assert!(prepared.values.is_empty() && prepared.values.capacity() >= capacity);
    }
    core::mem::forget(result);
}

/// Every slot of the table. No lookup depends on anything else.
///
/// Growth moves the slots to a vector of 64. Comparing them all costs far less
/// there than `observe` with an arbitrary id.
fn contents(t: &CapTableInner) -> [Option<(u64, Seen)>; SLOTS] {
    let mut all = [None; SLOTS];
    let mut i = 0;
    while i < SLOTS {
        if let Some(slot) = &t.slots[i] {
            all[i] = Some((slot.generation, seen(&slot.entry)));
        }
        i += 1;
    }
    all
}

/// Rule 4 with no free slot, so the table must grow. Any refusal leaves the
/// table as it was. `prepare_cap_vec` cannot reach the table, so it does not
/// matter here which of its steps refuses.
///
/// Growth asks for the slots and the free list, first at the preferred size
/// and, if either is refused, once more at the exact size. It asks for neither
/// if that vector has `room` (spare capacity) already.
fn growth_is_all_or_nothing(live: [bool; SLOTS], room: [usize; 2], answers: &[bool], grows: bool) {
    mm::script(answers);
    let slots = shaped_slots(live, Kind::Endpoint, SLOTS + room[0]);
    let mut t = any_table_with(slots, 0);
    if room[1] > 0 {
        t.free = Vec::with_capacity(SLOTS + room[1]);
    }
    let before = contents(&t);
    let (unissued, reserved) = (t.next_generation, t.reserved_allocations);
    kani::assume(unissued < MAX_GENERATION);
    let result = t.reserve_allocation();
    assert!(mm::script_finished());
    assert_eq!(result.is_ok(), grows);
    if let Ok((index, generation)) = result {
        assert!(index as usize == SLOTS && generation >= unissued);
        assert!(t.slots.len() == SLOTS + 1 && t.slots[SLOTS].is_none());
    } else {
        assert!(t.slots.len() == SLOTS);
        assert!(t.next_generation == unissued && t.reserved_allocations == reserved);
    }
    assert!(contents(&t) == before);
    assert!(valid(&t));
    core::mem::forget(t);
}

mod growth_is_all_or_nothing {
    use super::*;
    const Y: bool = true;
    const N: bool = false;
    macro_rules! growth {
        ($($case:ident = $live:expr, $room:expr, [$($answer:expr),*] => $grows:literal;)+) => {$(
            #[kani::proof]
            #[kani::unwind(6)]
            fn $case() {
                super::growth_is_all_or_nothing($live, $room, &[$($answer),*], $grows);
            }
        )+};
    }
    // Every reachable sequence of answers, with a full table.
    growth! {
        full_yy = [Y, Y, Y], [0, 0], [Y, Y] => true;
        full_nyy = [Y, Y, Y], [0, 0], [N, Y, Y] => true;
        full_ynyy = [Y, Y, Y], [0, 0], [Y, N, Y, Y] => true;
        full_nn = [Y, Y, Y], [0, 0], [N, N] => false;
        full_nyn = [Y, Y, Y], [0, 0], [N, Y, N] => false;
        full_ynn = [Y, Y, Y], [0, 0], [Y, N, N] => false;
        full_ynyn = [Y, Y, Y], [0, 0], [Y, N, Y, N] => false;
        // Some slots reserved rather than live.
        reserved_yy = [Y, N, N], [0, 0], [Y, Y] => true;
        reserved_ynyn = [Y, N, N], [0, 0], [Y, N, Y, N] => false;
        // Room in both vectors, as after an earlier growth, or in one.
        room = [Y, Y, Y], [1, 1], [] => true;
        room_reserved = [Y, N, N], [1, 1], [] => true;
        slots_room_y = [Y, Y, Y], [1, 0], [Y] => true;
        slots_room_ny = [Y, Y, Y], [1, 0], [N, Y] => true;
        slots_room_nn = [Y, Y, Y], [1, 0], [N, N] => false;
        free_room_y = [Y, Y, Y], [0, 1], [Y] => true;
        free_room_ny = [Y, Y, Y], [0, 1], [N, Y] => true;
        free_room_nn = [Y, Y, Y], [0, 1], [N, N] => false;
    }
}

/// Any identity that `reserve_allocation` handed out and that is still pending.
fn any_reservation(t: &CapTableInner) -> (u16, u64) {
    let (index, generation): (u16, u64) = (kani::any(), kani::any());
    kani::assume(t.reserved_allocations > 0);
    kani::assume((index as usize) < SLOTS && t.slots[index as usize].is_none());
    kani::assume(!t.free.contains(&index));
    kani::assume(generation >= 1 && generation < t.next_generation);
    (index, generation)
}

/// Rule 5: installing publishes exactly the reserved identity.
fn install_publishes_only_the_reservation(free_len: usize) {
    let mut t = any_table(free_len);
    let (index, generation) = any_reservation(&t);
    let id = CapId(kani::any());
    let before = observe(&t, id);
    let entry = any_entry();
    let expected = seen(&entry);
    let new = t.install_reserved(index, generation, entry);
    assert!(new == CapId::from_parts(index, generation));
    assert!(observe(&t, id) == if id == new { Some(expected) } else { before });
    assert!(valid(&t));
    core::mem::forget(t);
}
prove_for_free_slots!(install_publishes_only_the_reservation: free0 = 0, free1 = 1, free2 = 2);

/// Rule 6: cancelling a reservation returns the slot and publishes nothing.
fn cancel_publishes_nothing(free_len: usize) {
    let mut t = any_table(free_len);
    let (index, _) = any_reservation(&t);
    let id = CapId(kani::any());
    let before = observe(&t, id);
    t.cancel_reserved(index);
    assert!(observe(&t, id) == before);
    assert!(valid(&t));
    core::mem::forget(t);
}
prove_for_free_slots!(cancel_publishes_nothing: free0 = 0, free1 = 1, free2 = 2);

/// Rule 7: a new reference needs a live capability; zero is final.
fn increment_needs_a_live_id(free_len: usize) {
    let t = shared(any_table(free_len));
    let (target, id) = (CapId(kani::any()), CapId(kani::any()));
    let count = observe(&t.inner.lock(), target).map(|cap| cap.count);
    let before = observe(&t.inner.lock(), id);
    let result = t.increment_refcount(target);
    let live = matches!(count, Some(n) if n > 0 && n < usize::MAX);
    assert_eq!(result.is_ok(), live);
    let expected = match before {
        Some(cap) if live && id == target => Some(Seen {
            count: cap.count + 1,
            ..cap
        }),
        other => other,
    };
    assert!(observe(&t.inner.lock(), id) == expected);
    assert!(valid(&t.inner.lock()));
    core::mem::forget(t);
}
prove_for_free_slots!(increment_needs_a_live_id: free0 = 0, free1 = 1, free2 = 2);

/// Rule 8: closing revokes on the last reference, and only then.
fn last_close_revokes(free_len: usize) {
    let t = shared(any_table(free_len));
    let (closed, id) = (CapId(kani::any()), CapId(kani::any()));
    let count = observe(&t.inner.lock(), closed).map(|cap| cap.count);
    let before = observe(&t.inner.lock(), id);
    let result = t.decrement_refcount_or_revoke(closed);
    match count {
        None | Some(0) => assert!(result.is_err()),
        Some(1) => assert!(matches!(&result, Ok(Some(_)))),
        Some(_) => assert!(matches!(&result, Ok(None))),
    }
    let expected = match before {
        Some(cap) if id == closed && cap.count > 0 => (cap.count > 1).then(|| Seen {
            count: cap.count - 1,
            ..cap
        }),
        other => other,
    };
    assert!(observe(&t.inner.lock(), id) == expected);
    assert!(valid(&t.inner.lock()));
    core::mem::forget(result);
    core::mem::forget(t);
}
prove_for_free_slots!(last_close_revokes: free0 = 0, free1 = 1, free2 = 2);

/// Rule 9: the cached ambient check agrees with a full scan of the table.
fn ambient_check_is_exact(live: [bool; WALK_SLOTS], free_len: usize) {
    let inner = any_table_shaped(live, Kind::Endpoint, free_len);
    let required = CapRights::from_bits_retain(kani::any());
    let mut granted = false;
    for i in 0..WALK_SLOTS {
        if let Some(slot) = &inner.slots[i] {
            granted |= !slot.entry.flags.contains(CapFlags::O_PATH)
                && slot.entry.refcount() > 0
                && slot.entry.rights.contains(required);
        }
    }
    let t = shared(inner);
    assert_eq!(t.has_rights(required), granted);
    assert!(valid(&t.inner.lock()));
    core::mem::forget(t);
}
prove_for_shapes!(ambient_check_is_exact);

/// No CLOEXEC capability in the slots below `end`.
fn no_cloexec_below(t: &CapTableInner, end: usize) -> bool {
    let mut ok = true;
    let mut i = 0;
    while i < SLOTS {
        if i < end {
            if let Some(slot) = &t.slots[i] {
                ok &= !slot.entry.flags.contains(CapFlags::CLOEXEC);
            }
        }
        i += 1;
    }
    ok
}

/// Rule 10: `exec` removes every CLOEXEC capability and no other.
///
/// `apply_cloexec` repeats one step until it returns `None`. This proves the
/// loop invariant for that step, so it holds for any number of steps.
fn exec_step_removes_only_cloexec(free_len: usize) {
    let mut t = any_table(free_len);
    let mut cursor: usize = kani::any();
    kani::assume(cursor <= SLOTS && no_cloexec_below(&t, cursor));
    let start = cursor;
    let id = CapId(kani::any());
    let before = observe(&t, id);
    let removed = t.take_cloexec_slot_from(&mut cursor);
    let after = observe(&t, id);
    match &removed {
        Some(slot) => {
            assert!(slot.entry.flags.contains(CapFlags::CLOEXEC));
            assert!(cursor > start && cursor <= SLOTS);
            assert!(no_cloexec_below(&t, cursor));
            let gone = CapId::from_parts((cursor - 1) as u16, slot.generation);
            assert!(t.lookup_including_zero_refcount(gone).is_err());
            assert!(if id == gone {
                after.is_none()
            } else {
                after == before
            });
        }
        None => {
            assert!(no_cloexec_below(&t, SLOTS));
            assert!(after == before);
        }
    }
    assert!(valid(&t));
    core::mem::forget(removed);
    core::mem::forget(t);
}
prove_for_free_slots!(exec_step_removes_only_cloexec: free0 = 0, free1 = 1, free2 = 2);

/// Rule 11: the backing is reclaimed only when nothing is live or reserved.
fn reclaim_needs_an_unused_table(free_len: usize) {
    let mut t = any_table(free_len);
    let id = CapId(kani::any());
    let before = observe(&t, id);
    let generation = t.next_generation;
    let retired = t.take_reclaimable_backing();
    assert_eq!(retired.is_some(), free_len == SLOTS);
    assert!(observe(&t, id) == before);
    assert!(t.next_generation == generation);
    assert!(valid(&t));
    core::mem::forget(retired);
    core::mem::forget(t);
}
prove_for_free_slots!(reclaim_needs_an_unused_table: free0 = 0, free1 = 1, free2 = 2, free3 = 3);

/// Rule 12: `fork` copies a slot verbatim and leaves the original alone.
#[kani::proof]
#[kani::unwind(6)]
fn fork_copies_a_slot_verbatim() {
    let slot = CapSlot {
        generation: kani::any(),
        entry: any_entry(),
    };
    let before = seen(&slot.entry);
    let copy = slot.clone();
    assert!(copy.generation == slot.generation);
    assert!(seen(&copy.entry) == before && seen(&slot.entry) == before);
    core::mem::forget(copy);
    core::mem::forget(slot);
}

/// What the parent holds in one slot when it forks.
#[derive(Clone, Copy, PartialEq)]
enum Held {
    Vacant,
    /// A capability without CLOFORK.
    Kept,
    /// A capability with CLOFORK.
    Private,
}
use Held::{Kept, Private, Vacant};

/// Any parent table of this shape. Vacant slots count as reserved, which `fork`
/// must not copy either; the parent's free list plays no part in `fork`.
fn any_parent(held: [Held; WALK_SLOTS], kind: Kind) -> CapTable {
    let mut slots = Vec::with_capacity(WALK_SLOTS);
    for (index, held) in held.into_iter().enumerate() {
        slots.push(if held == Vacant {
            None
        } else {
            // Concrete, or every slot might be inherited and every size possible.
            // `only_clofork_stops_inheritance` covers the other flag values.
            let flags = if held == Private {
                CapFlags::CLOFORK
            } else if index == 0 {
                CapFlags::all().difference(CapFlags::CLOFORK)
            } else {
                // Without O_PATH, so that its rights count as ambient and
                // `valid` checks the child's cached union.
                CapFlags::CLOEXEC
            };
            Some(CapSlot {
                generation: kani::any(),
                entry: entry_of(kind, flags),
            })
        });
    }
    shared(any_table_with(slots, 0))
}

fn inherited(held: [Held; WALK_SLOTS], id: CapId) -> bool {
    let index = id.index() as usize;
    index < WALK_SLOTS && held[index] == Kept
}

/// Rule 13: of all flags, only CLOFORK decides whether a child inherits.
#[kani::proof]
fn only_clofork_stops_inheritance() {
    let entry = entry_of(Kind::Endpoint, CapFlags::from_bits_retain(kani::any()));
    assert!(entry.inherits_on_fork() != entry.flags.contains(CapFlags::CLOFORK));
    core::mem::forget(entry);
}

/// Rule 13, continued: the child inherits every capability without CLOFORK, under the same
/// id, and nothing else. If memory is refused it inherits nothing.
fn fork_inherits_exactly(held: [Held; WALK_SLOTS], kind: Kind, target: CapTable, answers: &[bool]) {
    mm::script(answers);
    let parent = any_parent(held, kind);
    let id = CapId(kani::any());
    let before = observe(&parent.inner.lock(), id);
    let result = parent.try_clone_into_empty_for_fork(&target, None);
    assert!(mm::script_finished());
    assert_eq!(result.is_ok(), answers.iter().all(|answer| *answer));
    {
        let (parent, child) = (parent.inner.lock(), target.inner.lock());
        assert!(observe(&parent, id) == before);
        assert!(valid(&parent) && valid(&child));
        assert!(child.reserved_allocations == 0);
        if result.is_ok() {
            assert!(observe(&child, id) == if inherited(held, id) { before } else { None });
            assert!(child.next_generation == parent.next_generation);
        } else {
            assert!(child.slots.is_empty());
        }
    }
    core::mem::forget(parent);
    core::mem::forget(target);
}

mod fork_inherits_exactly {
    use super::*;
    const Y: bool = true;
    const N: bool = false;
    fn fresh() -> CapTable {
        shared(CapTableInner::with_capacity(0))
    }
    /// The table of an exited process with room for `slots` capabilities.
    fn recycled(slots: usize) -> CapTable {
        let mut old = CapTableInner::with_capacity(slots);
        old.slots_charge = Some(mm::charge_of(1));
        old.free_charge = Some(mm::charge_of(1));
        old.next_generation = kani::any();
        let old = shared(old);
        old.clear_for_recycle(1, WALK_SLOTS);
        assert!(old.inner.lock().slots.capacity() == slots);
        old
    }
    macro_rules! fork {
        ($($case:ident = $held:expr, $kind:ident, $target:expr, [$($answer:expr),*];)+) => {$(
            #[kani::proof]
            #[kani::unwind(6)]
            fn $case() {
                super::fork_inherits_exactly($held, Kind::$kind, $target, &[$($answer),*]);
            }
        )+};
    }
    fork! {
        kept_kept = [Kept, Kept], Endpoint, fresh(), [Y, Y];
        kept_private = [Kept, Private], Endpoint, fresh(), [Y, Y];
        private_kept = [Private, Kept], Endpoint, fresh(), [Y, Y];
        vacant_kept = [Vacant, Kept], Endpoint, fresh(), [Y, Y];
        kept_vacant = [Kept, Vacant], Endpoint, fresh(), [Y, Y];
        private_private = [Private, Private], Endpoint, fresh(), [];
        socket = [Private, Kept], Socket, fresh(), [Y, Y];
        namespace = [Private, Kept], Namespace, fresh(), [Y, Y];
        refused_n = [Kept, Kept], Endpoint, fresh(), [N];
        refused_yn = [Kept, Kept], Endpoint, fresh(), [Y, N];
        // A recycled table is reused if it is large enough, else replaced.
        recycled_fits = [Private, Kept], Endpoint, recycled(2), [];
        recycled_small = [Private, Kept], Endpoint, recycled(1), [Y, Y];
        recycled_small_refused = [Private, Kept], Endpoint, recycled(1), [N];
    }
}

/// Rule 14: a file-backed capability gets the number of files the child really
/// has open for it, and is revoked if there are none. Others are left alone.
///
/// `counts` is any sorted list of two ids, whether or not the parent has them.
fn fork_counts_the_childs_files(held: [Held; WALK_SLOTS], kind: Kind) {
    mm::assume_admitted();
    let parent = any_parent(held, kind);
    let target = shared(CapTableInner::with_capacity(0));
    let counts: [(CapId, usize); 2] = [
        (CapId(kani::any()), kani::any()),
        (CapId(kani::any()), kani::any()),
    ];
    kani::assume(counts[0].0 < counts[1].0);
    let id = CapId(kani::any());
    let before = observe(&parent.inner.lock(), id);
    let files = match id {
        id if id == counts[0].0 => counts[0].1,
        id if id == counts[1].0 => counts[1].1,
        _ => 0,
    };
    let result = parent.try_clone_into_empty_for_fork(&target, Some(&counts));
    assert!(result.is_ok());
    let expected = match before {
        Some(_) if !inherited(held, id) => None,
        Some(cap) if matches!(kind, Kind::Socket) => (files > 0).then_some(Seen {
            count: files,
            ..cap
        }),
        other => other,
    };
    assert!(observe(&target.inner.lock(), id) == expected);
    assert!(observe(&parent.inner.lock(), id) == before);
    assert!(valid(&target.inner.lock()));
    core::mem::forget(parent);
    core::mem::forget(target);
}

mod fork_counts_the_childs_files {
    use super::*;
    macro_rules! counts {
        ($($case:ident = $held:expr, $kind:ident;)+) => {$(
            #[kani::proof]
            #[kani::unwind(6)]
            fn $case() {
                super::fork_counts_the_childs_files($held, Kind::$kind);
            }
        )+};
    }
    counts! {
        socket_kept_kept = [Kept, Kept], Socket;
        socket_private_kept = [Private, Kept], Socket;
        socket_kept_vacant = [Kept, Vacant], Socket;
        endpoint_kept_kept = [Kept, Kept], Endpoint;
        endpoint_private_kept = [Private, Kept], Endpoint;
    }
}

/// Rule 15: a table kept for reuse holds nothing of the process that exited.
fn recycling_clears_the_table(live: [bool; WALK_SLOTS], free_len: usize) {
    let mut old = any_table_shaped(live, Kind::Endpoint, free_len);
    old.slots_charge = Some(mm::charge_of(kani::any()));
    old.free_charge = Some(mm::charge_of(kani::any()));
    let table = shared(old);
    table.clear_for_recycle(kani::any(), kani::any());
    let inner = table.inner.lock();
    assert!(inner.slots.is_empty() && inner.free.is_empty());
    assert!(inner.reserved_allocations == 0);
    assert!(valid(&inner));
    core::mem::forget(inner);
    core::mem::forget(table);
}
prove_for_shapes!(recycling_clears_the_table);
