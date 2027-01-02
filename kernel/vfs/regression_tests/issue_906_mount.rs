// SPDX-License-Identifier: GPL-3.0-or-later

//! statmount and listmount must use the selected namespace or descriptor.
use super::tests::context_at;
use super::*;

fn fixture() -> Vfs {
    mm::publish_heap_budgets();
    let vfs = Vfs::new();
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/", RamFs::try_new().unwrap())
        .unwrap();
    vfs.create_trusted("/mnt", FileMode::directory(0o755))
        .unwrap();
    vfs
}

fn stat(
    vfs: &Vfs,
    ctx: &OperationContext,
    target: &MountQueryTarget,
    id: u64,
) -> Result<(u64, u64), SyscallError> {
    let mut out = [0u8; 512];
    const BASIC_AND_NS: u64 = 0x02 | 0x40;
    let len = vfs.statmount_query_with_context(ctx, target, id, BASIC_AND_NS, &mut out)?;
    assert_eq!(len, out.len());
    assert_eq!(
        u64::from_ne_bytes(out[8..16].try_into().unwrap()),
        BASIC_AND_NS
    );
    Ok((
        u64::from_ne_bytes(out[40..48].try_into().unwrap()),
        u64::from_ne_bytes(out[112..120].try_into().unwrap()),
    ))
}

#[test]
fn issue_906_namespace_fd_and_id_select_the_owned_table() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    let vfs = fixture();
    let owner =
        kernel_core::UserNamespace::new_child(kernel_core::ROOT_USER_NAMESPACE.clone()).unwrap();
    let child =
        MountNamespace::new_child_with_owner(ROOT_MNT_NAMESPACE.clone(), owner.clone()).unwrap();
    vfs.mount_in_namespace(&child, "/mnt", RamFs::try_new().unwrap())
        .unwrap();
    let child_id = child.id().raw();
    let mut admin = context_at(&vfs, "/", "/", 0);
    let mut sibling = context_at(&vfs, "/", "/", 0);
    sibling.set_user_namespace(Some(
        kernel_core::UserNamespace::new_child(kernel_core::ROOT_USER_NAMESPACE.clone()).unwrap(),
    ));
    let unprivileged = context_at(&vfs, "/", "/", 1000);
    let mut ids = [0u64; 8];
    let n = vfs
        .listmount_ns_with_context(&admin, u64::MAX, 0, false, &mut ids)
        .unwrap();
    assert_eq!(n, 1);
    let root_id = ids[0];
    let own_ns_id = ROOT_MNT_NAMESPACE.id().raw();
    let own_by_fd = MountQueryTarget::Namespace(ROOT_MNT_NAMESPACE.clone());
    let own_by_id = MountQueryTarget::NamespaceId(own_ns_id);
    for own_target in [&own_by_fd, &own_by_id] {
        assert_eq!(
            vfs.listmount_query_with_context(
                &unprivileged,
                own_target,
                u64::MAX,
                0,
                false,
                &mut ids
            ),
            Ok(1)
        );
        assert_eq!(ids[0], root_id);
        assert_eq!(
            stat(&vfs, &unprivileged, own_target, root_id),
            Ok((root_id, own_ns_id))
        );
    }
    let by_id = MountQueryTarget::NamespaceId(child_id);
    let by_fd = MountQueryTarget::Namespace(child.clone());
    for target in [&by_fd, &by_id] {
        let n = vfs
            .listmount_query_with_context(&admin, target, u64::MAX, 0, true, &mut ids)
            .unwrap();
        assert_eq!(n, 2);
        assert_eq!(ids[1], root_id);
        let child_mount = ids[0];
        assert_eq!(
            stat(&vfs, &admin, target, child_mount),
            Ok((child_mount, child_id))
        );
        assert_eq!(stat(&vfs, &admin, target, root_id), Ok((root_id, child_id)));
        assert_eq!(
            stat(&vfs, &admin, &MountQueryTarget::Current, child_mount),
            Err(SyscallError::ENOENT)
        );
        for denied in [&sibling, &unprivileged] {
            assert_eq!(
                vfs.listmount_query_with_context(denied, target, u64::MAX, 0, false, &mut ids),
                Err(FsError::NotPermitted)
            );
            assert_eq!(
                stat(&vfs, denied, target, root_id),
                Err(SyscallError::EPERM)
            );
        }
    }
    admin.set_user_namespace(Some(owner));
    assert_eq!(stat(&vfs, &admin, &by_id, root_id), Ok((root_id, child_id)));
    drop(by_fd);
    drop(child);
    // A table still awaiting retirement must not keep the namespace alive.
    assert_eq!(
        stat(&vfs, &admin, &by_id, root_id),
        Err(SyscallError::ENOENT)
    );
    assert_eq!(
        vfs.listmount_query_with_context(&admin, &by_id, u64::MAX, 0, false, &mut ids),
        Err(FsError::NotFound)
    );
}

#[test]
fn issue_906_statmount_by_fd_follows_the_pinned_mount() {
    let _serial = crate::HEAP_TEST_LOCK.lock();
    let vfs = fixture();
    vfs.mount_in_namespace(&ROOT_MNT_NAMESPACE, "/mnt", RamFs::try_new().unwrap())
        .unwrap();
    let ctx = context_at(&vfs, "/", "/", 1000);
    let file = vfs
        .open_trusted("/mnt", OpenFlags::new(OpenFlags::O_PATH), 0)
        .unwrap();
    let pin = MountQueryTarget::File(file.statmount_pin().unwrap());
    drop(file);
    let id = vfs
        .lookup_using("/mnt", ResolveFlags::empty(), FinalLink::Follow, &ctx)
        .unwrap()
        .mount
        .id;
    assert_eq!(
        stat(&vfs, &ctx, &pin, 0),
        Ok((id, ROOT_MNT_NAMESPACE.id().raw()))
    );

    // The clone inherits the same numeric mount ID with a distinct MountState.
    let child = MountNamespace::new_child(ROOT_MNT_NAMESPACE.clone()).unwrap();
    let mut foreign = vfs.trusted_context(&child).unwrap();
    assert_eq!(
        stat(&vfs, &foreign, &MountQueryTarget::Current, id),
        Ok((id, child.id().raw()))
    );
    assert_eq!(
        stat(&vfs, &foreign, &pin, 0),
        Ok((id, ROOT_MNT_NAMESPACE.id().raw()))
    );
    foreign.has_cap_sys_admin = false;
    assert_eq!(stat(&vfs, &foreign, &pin, 0), Err(SyscallError::EPERM));
}
