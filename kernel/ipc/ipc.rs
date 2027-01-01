//! 进程间通信 (IPC) 系统
//!
//! 实现基于能力的端点通信，提供：
//! - 每进程端点命名空间隔离
//! - 基于能力的访问控制（allowed_senders）
//! - 不可伪造的发送者身份（自动从current_pid获取）
//! - 有界消息队列（防止OOM）
//! - 背压机制（队列满时返回错误）
//! - R75-2 FIX: 按 IPC 命名空间分区端点表

use alloc::{
    alloc::{AllocError, Allocator, Global},
    sync::Arc,
    vec::Vec,
};
use core::{
    alloc::Layout,
    ptr::NonNull,
    sync::atomic::{AtomicU64, Ordering},
};
use mm::{
    arc_charge_bytes, try_reserve_heap, AdmittedAllocError, AdmittedDeque, AdmittedMap,
    AdmittedVec, HeapCharge, HeapClass, PreparedAdmittedDequeCapacity, PreparedAdmittedMapCapacity,
    RetiredAdmittedDequeCapacity, RetiredAdmittedMapCapacity,
};
use spin::Mutex;

use crate::process::{self, ProcessId};
use kernel_core::{current_ipc_ns_id, NamespaceId};
// Observability: Per-CPU counter integration for IPC message tracking
use trace::counters::{increment_counter, TraceCounter};

/// 端点标识符类型
pub type EndpointId = u64;

/// 每个端点的最大消息数量（背压阈值）
const MAX_MESSAGES_PER_ENDPOINT: usize = 64;

/// 每个进程可注册的最大端点数
const MAX_ENDPOINTS_PER_PROCESS: usize = 32;

/// 每个端点可显式授权的最大发送者数量（所有者自动包含）
const MAX_ALLOWED_SENDERS: usize = 32;

/// 单条消息最大数据长度（字节）
const MAX_MESSAGE_SIZE: usize = 4096;

/// IPC消息。接收后保留原始内存记账，直到接收者释放消息。
#[derive(Debug)]
pub struct Message {
    /// 发送者进程ID（由系统自动填充，不可伪造）
    pub sender: ProcessId,
    pub data: AdmittedVec<u8>,
}

impl Message {
    fn try_new(sender: ProcessId, data: Vec<u8>) -> Result<Self, IpcError> {
        // Never pin arbitrary sender-provided spare capacity. Exact buffers
        // can be adopted without a second allocation or copy.
        let data = if data.capacity() == data.len() {
            AdmittedVec::try_adopt(data, HeapClass::BlockingIo)
        } else {
            AdmittedVec::try_copy_from_slice(HeapClass::BlockingIo, &data)
        }
        .map_err(|_| IpcError::NoMemory)?;
        Ok(Self { sender, data })
    }
}

/// Receive transfers ownership of the charged payload without allocating.
pub type ReceivedMessage = Message;

/// IPC错误类型
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IpcError {
    /// 没有当前进程上下文
    NoCurrentProcess,
    /// 目标进程不存在（无法查询 generation）
    ProcessNotFound,
    /// 端点不存在
    EndpointNotFound,
    /// 访问被拒绝（无发送权限或非端点所有者）
    AccessDenied,
    /// 消息队列已满（背压）
    QueueFull,
    /// 消息过大
    MessageTooLarge,
    /// 端点数量超限
    TooManyEndpoints,
    /// 端点发送者白名单数量超限
    TooManySenders,
    /// IPC 操作所需内存分配失败
    NoMemory,
    /// 全局端点 ID 空间耗尽
    EndpointIdExhausted,
    /// 1b-1b: a pending kill or a deliverable HANDLER signal interrupted a blocking
    /// `receive_message_blocking` (the M0-5 1b wake) → maps to EINTR, replacing the
    /// imprecise `NoCurrentProcess`/ESRCH. See `ipc_error_to_syscall`.
    Interrupted,
}

/// IPC端点
///
/// 每个端点属于一个进程（owner），只有owner可以接收消息。
/// 发送权限通过allowed_senders白名单控制。
///
/// 授权现在使用 (ProcessId, generation) 二元组而非裸 PID，
/// 防止 PID 复用后新进程继承旧进程的 IPC 发送权限。
#[derive(Debug)]
struct Endpoint {
    /// 端点所有者进程ID
    owner: ProcessId,
    /// 端点所有者的 generation
    owner_generation: u64,
    /// 允许发送消息的进程 (pid -> generation)
    allowed_senders: AdmittedMap<ProcessId, u64>,
    /// 消息队列
    queue: AdmittedDeque<Message>,
}

impl Endpoint {
    fn try_new(owner: ProcessId, owner_generation: u64) -> Result<Self, IpcError> {
        // Prepare the bounded ACL before publication. Later grants and
        // revocations never allocate or release backing under ENDPOINTS.
        let mut allowed_senders = AdmittedMap::new(HeapClass::BlockingIo);
        allowed_senders
            .try_reserve(MAX_ALLOWED_SENDERS + 1)
            .map_err(|_| IpcError::NoMemory)?;
        allowed_senders
            .insert_unique_reserved(owner, owner_generation)
            .map_err(|_| IpcError::NoMemory)?;
        Ok(Self {
            owner,
            owner_generation,
            allowed_senders,
            queue: AdmittedDeque::new(HeapClass::BlockingIo),
        })
    }

    /// 检查进程是否有发送权限
    ///
    /// 同时验证 PID 和 generation，防止 PID 复用后的越权发送。
    fn can_send(&self, sender: ProcessId, sender_generation: u64) -> bool {
        self.allowed_senders.get(&sender).copied() == Some(sender_generation)
    }

    /// 授权另一个进程发送
    ///
    /// 接受预查询的 generation 值，避免在持有 ENDPOINTS 锁时
    /// 访问 PROCESS_TABLE（防止锁序反转死锁）。
    ///
    /// MEDIUM-5 FIX: 强制执行 MAX_ALLOWED_SENDERS 限制，防止授权后无界增长。
    /// 更新现有发送者的 generation 总是允许的（不增加计数）。
    /// 所有者自动包含，限制适用于显式授权的非所有者发送者。
    fn grant_access(&mut self, pid: ProcessId, generation: u64) -> Result<(), IpcError> {
        if let Some(current) = self.allowed_senders.get_mut(&pid) {
            *current = generation;
            return Ok(());
        }
        if self.allowed_senders.len() >= MAX_ALLOWED_SENDERS + 1 {
            return Err(IpcError::TooManySenders);
        }
        self.allowed_senders
            .insert_unique_reserved(pid, generation)
            .map_err(|_| IpcError::NoMemory)
    }

    /// 撤销另一个进程的发送权限
    fn revoke_access(&mut self, pid: ProcessId) {
        // 所有者权限不可撤销
        if pid != self.owner {
            self.allowed_senders.remove_retaining_capacity(&pid);
        }
    }

    fn check_send(&self, sender: ProcessId, generation: u64) -> Result<(), IpcError> {
        if !self.can_send(sender, generation) {
            return Err(IpcError::AccessDenied);
        }
        if self.queue.len() >= MAX_MESSAGES_PER_ENDPOINT {
            return Err(IpcError::QueueFull);
        }
        Ok(())
    }
}

type EndpointOwner = (NamespaceId, ProcessId);
type EndpointKey = (NamespaceId, ProcessId, EndpointId);

/// One ordered range per (namespace, PID) avoids allocating intermediate
/// tables. The range is bounded by MAX_ENDPOINTS_PER_PROCESS.
struct EndpointRegistry {
    per_ns: AdmittedMap<EndpointKey, Endpoint>,
    owner_index: AdmittedMap<EndpointId, EndpointOwner>,
}

struct RegistryGrowth {
    endpoints: PreparedAdmittedMapCapacity<EndpointKey, Endpoint>,
    owners: PreparedAdmittedMapCapacity<EndpointId, EndpointOwner>,
}

impl RegistryGrowth {
    fn prepare(len: usize) -> Result<Self, IpcError> {
        let prepare = |target| -> Result<Self, AdmittedAllocError> {
            Ok(Self {
                endpoints: PreparedAdmittedMapCapacity::try_new(HeapClass::BlockingIo, target)?,
                owners: PreparedAdmittedMapCapacity::try_new(HeapClass::BlockingIo, target)?,
            })
        };
        let required = len.checked_add(1).ok_or(IpcError::NoMemory)?;
        prepare(len.max(2).saturating_mul(2))
            .or_else(|_| prepare(required))
            .map_err(|_| IpcError::NoMemory)
    }
}

/// Move all destructors, including empty index backing, past the registry lock.
#[must_use]
struct RemovedEndpoint {
    id: EndpointId,
    _endpoint: Endpoint,
    _endpoints: Option<RetiredAdmittedMapCapacity<EndpointKey, Endpoint>>,
    _owners: Option<RetiredAdmittedMapCapacity<EndpointId, EndpointOwner>>,
}

impl EndpointRegistry {
    const fn new() -> Self {
        Self {
            per_ns: AdmittedMap::new(HeapClass::BlockingIo),
            owner_index: AdmittedMap::new(HeapClass::BlockingIo),
        }
    }

    fn for_owner(
        &self,
        ns: NamespaceId,
        pid: ProcessId,
    ) -> impl Iterator<Item = (&EndpointKey, &Endpoint)> {
        self.per_ns.range((ns, pid, 0)..=(ns, pid, EndpointId::MAX))
    }

    /// Reserve both indices as a pair, then recheck quota and capacity after
    /// every unlock. Neither index is visible without the other.
    fn register_endpoint(
        registry: &Mutex<Self>,
        ns: NamespaceId,
        endpoint: Endpoint,
    ) -> Result<EndpointId, IpcError> {
        let owner = endpoint.owner;
        let mut growth: Option<RegistryGrowth> = None;
        loop {
            let mut retired_endpoints = None;
            let mut retired_owners = None;
            let mut table = registry.lock();
            if table.for_owner(ns, owner).count() >= MAX_ENDPOINTS_PER_PROCESS {
                return Err(IpcError::TooManyEndpoints);
            }
            let len = table.per_ns.len();
            let full = len == table.per_ns.capacity() || len == table.owner_index.capacity();
            if full
                && growth
                    .as_ref()
                    .is_none_or(|g| g.endpoints.capacity() <= len || g.owners.capacity() <= len)
            {
                drop(table);
                drop(growth.take());
                growth = Some(RegistryGrowth::prepare(len)?);
                continue;
            }
            let id = NEXT_ENDPOINT_ID
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |id| id.checked_add(1))
                .map_err(|_| IpcError::EndpointIdExhausted)?;
            if full {
                let prepared = growth.take().ok_or(IpcError::NoMemory)?;
                retired_endpoints = Some(
                    table
                        .per_ns
                        .install_prepared_deferred(prepared.endpoints)
                        .map_err(|_| IpcError::NoMemory)?,
                );
                retired_owners = Some(
                    table
                        .owner_index
                        .install_prepared_deferred(prepared.owners)
                        .map_err(|_| IpcError::NoMemory)?,
                );
            }
            table
                .owner_index
                .insert_unique_reserved(id, (ns, owner))
                .map_err(|_| IpcError::NoMemory)?;
            let inserted = table
                .per_ns
                .insert_unique_reserved((ns, owner, id), endpoint);
            if inserted.is_err() {
                table.owner_index.remove_retaining_capacity(&id);
            }
            drop(table);
            drop((retired_endpoints, retired_owners));
            return inserted.map(|()| id).map_err(|_| IpcError::NoMemory);
        }
    }

    fn key(&self, ns: NamespaceId, id: EndpointId) -> Option<EndpointKey> {
        let &(stored_ns, owner) = self.owner_index.get(&id)?;
        (stored_ns == ns).then_some((ns, owner, id))
    }

    fn endpoint_mut(&mut self, ns: NamespaceId, id: EndpointId) -> Option<&mut Endpoint> {
        let key = self.key(ns, id)?;
        self.per_ns.get_mut(&key)
    }

    fn endpoint(&self, ns: NamespaceId, id: EndpointId) -> Option<&Endpoint> {
        self.per_ns.get(&self.key(ns, id)?)
    }

    fn remove_endpoint(&mut self, ns: NamespaceId, id: EndpointId) -> Option<RemovedEndpoint> {
        let key = self.key(ns, id)?;
        let endpoint = self.per_ns.remove_retaining_capacity(&key)?;
        self.owner_index.remove_retaining_capacity(&id);
        Some(RemovedEndpoint {
            id,
            _endpoint: endpoint,
            _endpoints: self.per_ns.take_empty_capacity(),
            _owners: self.owner_index.take_empty_capacity(),
        })
    }

    /// Stream one removal at a time without allocating. A recycled PID's
    /// new endpoints must survive cleanup of its predecessor.
    fn remove_one_process_endpoint(
        &mut self,
        ns: NamespaceId,
        pid: ProcessId,
        generation: u64,
    ) -> Option<RemovedEndpoint> {
        let (&(_, _, id), _) = self
            .for_owner(ns, pid)
            .find(|(_, endpoint)| endpoint.owner_generation == generation)?;
        self.remove_endpoint(ns, id)
    }
}

/// 下一个可用的端点ID
static NEXT_ENDPOINT_ID: AtomicU64 = AtomicU64::new(1);

lazy_static::lazy_static! {
    /// 全局端点注册表
    static ref ENDPOINTS: Mutex<EndpointRegistry> = Mutex::new(EndpointRegistry::new());
}

/// 初始化IPC系统
pub fn init() {
    klog_always!("IPC system initialized (capability-based endpoints)");
}

/// 注册新端点
///
/// 当前进程成为端点的所有者，只有所有者可以接收消息。
///
/// 端点注册在调用者的 IPC 命名空间内
///
/// # Arguments
///
/// * `allowed_senders` - 允许发送消息的进程ID列表（所有者自动包含）
///
/// # Returns
///
/// 成功返回端点ID，失败返回错误
///
/// # Errors
///
/// * `NoCurrentProcess` - 无当前进程上下文
/// * `ProcessNotFound` - 白名单中的进程不存在
/// * `TooManyEndpoints` - 端点数量超过限制
/// * `TooManySenders` - 发送者白名单数量超过限制
/// * `NoMemory` - 无法为发送者白名单分配内存
pub fn register_endpoint(allowed_senders: &[ProcessId]) -> Result<EndpointId, IpcError> {
    let owner = process::current_pid().ok_or(IpcError::NoCurrentProcess)?;
    let owner_generation = process::current_generation().ok_or(IpcError::ProcessNotFound)?;
    let ns_id = current_ipc_ns_id().ok_or(IpcError::NoCurrentProcess)?;

    // MEDIUM-5 FIX: 限制发送者白名单大小，防止无界分配
    if allowed_senders.len() > MAX_ALLOWED_SENDERS {
        return Err(IpcError::TooManySenders);
    }

    // 在获取 ENDPOINTS 锁之前解析所有 sender 的 generation，
    // 避免在持有 ENDPOINTS 锁时访问 PROCESS_TABLE（防止锁序反转死锁）。
    let mut endpoint = Endpoint::try_new(owner, owner_generation)?;
    for &pid in allowed_senders {
        if endpoint.allowed_senders.contains_key(&pid) {
            continue;
        }
        let proc_arc = process::get_process(pid).ok_or(IpcError::ProcessNotFound)?;
        let generation = proc_arc.lock().generation;
        endpoint.grant_access(pid, generation)?;
    }
    EndpointRegistry::register_endpoint(&ENDPOINTS, ns_id, endpoint)
}

/// 发送消息到端点
///
/// 发送者身份自动从当前进程获取，不可伪造。
///
/// 只能发送到同一 IPC 命名空间内的端点
///
/// # Arguments
///
/// * `endpoint_id` - 目标端点ID
/// * `data` - 消息数据
///
/// # Returns
///
/// 成功返回`Ok(())`，失败返回错误
///
/// # Errors
///
/// * `NoCurrentProcess` - 无当前进程上下文
/// * `EndpointNotFound` - 端点不存在或不在当前命名空间内
/// * `AccessDenied` - 当前进程无发送权限
/// * `QueueFull` - 端点消息队列已满
/// * `MessageTooLarge` - 消息数据超过大小限制
/// * `NoMemory` - 消息数据或队列扩容申请失败
pub fn send_message(endpoint_id: EndpointId, data: Vec<u8>) -> Result<(), IpcError> {
    // 自动获取发送者身份（不可伪造）
    let sender = process::current_pid().ok_or(IpcError::NoCurrentProcess)?;
    let sender_generation = process::current_generation().ok_or(IpcError::ProcessNotFound)?;
    let ns_id = current_ipc_ns_id().ok_or(IpcError::NoCurrentProcess)?;

    enqueue_message(
        &ENDPOINTS,
        ns_id,
        endpoint_id,
        sender,
        sender_generation,
        data,
    )?;
    increment_counter(TraceCounter::IpcMessages, 1);
    Ok(())
}

fn enqueue_message(
    registry: &Mutex<EndpointRegistry>,
    ns: NamespaceId,
    id: EndpointId,
    sender: ProcessId,
    generation: u64,
    data: Vec<u8>,
) -> Result<(), IpcError> {
    if data.len() > MAX_MESSAGE_SIZE {
        return Err(IpcError::MessageTooLarge);
    }
    // Reject unauthorized/full sends before charging the sender. A revoke,
    // destroy, or competing enqueue can race either detached allocation.
    let (mut len, mut capacity) = {
        let table = registry.lock();
        let endpoint = table.endpoint(ns, id).ok_or(IpcError::EndpointNotFound)?;
        endpoint.check_send(sender, generation)?;
        (endpoint.queue.len(), endpoint.queue.capacity())
    };
    let message = Message::try_new(sender, data)?;
    loop {
        let mut prepared =
            prepare_endpoint_deque_growth(len, capacity).map_err(|_| IpcError::NoMemory)?;
        let mut retired = None;
        let mut table = registry.lock();
        let endpoint = table
            .endpoint_mut(ns, id)
            .ok_or(IpcError::EndpointNotFound)?;
        endpoint.check_send(sender, generation)?;
        let queue = &mut endpoint.queue;
        if queue.len() == queue.capacity() {
            let Some(backing) = prepared.take_if(|p| p.capacity() > queue.len()) else {
                (len, capacity) = (queue.len(), queue.capacity());
                continue;
            };
            retired = Some(
                queue
                    .install_prepared_deferred(backing)
                    .map_err(|_| IpcError::NoMemory)?,
            );
        }
        let result = queue.push_back_reserved(message);
        drop(table);
        drop(retired);
        return result.map_err(|_| IpcError::NoMemory);
    }
}

/// 接收消息
///
/// 只有端点所有者可以接收消息。
///
/// 只能从同一 IPC 命名空间内的端点接收
///
/// # Arguments
///
/// * `endpoint_id` - 端点ID
///
/// # Returns
///
/// * `Ok(Some(msg))` - 成功接收消息
/// * `Ok(None)` - 队列为空
/// * `Err(...)` - 发生错误
///
/// # Errors
///
/// * `NoCurrentProcess` - 无当前进程上下文
/// * `EndpointNotFound` - 端点不存在或不在当前命名空间内
/// * `AccessDenied` - 当前进程不是端点所有者
pub fn receive_message(endpoint_id: EndpointId) -> Result<Option<ReceivedMessage>, IpcError> {
    let receiver = process::current_pid().ok_or(IpcError::NoCurrentProcess)?;
    let receiver_generation = process::current_generation().ok_or(IpcError::ProcessNotFound)?;
    let ns_id = current_ipc_ns_id().ok_or(IpcError::NoCurrentProcess)?;

    let mut registry = ENDPOINTS.lock();
    let endpoint = registry
        .endpoint_mut(ns_id, endpoint_id)
        .ok_or(IpcError::EndpointNotFound)?;

    // 只有所有者可以接收（PID + generation 双重验证）
    if endpoint.owner != receiver || endpoint.owner_generation != receiver_generation {
        return Err(IpcError::AccessDenied);
    }

    let result = endpoint.queue.pop_front_retaining_capacity();
    let retired = endpoint.queue.take_empty_capacity();
    drop(registry);
    drop(retired);
    // Track successful IPC message receives
    if result.is_some() {
        increment_counter(TraceCounter::IpcMessages, 1);
    }
    Ok(result)
}

/// 授权进程发送权限
///
/// 只有端点所有者可以授权。
///
/// 只能授权同一 IPC 命名空间内的端点
///
/// # Arguments
///
/// * `endpoint_id` - 端点ID
/// * `pid` - 要授权的进程ID
///
/// # Errors
///
/// * `TooManySenders` - 端点授权列表已满（更新现有授权不受限制）
pub fn grant_access(endpoint_id: EndpointId, pid: ProcessId) -> Result<(), IpcError> {
    let owner = process::current_pid().ok_or(IpcError::NoCurrentProcess)?;
    let owner_generation = process::current_generation().ok_or(IpcError::ProcessNotFound)?;
    let ns_id = current_ipc_ns_id().ok_or(IpcError::NoCurrentProcess)?;

    // 在获取 ENDPOINTS 锁之前查询目标进程的 generation，
    // 避免锁序反转死锁（ENDPOINTS → PROCESS_TABLE vs PROCESS_TABLE → ENDPOINTS）。
    let target_proc = process::get_process(pid).ok_or(IpcError::ProcessNotFound)?;
    let target_generation = target_proc.lock().generation;
    drop(target_proc); // 显式释放，确保不跨 ENDPOINTS 锁持有

    let mut registry = ENDPOINTS.lock();
    let endpoint = registry
        .endpoint_mut(ns_id, endpoint_id)
        .ok_or(IpcError::EndpointNotFound)?;

    // 所有者验证包含 generation
    if endpoint.owner != owner || endpoint.owner_generation != owner_generation {
        return Err(IpcError::AccessDenied);
    }

    endpoint.grant_access(pid, target_generation)
}

/// 撤销进程发送权限
///
/// 只有端点所有者可以撤销。所有者自身的权限不可撤销。
///
/// 只能撤销同一 IPC 命名空间内端点的权限
///
/// # Arguments
///
/// * `endpoint_id` - 端点ID
/// * `pid` - 要撤销权限的进程ID
pub fn revoke_access(endpoint_id: EndpointId, pid: ProcessId) -> Result<(), IpcError> {
    let owner = process::current_pid().ok_or(IpcError::NoCurrentProcess)?;
    let owner_generation = process::current_generation().ok_or(IpcError::ProcessNotFound)?;
    let ns_id = current_ipc_ns_id().ok_or(IpcError::NoCurrentProcess)?;

    let mut registry = ENDPOINTS.lock();
    let endpoint = registry
        .endpoint_mut(ns_id, endpoint_id)
        .ok_or(IpcError::EndpointNotFound)?;

    // 所有者验证包含 generation
    if endpoint.owner != owner || endpoint.owner_generation != owner_generation {
        return Err(IpcError::AccessDenied);
    }

    endpoint.revoke_access(pid);
    Ok(())
}

/// 删除端点
///
/// 只有端点所有者可以删除。
///
/// 只能删除同一 IPC 命名空间内的端点
///
/// # X-6 安全修复
///
/// 销毁端点时必须清理关联的等待队列，唤醒所有阻塞等待的进程。
/// 否则这些进程会永久阻塞，造成资源泄漏和 DoS。
///
/// **重要**：必须先移除端点注册，再清理等待队列。这确保被唤醒的线程
/// 在下一次 receive_message 时立即看到 EndpointNotFound，避免重新创建
/// 新的等待队列导致再次阻塞。
pub fn destroy_endpoint(endpoint_id: EndpointId) -> Result<(), IpcError> {
    let owner = process::current_pid().ok_or(IpcError::NoCurrentProcess)?;
    let owner_generation = process::current_generation().ok_or(IpcError::ProcessNotFound)?;
    let ns_id = current_ipc_ns_id().ok_or(IpcError::NoCurrentProcess)?;

    let mut registry = ENDPOINTS.lock();
    let endpoint = registry
        .endpoint(ns_id, endpoint_id)
        .ok_or(IpcError::EndpointNotFound)?;

    // 所有者验证包含 generation
    if endpoint.owner != owner || endpoint.owner_generation != owner_generation {
        return Err(IpcError::AccessDenied);
    }

    // Check ownership and unlink under the same lock. The entire message
    // queue and its charges remain owned by `removed` until after unlock.
    let removed = registry
        .remove_endpoint(ns_id, endpoint_id)
        .ok_or(IpcError::EndpointNotFound)?;
    drop(registry);
    drop(removed);

    // X-6 修复：清理等待队列，唤醒所有阻塞的接收者
    // 被唤醒的进程会在下次 receive_message 时得到 EndpointNotFound 错误
    cleanup_wait_queue(ns_id, endpoint_id);

    Ok(())
}

/// 清理进程的所有端点（进程退出时调用）
///
/// 此函数应在进程终止时由进程管理子系统调用。
///
/// 接受 IPC 命名空间 ID 用于按命名空间清理端点
/// `generation` filters which endpoints are reaped so a recycled
/// PID's successor cannot lose freshly-created endpoints.
///
/// # X-6 安全修复
///
/// 进程退出时必须清理其所有端点的等待队列，唤醒所有阻塞等待的进程。
/// 否则其他进程会永久阻塞在已销毁的端点上。
///
/// **重要**：必须先移除端点注册，再清理等待队列。这确保被唤醒的线程
/// 在下一次 receive_message 时立即看到 EndpointNotFound，避免重新创建
/// 新的等待队列导致再次阻塞。
pub fn cleanup_process_endpoints(ns_id: NamespaceId, pid: ProcessId, generation: u64) {
    // Fast path: no endpoint has ever been registered in the system.
    if NEXT_ENDPOINT_ID.load(Ordering::Acquire) == 1 {
        return;
    }
    // X-6 + R180-5 + RF180-3: remove registry state before each wake/close,
    // without any heap snapshot.  Successor-generation endpoints remain.
    loop {
        let removed = ENDPOINTS
            .lock()
            .remove_one_process_endpoint(ns_id, pid, generation);
        let Some(removed) = removed else { break };
        let id = removed.id;
        drop(removed);
        cleanup_wait_queue(ns_id, id);
    }
}

/// 获取端点队列中的消息数量
///
/// 只能查询同一 IPC 命名空间内的端点
pub fn get_queue_length(endpoint_id: EndpointId) -> Result<usize, IpcError> {
    let receiver = process::current_pid().ok_or(IpcError::NoCurrentProcess)?;
    let receiver_generation = process::current_generation().ok_or(IpcError::ProcessNotFound)?;
    let ns_id = current_ipc_ns_id().ok_or(IpcError::NoCurrentProcess)?;

    let registry = ENDPOINTS.lock();
    let endpoint = registry
        .endpoint(ns_id, endpoint_id)
        .ok_or(IpcError::EndpointNotFound)?;

    // 只有所有者可以查看队列状态（PID + generation 双重验证）
    if endpoint.owner != receiver || endpoint.owner_generation != receiver_generation {
        return Err(IpcError::AccessDenied);
    }

    Ok(endpoint.queue.len())
}

// ============================================================================
// 阻塞IPC扩展
// ============================================================================

use crate::sync::WaitQueue;

const ENDPOINT_WAIT_QUEUE_ARC_MIN_CHARGE: usize =
    core::mem::size_of::<WaitQueue>() + 4 * core::mem::size_of::<usize>();
const ENDPOINT_WAIT_QUEUE_ARC_SLOTS: usize = 16_384;
const _: () = assert!(
    ENDPOINT_WAIT_QUEUE_ARC_SLOTS
        >= HeapClass::BlockingIo.limit_bytes() / ENDPOINT_WAIT_QUEUE_ARC_MIN_CHARGE + 1
);
const _: () = assert!(ENDPOINT_WAIT_QUEUE_ARC_SLOTS <= u16::MAX as usize);

static ENDPOINT_WAIT_QUEUE_ARC_CHARGES: Mutex<[mm::BssChargeSlot; ENDPOINT_WAIT_QUEUE_ARC_SLOTS]> =
    Mutex::new([const { mm::BssChargeSlot::empty() }; ENDPOINT_WAIT_QUEUE_ARC_SLOTS]);
static NEXT_ENDPOINT_WAIT_QUEUE_ARC_GENERATION: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug)]
struct EndpointWaitQueueArcAllocator {
    slot: u16,
    generation: u64,
}

impl EndpointWaitQueueArcAllocator {
    fn try_install(charge: HeapCharge) -> Result<Self, HeapCharge> {
        let generation = match NEXT_ENDPOINT_WAIT_QUEUE_ARC_GENERATION.fetch_update(
            Ordering::AcqRel,
            Ordering::Acquire,
            |current| current.checked_add(1),
        ) {
            Ok(generation) => generation,
            Err(_) => return Err(charge),
        };

        let mut charge = Some(charge);
        let mut slots = ENDPOINT_WAIT_QUEUE_ARC_CHARGES.lock();
        for (index, slot) in slots.iter_mut().enumerate() {
            if slot.is_empty() {
                slot.install(
                    generation,
                    charge
                        .take()
                        .expect("endpoint wait-queue Arc charge moved once"),
                );
                return Ok(Self {
                    slot: index as u16,
                    generation,
                });
            }
        }
        Err(charge.expect("endpoint wait-queue Arc slot scan retained charge"))
    }

    fn take_charge(self) -> HeapCharge {
        let mut slots = ENDPOINT_WAIT_QUEUE_ARC_CHARGES.lock();
        let slot = slots
            .get_mut(self.slot as usize)
            .expect("RF180-42 endpoint wait-queue Arc slot out of range");
        match slot.generation() {
            Some(g) if g == self.generation => {}
            Some(_) => panic!("RF180-42 stale endpoint wait-queue Arc generation"),
            None => panic!("RF180-42 endpoint wait-queue Arc charge released twice"),
        }
        slot.take()
            .expect("validated endpoint wait-queue Arc charge disappeared")
    }

    fn cancel_failed_allocation(self) {
        drop(self.take_charge());
    }

    #[cfg(test)]
    fn charge_is_live_for_test(self) -> bool {
        ENDPOINT_WAIT_QUEUE_ARC_CHARGES
            .lock()
            .get(self.slot as usize)
            .is_some_and(|entry| entry.generation() == Some(self.generation))
    }
}

unsafe impl Allocator for EndpointWaitQueueArcAllocator {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        {
            let mut slots = ENDPOINT_WAIT_QUEUE_ARC_CHARGES.lock();
            let Some(entry) = slots.get_mut(self.slot as usize) else {
                return Err(AllocError);
            };
            if entry.generation() != Some(self.generation) || entry.is_allocated() {
                return Err(AllocError);
            }
            entry.set_allocated(true);
        }

        match Global.allocate(layout) {
            Ok(allocation) => Ok(allocation),
            Err(error) => {
                let mut slots = ENDPOINT_WAIT_QUEUE_ARC_CHARGES.lock();
                if let Some(entry) = slots.get_mut(self.slot as usize) {
                    if entry.generation() == Some(self.generation) {
                        entry.set_allocated(false);
                    }
                }
                Err(error)
            }
        }
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        unsafe { Global.deallocate(ptr, layout) };
        drop(self.take_charge());
    }
}

type EndpointWaitQueueArc = Arc<WaitQueue, EndpointWaitQueueArcAllocator>;
type EndpointWaitQueueKey = (NamespaceId, EndpointId);
type EndpointWaitQueueEntry = (EndpointWaitQueueKey, EndpointWaitQueueArc);

struct EndpointWaitQueueRegistry {
    entries: AdmittedDeque<EndpointWaitQueueEntry>,
}

impl EndpointWaitQueueRegistry {
    const fn new() -> Self {
        Self {
            entries: AdmittedDeque::new(HeapClass::BlockingIo),
        }
    }

    fn get(&self, key: EndpointWaitQueueKey) -> Option<&EndpointWaitQueueArc> {
        self.entries
            .iter()
            .find(|(queued_key, _)| *queued_key == key)
            .map(|(_, queue)| queue)
    }

    fn max_key(&self) -> Option<EndpointWaitQueueKey> {
        self.entries.iter().map(|(key, _)| *key).max()
    }

    fn next_after(
        &self,
        after: Option<EndpointWaitQueueKey>,
        upper: EndpointWaitQueueKey,
    ) -> Option<(EndpointWaitQueueKey, EndpointWaitQueueArc)> {
        self.entries
            .iter()
            .filter(|(key, _)| after.is_none_or(|cursor| *key > cursor) && *key <= upper)
            .min_by_key(|(key, _)| *key)
            .map(|(key, queue)| (*key, queue.clone()))
    }

    fn remove_retaining(&mut self, key: EndpointWaitQueueKey) -> Option<EndpointWaitQueueEntry> {
        let pos = self
            .entries
            .iter()
            .position(|(queued_key, _)| *queued_key == key)?;
        self.entries.remove_retaining_capacity(pos)
    }
}

lazy_static::lazy_static! {
    /// 每端点等待队列：用于阻塞接收
    ///
    /// # X-6 安全增强
    ///
    /// 使用 Arc<WaitQueue> 引用计数，避免在锁外访问时发生 use-after-free。
    /// 当端点销毁时，通过 close() 关闭队列，唤醒所有等待者。
    static ref ENDPOINT_WAIT_QUEUES: spin::Mutex<EndpointWaitQueueRegistry> =
        spin::Mutex::new(EndpointWaitQueueRegistry::new());
}

fn prepare_endpoint_deque_growth<T>(
    len: usize,
    capacity: usize,
) -> Result<Option<PreparedAdmittedDequeCapacity<T>>, AdmittedAllocError> {
    let required = len.checked_add(1).ok_or(AdmittedAllocError::Admission(
        mm::HeapAdmissionError::ArithmeticOverflow,
    ))?;
    if required <= capacity {
        return Ok(None);
    }
    let preferred = capacity
        .max(4)
        .checked_mul(2)
        .map(|doubled| doubled.max(required))
        .ok_or(AdmittedAllocError::Admission(
            mm::HeapAdmissionError::ArithmeticOverflow,
        ))?;
    match PreparedAdmittedDequeCapacity::try_new(HeapClass::BlockingIo, preferred) {
        Ok(prepared) => Ok(Some(prepared)),
        Err(_) if preferred != required => {
            PreparedAdmittedDequeCapacity::try_new(HeapClass::BlockingIo, required).map(Some)
        }
        Err(error) => Err(error),
    }
}

fn try_new_endpoint_wait_queue_arc() -> Result<EndpointWaitQueueArc, IpcError> {
    let bytes = arc_charge_bytes::<WaitQueue>().map_err(|_| IpcError::NoMemory)?;
    let reservation =
        try_reserve_heap(HeapClass::BlockingIo, bytes).map_err(|_| IpcError::NoMemory)?;
    let charge = reservation.commit().map_err(|_| IpcError::NoMemory)?;
    let allocator = EndpointWaitQueueArcAllocator::try_install(charge).map_err(|charge| {
        drop(charge);
        IpcError::NoMemory
    })?;
    match Arc::try_new_in(WaitQueue::new(HeapClass::BlockingIo), allocator) {
        Ok(queue) => Ok(queue),
        Err(_) => {
            allocator.cancel_failed_allocation();
            Err(IpcError::NoMemory)
        }
    }
}

enum EndpointWaitQueuePublish {
    Ready(EndpointWaitQueueArc),
    RetryCapacity,
}

fn publish_endpoint_wait_queue_candidate(
    registry: &Mutex<EndpointWaitQueueRegistry>,
    key: EndpointWaitQueueKey,
    candidate: &mut Option<EndpointWaitQueueArc>,
    prepared: &mut Option<PreparedAdmittedDequeCapacity<EndpointWaitQueueEntry>>,
    retired: &mut Option<RetiredAdmittedDequeCapacity<EndpointWaitQueueEntry>>,
) -> EndpointWaitQueuePublish {
    let mut queues = registry.lock();
    if let Some(existing) = queues.get(key) {
        return EndpointWaitQueuePublish::Ready(existing.clone());
    }

    if queues.entries.len() == queues.entries.capacity() {
        let Some(backing) = prepared.take() else {
            return EndpointWaitQueuePublish::RetryCapacity;
        };
        if backing.class() != queues.entries.class() || backing.capacity() <= queues.entries.len() {
            *prepared = Some(backing);
            return EndpointWaitQueuePublish::RetryCapacity;
        }
        debug_assert!(retired.is_none());
        *retired = Some(
            queues
                .entries
                .install_prepared_deferred(backing)
                .expect("RF180-42 endpoint registry prepared-capacity invariant"),
        );
    }

    let queue = candidate
        .take()
        .expect("endpoint wait-queue candidate consumed once");
    let result = queue.clone();
    queues
        .entries
        .push_back_reserved((key, queue))
        .unwrap_or_else(|_| panic!("RF180-42 endpoint registry capacity vanished under lock"));
    EndpointWaitQueuePublish::Ready(result)
}

fn detach_endpoint_wait_queue_from(
    registry: &Mutex<EndpointWaitQueueRegistry>,
    key: EndpointWaitQueueKey,
) -> Option<EndpointWaitQueueArc> {
    let (removed, retired) = {
        let mut queues = registry.lock();
        let removed = queues.remove_retaining(key);
        let retired = queues.entries.take_empty_capacity();
        (removed, retired)
    };
    // The obsolete registry backing and any removed Arc are destroyed only
    // after the registry lock is released.
    drop(retired);
    removed.map(|(_, queue)| queue)
}

/// 获取或创建端点的等待队列
///
/// # X-6 安全增强
///
/// 返回 Arc<WaitQueue> 而非裸指针，确保引用计数正确管理内存。
/// Monotonic latch set before any endpoint wait queue is inserted into
/// `ENDPOINT_WAIT_QUEUES`, allowing `cleanup_waitqueues_for_pid` to return
/// lock-free when no endpoint wait queue has ever been created.
static ENDPOINT_WQS_EVER_CREATED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

fn get_or_create_wait_queue(
    ns_id: NamespaceId,
    endpoint_id: EndpointId,
) -> Result<EndpointWaitQueueArc, IpcError> {
    let key = (ns_id, endpoint_id);
    ENDPOINT_WQS_EVER_CREATED.store(true, Ordering::Release);
    if let Some(existing) = ENDPOINT_WAIT_QUEUES.lock().get(key).cloned() {
        return Ok(existing);
    }

    let mut candidate = Some(try_new_endpoint_wait_queue_arc()?);
    loop {
        let (len, capacity) = {
            let queues = ENDPOINT_WAIT_QUEUES.lock();
            (queues.entries.len(), queues.entries.capacity())
        };
        let mut prepared =
            prepare_endpoint_deque_growth(len, capacity).map_err(|_| IpcError::NoMemory)?;
        let mut retired = None;
        let outcome = publish_endpoint_wait_queue_candidate(
            &ENDPOINT_WAIT_QUEUES,
            key,
            &mut candidate,
            &mut prepared,
            &mut retired,
        );
        drop(retired);
        drop(prepared);
        match outcome {
            EndpointWaitQueuePublish::Ready(queue) => return Ok(queue),
            EndpointWaitQueuePublish::RetryCapacity => continue,
        }
    }
}

/// 发送消息并唤醒等待的接收者
///
/// 与send_message相同，但会唤醒在此端点上阻塞等待的进程。
pub fn send_message_notify(endpoint_id: EndpointId, data: Vec<u8>) -> Result<(), IpcError> {
    let ns_id = current_ipc_ns_id().ok_or(IpcError::NoCurrentProcess)?;

    // 发送消息
    send_message(endpoint_id, data)?;

    // X-6: 克隆 Arc 后再释放锁，避免在持有锁时调用 wake
    let wq = {
        let queues = ENDPOINT_WAIT_QUEUES.lock();
        queues.get((ns_id, endpoint_id)).cloned()
    };

    if let Some(wq) = wq {
        wq.wake_one();
    }

    Ok(())
}

/// 阻塞接收消息
///
/// 如果队列为空，当前进程会阻塞直到有消息到达。
///
/// # Arguments
///
/// * `endpoint_id` - 端点ID
///
/// # Returns
///
/// * `Ok(msg)` - 成功接收消息
/// * `Err(...)` - 发生错误
///
/// # X-6 安全增强
///
/// 使用 Arc<WaitQueue> 避免 use-after-free，检查 is_closed() 避免永久阻塞。
/// 如果端点在等待期间被销毁，返回 EndpointNotFound 错误。
pub fn receive_message_blocking(endpoint_id: EndpointId) -> Result<ReceivedMessage, IpcError> {
    let receiver = process::current_pid().ok_or(IpcError::NoCurrentProcess)?;
    let receiver_generation = process::current_generation().ok_or(IpcError::ProcessNotFound)?;
    let ns_id = current_ipc_ns_id().ok_or(IpcError::NoCurrentProcess)?;

    // Validate endpoint existence and ownership in the caller's IPC namespace
    // BEFORE creating or touching any WaitQueue entry, preventing cross-namespace
    // or unauthorized probes from creating or detaching another namespace's queue.
    {
        let registry = ENDPOINTS.lock();
        let endpoint = registry
            .endpoint(ns_id, endpoint_id)
            .ok_or(IpcError::EndpointNotFound)?;
        if endpoint.owner != receiver || endpoint.owner_generation != receiver_generation {
            return Err(IpcError::AccessDenied);
        }
    }

    loop {
        // Use prepare_to_wait/cancel_wait/finish_wait to
        // close the lost-wakeup window. Previously, a sender could call
        // wake_one() between receive_message() returning None and the
        // internal prepare_to_wait inside wq.wait() — losing the signal.
        //
        // Now: register in WaitQueue FIRST, then check for messages.
        // If a message arrived between registration and check, cancel_wait.
        let wq = get_or_create_wait_queue(ns_id, endpoint_id)?;

        if wq.is_closed() {
            return Err(IpcError::EndpointNotFound);
        }

        if let Err(prepare_failure) = wq.prepare_to_wait() {
            if wq.is_closed() {
                return Err(IpcError::EndpointNotFound);
            }
            // 1b-1b: prepare_to_wait ALSO bails when a pending kill or a deliverable
            // HANDLER signal raced in (the M0-5 1b should_abort_pending_block re-check).
            // BOTH the first-iteration entry AND a post-block re-loop (after finish_wait
            // returns from a signal-wake) funnel through here. Ordering (Codex impl-diff):
            //   1. kill-FIRST — a pending kill ABORTS the recv (the task is terminating);
            //      do NOT deliver a queued message to a dying task.
            //   2. message-first (POSIX) — for a non-kill wake (deliverable signal OR a
            //      spurious wake), deliver any QUEUED message rather than interrupting; a
            //      signal interrupts a blocking recv only if it would otherwise block.
            //      (The pre-1b-1b bail dropped such a message; this re-check closes that.)
            //   3. signal with no message => precise EINTR (replaces the imprecise ESRCH).
            //   4. otherwise the genuine no-current-process bail.
            let cur = process::current_pid();
            if let Some(pid) = cur {
                if kernel_core::syscall::should_interrupt_blocking_wait(pid) {
                    return Err(IpcError::Interrupted);
                }
            }
            match receive_message(endpoint_id) {
                Ok(Some(msg)) => return Ok(msg),
                Ok(None) => {}
                Err(e) => {
                    if matches!(e, IpcError::EndpointNotFound) {
                        drop(detach_endpoint_wait_queue_from(
                            &ENDPOINT_WAIT_QUEUES,
                            (ns_id, endpoint_id),
                        ));
                    }
                    return Err(e);
                }
            }
            if let Some(pid) = cur {
                if kernel_core::signal::has_deliverable_signal(pid) {
                    return Err(IpcError::Interrupted);
                }
            }
            return Err(match prepare_failure {
                crate::sync::WaitOutcome::ResourceExhausted => IpcError::NoMemory,
                crate::sync::WaitOutcome::Closed => IpcError::EndpointNotFound,
                crate::sync::WaitOutcome::Interrupted => IpcError::Interrupted,
                crate::sync::WaitOutcome::NoProcess => IpcError::NoCurrentProcess,
                crate::sync::WaitOutcome::Woken | crate::sync::WaitOutcome::TimedOut => {
                    IpcError::NoCurrentProcess
                }
            });
        }

        // Re-check for messages AFTER registering in the WaitQueue.
        // If a sender enqueued + woke between our prepare_to_wait and
        // this check, we'll find the message and cancel_wait.
        match receive_message(endpoint_id) {
            Ok(Some(msg)) => {
                wq.cancel_wait();
                return Ok(msg);
            }
            Ok(None) => {
                wq.finish_wait();
            }
            Err(e) => {
                wq.cancel_wait();
                // Remove stale WaitQueue entry when endpoint
                // doesn't exist. Without this, repeated blocking receives on
                // non-existent endpoints leak WaitQueue entries in the global
                // BTreeMap, causing unbounded memory growth.
                if matches!(e, IpcError::EndpointNotFound) {
                    drop(detach_endpoint_wait_queue_from(
                        &ENDPOINT_WAIT_QUEUES,
                        (ns_id, endpoint_id),
                    ));
                }
                return Err(e);
            }
        }
    }
}

/// 带超时的接收消息（简化版：仅支持重试次数）
///
/// # Arguments
///
/// * `endpoint_id` - 端点ID
/// * `max_retries` - 最大重试次数（每次重试会yield）
///
/// # Returns
///
/// * `Ok(Some(msg))` - 成功接收消息
/// * `Ok(None)` - 超时（达到最大重试次数）
/// * `Err(...)` - 发生错误
pub fn receive_message_with_retries(
    endpoint_id: EndpointId,
    max_retries: usize,
) -> Result<Option<ReceivedMessage>, IpcError> {
    for _ in 0..max_retries {
        match receive_message(endpoint_id)? {
            Some(msg) => return Ok(Some(msg)),
            None => {
                // 让出CPU
                kernel_core::force_reschedule();
            }
        }
    }
    Ok(None)
}

/// 清理端点的等待队列（端点销毁时调用）
///
/// # X-6 安全增强
///
/// 使用 close() 方法而非仅 wake_all()，确保：
/// 1. 设置 closed 标志，阻止新的等待者加入
/// 2. 唤醒所有现有等待者
/// 3. 等待者被唤醒后会检查 is_closed() 并返回错误
/// Remove stale WaitQueue entries for a reaped identity.
///
/// `generation` is the reaped process's PCB generation captured under the PCB
/// lock before the table slot was cleared. Entries stamped with a process
/// generation (PROCESS_GEN_TAG) are removed only on exact match; untagged
/// entries for `pid` are removed only when no live successor owns the PID
/// (or the live PCB generation still matches).
pub fn cleanup_waitqueues_for_pid(pid: ProcessId, generation: u64) {
    if !ENDPOINT_WQS_EVER_CREATED.load(Ordering::Acquire) {
        return;
    }
    // Bound the allocation-free walk to queues that existed at
    // entry. Endpoint IDs are monotonic and never reused, so a cursor through
    // this upper bound cannot miss an old queue or loop on concurrent creation.
    let upper = {
        let wqs = ENDPOINT_WAIT_QUEUES.lock();
        wqs.max_key()
    };
    let Some(upper) = upper else {
        return;
    };

    let mut after = None;
    loop {
        let next = {
            let wqs = ENDPOINT_WAIT_QUEUES.lock();
            wqs.next_after(after, upper)
        };
        let Some((key, queue)) = next else {
            break;
        };
        queue.cleanup_for_identity(pid, generation);
        after = Some(key);
    }
}

fn cleanup_wait_queue(ns_id: NamespaceId, endpoint_id: EndpointId) {
    // X-6: 先取出 Arc，再释放锁后调用 close()
    // 这避免了在持有锁时调用可能导致调度的操作
    let wq = detach_endpoint_wait_queue_from(&ENDPOINT_WAIT_QUEUES, (ns_id, endpoint_id));

    if let Some(wq) = wq {
        // 关闭队列并唤醒所有等待者
        // 被唤醒的进程会检查 is_closed() 并返回 EndpointNotFound
        wq.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_exact_payload_stays_charged_through_receive_and_destroy() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let [pid] = process::reserve_test_pids();
        let pcb = process::Process::try_new_pcb(
            pid,
            0,
            process::ProcessNameSnapshot::from_parts("ipc-owner", ""),
            120,
        )
        .unwrap();
        pcb.lock().state = process::ProcessState::Running;
        process::insert_process_for_test(pid, Arc::clone(&pcb));
        let previous = process::current_pid();
        process::set_current_pid(Some(pid));
        let before = mm::heap_class_snapshot(HeapClass::BlockingIo);
        let id = register_endpoint(&[pid, pid]).unwrap();
        let registered = mm::heap_class_snapshot(HeapClass::BlockingIo);
        assert!(registered.committed_bytes > before.committed_bytes);

        let mut data = alloc::vec![42; 2 * MAX_MESSAGE_SIZE];
        data.truncate(3);
        send_message(id, data).unwrap();
        let message = receive_message(id).unwrap().unwrap();
        assert_eq!(message.sender, pid);
        assert_eq!(message.data.as_slice(), &[42; 3]);
        assert_eq!(message.data.capacity(), 3);
        assert_eq!(message.data.class(), HeapClass::BlockingIo);
        assert_eq!(
            mm::heap_class_snapshot(HeapClass::BlockingIo).committed_bytes,
            registered.committed_bytes + mm::vec_charge_bytes::<u8>(3).unwrap()
        );
        drop(message);
        assert_eq!(mm::heap_class_snapshot(HeapClass::BlockingIo), registered);
        // Grow the deque through its quota, then verify FIFO across each resize.
        for i in 0..MAX_MESSAGES_PER_ENDPOINT {
            send_message(id, alloc::vec![i as u8]).unwrap();
        }
        assert_eq!(send_message(id, Vec::new()), Err(IpcError::QueueFull));
        for i in 0..MAX_MESSAGES_PER_ENDPOINT {
            let msg = receive_message(id).unwrap().unwrap();
            assert_eq!(msg.data.as_slice(), &[i as u8]);
        }
        assert_eq!(mm::heap_class_snapshot(HeapClass::BlockingIo), registered);
        send_message(id, alloc::vec![1; MAX_MESSAGE_SIZE]).unwrap();
        destroy_endpoint(id).unwrap();
        assert_eq!(get_queue_length(id), Err(IpcError::EndpointNotFound));
        assert_eq!(mm::heap_class_snapshot(HeapClass::BlockingIo), before);
        process::set_current_pid(previous);
        process::remove_process_for_test(pid, &pcb);
    }

    #[test]
    fn endpoint_removal_defers_drops_and_preserves_recycled_pid() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::BlockingIo);
        let ns = NamespaceId::new(902);
        let owner = 91;
        let create = |generation| {
            EndpointRegistry::register_endpoint(
                &ENDPOINTS,
                ns,
                Endpoint::try_new(owner, generation).unwrap(),
            )
        };
        let old = create(1).unwrap();
        for _ in 2..MAX_ENDPOINTS_PER_PROCESS {
            create(1).unwrap();
        }
        let new = create(2).unwrap();
        assert_eq!(create(2), Err(IpcError::TooManyEndpoints));
        assert_eq!(
            enqueue_message(&ENDPOINTS, ns, old, owner, 2, alloc::vec![1]),
            Err(IpcError::AccessDenied)
        );
        cleanup_process_endpoints(ns, owner, 1);
        assert!(ENDPOINTS.lock().endpoint(ns, old).is_none());
        enqueue_message(&ENDPOINTS, ns, new, owner, 2, alloc::vec![1, 2]).unwrap();
        let charged = mm::heap_class_snapshot(HeapClass::BlockingIo);
        let removed = {
            let mut table = ENDPOINTS.lock();
            assert!(table.remove_endpoint(NamespaceId::new(903), new).is_none());
            let removed = table.remove_one_process_endpoint(ns, owner, 2).unwrap();
            assert!(table.owner_index.is_empty() && table.per_ns.is_empty());
            removed
        };
        assert!(ENDPOINTS.try_lock().is_some());
        assert_eq!(
            removed._endpoint.queue.front().unwrap().data.as_slice(),
            &[1, 2]
        );
        // Both empty indices, the ACL, queue and payload are still live.
        assert_eq!(mm::heap_class_snapshot(HeapClass::BlockingIo), charged);
        drop(removed);
        assert_eq!(mm::heap_class_snapshot(HeapClass::BlockingIo), before);
    }

    #[test]
    fn endpoint_admission_failure_rolls_back_both_indexes_and_payload() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let class = HeapClass::BlockingIo;
        let before = mm::heap_class_snapshot(class);
        let leave_free = |bytes| {
            let s = mm::heap_class_snapshot(class);
            try_reserve_heap(
                class,
                s.capacity_bytes - s.committed_bytes - s.reserved_bytes - bytes,
            )
            .unwrap()
        };
        let registry = Mutex::new(EndpointRegistry::new());
        let ns = NamespaceId::new(902);
        let candidate = Endpoint::try_new(91, 1).unwrap();
        // Only the first exact-sized index fits. The second must roll it back.
        let pressure = leave_free(mm::vec_charge_bytes::<(EndpointKey, Endpoint)>(1).unwrap());
        assert_eq!(
            EndpointRegistry::register_endpoint(&registry, ns, candidate),
            Err(IpcError::NoMemory)
        );
        drop(pressure);
        assert!(registry.lock().owner_index.is_empty());
        assert!(registry.lock().per_ns.is_empty());
        assert_eq!(mm::heap_class_snapshot(class), before);

        let id =
            EndpointRegistry::register_endpoint(&registry, ns, Endpoint::try_new(91, 1).unwrap())
                .unwrap();
        let registered = mm::heap_class_snapshot(class);
        for available in [0, mm::vec_charge_bytes::<u8>(3).unwrap()] {
            // Refuse first the payload itself, then the queue's backing.
            let pressure = leave_free(available);
            assert!(matches!(Endpoint::try_new(92, 1), Err(IpcError::NoMemory)));
            // Published ACLs can still grant, refresh and revoke at the limit.
            {
                let mut table = registry.lock();
                let endpoint = table.endpoint_mut(ns, id).unwrap();
                endpoint.grant_access(92, 1).unwrap();
                endpoint.grant_access(92, 2).unwrap();
                assert!(!endpoint.can_send(92, 1) && endpoint.can_send(92, 2));
                endpoint.revoke_access(92);
                assert!(!endpoint.can_send(92, 2));
            }
            assert_eq!(
                enqueue_message(&registry, ns, id, 91, 1, alloc::vec![7; 3]),
                Err(IpcError::NoMemory)
            );
            assert!(registry.lock().endpoint(ns, id).unwrap().queue.is_empty());
            drop(pressure);
            assert_eq!(mm::heap_class_snapshot(class), registered);
        }
        drop(registry);
        assert_eq!(mm::heap_class_snapshot(class), before);
    }

    #[test]
    fn endpoint_wait_queue_arc_charge_releases_after_final_weak() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::BlockingIo);

        let queue = try_new_endpoint_wait_queue_arc().expect("endpoint wait-queue Arc");
        let allocator = *Arc::allocator(&queue);
        let weak = Arc::downgrade(&queue);
        drop(queue);
        assert!(
            allocator.charge_is_live_for_test(),
            "payload drop must retain the endpoint wait-queue Arc charge"
        );

        drop(weak);
        assert!(!allocator.charge_is_live_for_test());
        assert_eq!(mm::heap_class_snapshot(HeapClass::BlockingIo), before);
    }

    #[test]
    fn endpoint_wait_queue_publish_race_rolls_back_candidate_and_backing() {
        let _serial = crate::HEAP_TEST_LOCK.lock();
        mm::publish_heap_budgets();
        let before = mm::heap_class_snapshot(HeapClass::BlockingIo);
        let registry = Mutex::new(EndpointWaitQueueRegistry::new());
        let endpoint_key: EndpointWaitQueueKey = (NamespaceId::new(1), 0x1804_0042);

        let mut winner = Some(try_new_endpoint_wait_queue_arc().expect("winner Arc"));
        let mut winner_backing = prepare_endpoint_deque_growth(0, 0).expect("winner backing");
        let mut winner_retired = None;
        let published = match publish_endpoint_wait_queue_candidate(
            &registry,
            endpoint_key,
            &mut winner,
            &mut winner_backing,
            &mut winner_retired,
        ) {
            EndpointWaitQueuePublish::Ready(queue) => queue,
            EndpointWaitQueuePublish::RetryCapacity => {
                panic!("winner publish unexpectedly retried")
            }
        };
        drop(winner_retired);
        drop(winner_backing);
        drop(published);
        let winner_only = mm::heap_class_snapshot(HeapClass::BlockingIo);

        // Model a publisher that prepared from a stale full snapshot while the
        // winner raced in. Neither its Arc nor its detached oversized backing
        // may become reachable or remain charged after the locked recheck.
        let mut loser = Some(try_new_endpoint_wait_queue_arc().expect("loser Arc"));
        let replacement_target = registry
            .lock()
            .entries
            .capacity()
            .checked_add(8)
            .expect("test registry capacity");
        let mut loser_backing = Some(
            PreparedAdmittedDequeCapacity::try_new(HeapClass::BlockingIo, replacement_target)
                .expect("loser detached backing"),
        );
        let mut loser_retired = None;
        let observed = match publish_endpoint_wait_queue_candidate(
            &registry,
            endpoint_key,
            &mut loser,
            &mut loser_backing,
            &mut loser_retired,
        ) {
            EndpointWaitQueuePublish::Ready(queue) => queue,
            EndpointWaitQueuePublish::RetryCapacity => panic!("existing winner must not retry"),
        };
        assert!(
            loser.is_some(),
            "losing Arc candidate was incorrectly published"
        );
        assert!(
            loser_backing.is_some(),
            "losing detached backing was incorrectly installed"
        );
        assert!(loser_retired.is_none());
        drop(observed);
        drop(loser);
        drop(loser_backing);
        assert_eq!(
            mm::heap_class_snapshot(HeapClass::BlockingIo),
            winner_only,
            "losing publication leaked admission or registry state"
        );

        // Cross-namespace detach for the same EndpointId must NOT remove ns1's queue.
        let foreign_key: EndpointWaitQueueKey = (NamespaceId::new(2), endpoint_key.1);
        assert!(detach_endpoint_wait_queue_from(&registry, foreign_key).is_none());

        let removed = detach_endpoint_wait_queue_from(&registry, endpoint_key)
            .expect("winner registry entry");
        assert_eq!(registry.lock().entries.capacity(), 0);
        drop(removed);
        assert_eq!(mm::heap_class_snapshot(HeapClass::BlockingIo), before);
    }
}
