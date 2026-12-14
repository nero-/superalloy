use crate::error::FluxError;

/// Apple Darwin thread QoS classes (`<sys/qos.h>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ThreadQosClass {
    UserInteractive = 0x21,
    UserInitiated = 0x19,
    Default = 0x15,
    Utility = 0x11,
    Background = 0x09,
    Unspecified = 0x00,
}

impl ThreadQosClass {
    fn from_raw(raw: u32) -> Self {
        match raw {
            0x21 => Self::UserInteractive,
            0x19 => Self::UserInitiated,
            0x15 => Self::Default,
            0x11 => Self::Utility,
            0x09 => Self::Background,
            _ => Self::Unspecified,
        }
    }
}

unsafe extern "C" {
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: libc::c_int)
        -> libc::c_int;
    fn pthread_get_qos_class_np(
        thread: libc::pthread_t,
        qos_class: *mut u32,
        relative_priority: *mut libc::c_int,
    ) -> libc::c_int;
}

/// Set the calling thread's macOS QoS class and relative priority (`-15..=0`).
pub fn set_current_thread_qos(
    class: ThreadQosClass,
    relative_priority: i32,
) -> Result<(), FluxError> {
    if !(-15..=0).contains(&relative_priority) {
        return Err(FluxError::InvalidArg {
            op: "set_current_thread_qos",
            detail: format!("relative_priority {relative_priority} must be in -15..=0"),
        });
    }
    // SAFETY: Darwin libc symbol operating on the calling thread.
    let rc = unsafe { pthread_set_qos_class_self_np(class as u32, relative_priority) };
    if rc != 0 {
        return Err(FluxError::Qos {
            op: "pthread_set_qos_class_self_np",
            code: rc,
        });
    }
    Ok(())
}

/// Pin the calling thread onto Apple Silicon P-cores by setting `QOS_CLASS_USER_INTERACTIVE`
/// with relative priority `0`.
pub fn pin_current_thread_pcore() -> Result<(), FluxError> {
    set_current_thread_qos(ThreadQosClass::UserInteractive, 0)
}

/// Query the calling thread's current QoS class and relative priority.
pub fn current_thread_qos() -> Result<(ThreadQosClass, i32), FluxError> {
    let mut raw_class: u32 = 0;
    let mut rel_prio: libc::c_int = 0;
    // SAFETY: pthread_self() is always valid; output pointers are stack-allocated.
    let rc = unsafe { pthread_get_qos_class_np(libc::pthread_self(), &mut raw_class, &mut rel_prio) };
    if rc != 0 {
        return Err(FluxError::Qos {
            op: "pthread_get_qos_class_np",
            code: rc,
        });
    }
    Ok((ThreadQosClass::from_raw(raw_class), rel_prio))
}
