//! Signal handling without handlers or polling: SIGTERM / SIGINT / SIGHUP are blocked in every thread (call
//! [`block`] first thing in `main`, before any thread starts) and one small thread takes them with
//! `sigwait(2)`, so it sleeps in the kernel until a signal arrives. Children get an unblocked mask.

use std::os::unix::process::CommandExt;
use std::process::Command;
use std::thread::JoinHandle;

pub const FORWARDED: [i32; 3] = [libc::SIGTERM, libc::SIGINT, libc::SIGHUP];

fn set() -> libc::sigset_t {
    // SAFETY: sigset_t is plain data; sigemptyset / sigaddset only write into it.
    unsafe {
        let mut s: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut s);
        for sig in FORWARDED {
            libc::sigaddset(&mut s, sig);
        }
        s
    }
}

/// Block the forwarded signals in the calling thread (and every thread it starts afterwards).
pub fn block() {
    let s = set();
    // SAFETY: valid set pointer, null old-set pointer.
    unsafe {
        libc::pthread_sigmask(libc::SIG_BLOCK, &s, std::ptr::null_mut());
    }
}

/// Start the thread that waits for the forwarded signals and calls `f(signal)` for each one.
pub fn spawn_waiter<F: Fn(i32) + Send + 'static>(f: F) -> std::io::Result<JoinHandle<()>> {
    std::thread::Builder::new().name("signals".into()).stack_size(64 * 1024).spawn(move || {
        let s = set();
        loop {
            let mut sig: libc::c_int = 0;
            // SAFETY: valid set and out pointer; the signals are blocked, so sigwait takes them.
            if unsafe { libc::sigwait(&s, &mut sig) } == 0 {
                f(sig);
            }
        }
    })
}

/// Make sure the child starts with the forwarded signals unblocked (std resets the mask as well; this keeps
/// it explicit for engines that must stop on SIGINT / SIGTERM).
pub fn unblock_in_child(cmd: &mut Command) {
    // SAFETY: only async-signal-safe calls between fork and exec.
    unsafe {
        cmd.pre_exec(|| {
            let s = set();
            libc::pthread_sigmask(libc::SIG_UNBLOCK, &s, std::ptr::null_mut());
            Ok(())
        });
    }
}

/// `kill(pid, sig)`; false for pid <= 0 or on error.
pub fn kill(pid: i32, sig: i32) -> bool {
    // SAFETY: plain syscall; pid > 0 guards against signalling a process group.
    pid > 0 && unsafe { libc::kill(pid, sig) } == 0
}
