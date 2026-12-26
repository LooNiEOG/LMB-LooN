//! Limit the extra scene selection range while aiming and during the return
//! from the 35-degree zoom. No change to the camera, input, or presentation.
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering, Ordering::Relaxed};
use std::time::Instant;

const IDLE: u64 = 0;
const AIMING: u64 = u64::MAX;
// The native scale reached 1.0 after 374-382 ms in the three recorded exits.
// A paused or replaced camera must not keep the restriction indefinitely.
const MAX_RETURN_US: u64 = 400_000;

// The same camera runs on different workers. The single word is either a
// sentinel above or an absolute deadline. No timer can fire after re-aiming.
#[derive(Default)]
struct Selection(AtomicU64);

impl Selection {
    fn sample(&self, aim: u8, fov: f32, native: f32, now_us: u64) -> f32 {
        let mut old = self.0.load(Relaxed);
        loop {
            let next = if aim == 1 {
                AIMING
            } else if aim != 0
                || !fov.is_finite()
                || fov < 35.0
                || !native.is_finite()
                || native <= 1.0
            {
                IDLE
            } else if old == AIMING && fov < 40.0 {
                // Only the falling edge starts a window. The short zoom
                // releases as before. Crossing 40 on the way out is normal.
                now_us + MAX_RETURN_US
            } else if old != AIMING && now_us < old {
                old
            } else {
                IDLE
            };
            if old != next {
                if let Err(actual) = self.0.compare_exchange_weak(old, next, Relaxed, Relaxed) {
                    old = actual;
                    continue;
                }
            }
            return if next != IDLE && native > 1.0 {
                1.0
            } else {
                native
            };
        }
    }
}

fn scale(aim: u8, fov: f32, native: f32) -> f32 {
    static START: LazyLock<Instant> = LazyLock::new(Instant::now);
    static CAMERA: Selection = Selection(AtomicU64::new(IDLE));
    CAMERA.sample(aim, fov, native, START.elapsed().as_micros() as u64)
}

// R2 reads this same aim byte immediately after the scale call. The +80
// margin lasts ten updates, but the zoom multiplier lasts through the aim.
static AIM_SELECTION_IMAGE: AtomicUsize = AtomicUsize::new(0);

extern "system" fn scene_fov_scale(fov: f32) -> f32 {
    let base = AIM_SELECTION_IMAGE.load(Ordering::Acquire);
    // SAFETY: installed only for the verified R2 image before it starts.
    // The original float -> float callee is unchanged. Its caller next
    // compares the byte at RVA 0x98d7819 with one at RVA 0x3e5740a.
    let (native, aim) = unsafe {
        let original: extern "system" fn(f32) -> f32 = std::mem::transmute(base + 0x3298360);
        let native = original(fov);
        (native, ((base + 0x98d7819) as *const u8).read_volatile())
    };
    scale(aim, fov, native)
}

/// Keep the transition margin and zoom range fixes independent of mip
/// diagnostics. The normal launcher does not set any tracing flags.
///
/// # Safety
/// The title image for `hash` is mapped at `base` and has not started.
pub unsafe fn install(hash: &str, base: usize) {
    if std::env::var("LARP_SKIP_AIM_PREFETCH").as_deref() == Ok("0") {
        return;
    }
    if !hash
        .eq_ignore_ascii_case("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93")
    {
        return;
    }
    // SAFETY: verified image, before startup. Only skip the eight-byte store
    // of the temporary selection margin. The loader checks the original bytes.
    let store = [0xc5, 0xfa, 0x11, 0x05, 0xcd, 0x23, 0xe1, 0x02];
    match unsafe { larp_loader::patch(base + 0x3e57433, &store, &[0x90; 8]) } {
        Ok(()) => {
            AIM_SELECTION_IMAGE.store(base, Ordering::Release);
            let expected = [0xe8, 0x56, 0x0f, 0x44, 0xff];
            // SAFETY: R2 only. Direct call at 0x3e57405 targets 0x3298360.
            // The loader verifies all five bytes before redirecting this caller.
            match unsafe {
                larp_loader::call_site(
                    base + 0x3e57405,
                    &expected,
                    scene_fov_scale as *const () as usize,
                )
            } {
                Ok(()) => {
                    tracing::info!("aim: extra range limited through the 35-degree zoom return")
                }
                Err(e) => {
                    // SAFETY: still before startup. Restore only our own change.
                    if let Err(restore) =
                        unsafe { larp_loader::patch(base + 0x3e57433, &[0x90; 8], &store) }
                    {
                        tracing::error!("aim: restoring the transition margin failed: {restore}");
                    }
                    tracing::warn!("aim: scene scale hook unavailable: {e}");
                }
            }
        }
        Err(e) => tracing::warn!("aim: transition prefetch unchanged: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_and_short_zoom_keep_previous_behavior() {
        let s = Selection::default();
        for native in [1.0, 1.0382345, 1.1380424, 1.3116765, 1.8683966, 4.0] {
            assert_eq!(s.sample(0, 43.60, native, 0), native);
            assert_eq!(s.sample(1, 43.60, native, 1), 1.0);
            assert_eq!(s.sample(0, 43.60, native, 2), native);
            assert_eq!(s.sample(2, 43.60, native, 3), native);
        }
        assert_eq!(s.sample(1, 35.05, 0.9, 4), 0.9);
    }

    #[test]
    fn returns_as_soon_as_native_scale_recovers() {
        let s = Selection::default();
        assert_eq!(s.sample(0, 35.05, 1.312, 0), 1.312);
        assert_eq!(s.sample(1, 35.05, 1.312, 1), 1.0);
        assert_eq!(s.sample(0, 35.05, 1.312, 2), 1.0);
        assert_eq!(s.sample(0, 40.15, 1.134, 266_002), 1.0);
        assert_eq!(s.sample(0, 44.78, 1.005, 360_002), 1.0);
        assert_eq!(s.sample(0, 45.99, 1.0, 382_002), 1.0);
        assert_eq!(s.sample(0, 35.05, 1.312, 390_002), 1.312);
    }

    #[test]
    fn reaim_cancels_and_only_a_new_release_restarts_the_clock() {
        let s = Selection::default();
        s.sample(1, 35.05, 1.312, 0);
        assert_eq!(s.sample(0, 35.05, 1.312, 10_000), 1.0);
        assert_eq!(s.sample(1, 38.03, 1.202, 210_000), 1.0);
        assert_eq!(s.sample(0, 35.05, 1.312, 310_000), 1.0);
        assert_eq!(s.sample(0, 35.05, 1.312, 410_000), 1.0);
        assert_eq!(s.sample(0, 35.05, 1.312, 709_999), 1.0);
        assert_eq!(s.sample(0, 35.05, 1.312, 710_000), 1.312);
        assert_eq!(s.sample(0, 35.05, 1.312, 720_000), 1.312);
    }

    #[test]
    fn other_views_do_not_start_a_hold() {
        for fov in [20.0, 34.9, 40.0, 43.60, f32::NAN] {
            let s = Selection::default();
            s.sample(1, fov, 1.31, 0);
            assert_eq!(s.sample(0, fov, 1.31, 1), 1.31);
        }
    }
}
