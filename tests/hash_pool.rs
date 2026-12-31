use std::fs;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Barrier, mpsc};
use std::thread;
use std::time::Duration;

use vitrine::config::{Faces, Paths};
use vitrine::index;

#[test]
fn indexing_needs_no_global_rayon_thread() {
    let blocked = Arc::new(Barrier::new(rayon::current_num_threads() + 1));
    let barrier = Arc::clone(&blocked);
    rayon::spawn_broadcast(move |_| {
        barrier.wait();
        loop {
            thread::park();
        }
    });
    blocked.wait();

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let tree = root.join("photos");
    fs::create_dir(&tree).unwrap();
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for name in ["jpeg.jpg", "png.png"] {
        fs::copy(fixtures.join(name), tree.join(name)).unwrap();
    }
    let paths = Paths {
        home_dir: root.clone(),
        config_file: root.join("config.toml"),
        data_dir: root.join("data"),
        cache_dir: root.join("cache"),
    };

    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let never = AtomicBool::new(false);
        _ = tx.send(index::run(
            &paths,
            &[tree],
            &Faces::default(),
            false,
            &never,
            |_| {},
        ));
    });
    let summary = rx
        .recv_timeout(Duration::from_secs(30))
        .expect("indexing waited for a rayon thread")
        .unwrap();
    assert_eq!((summary.stats.hashed, summary.stats.thumbnailed), (2, 2));
}
