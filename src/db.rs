use std::fs;
use std::io;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, ErrorCode, OpenFlags, TransactionBehavior};
use rusqlite_migration::Migrations;

const BUSY_TIMEOUT: Duration = Duration::from_secs(5);
const BUSY_RETRY: Duration = Duration::from_millis(10);

pub type Sha256 = [u8; 32];

pub type Result<T, E = Error> = std::result::Result<T, E>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("failed to create {}", path.display())]
    CreateDir { path: PathBuf, source: io::Error },
    #[error("failed to open {}", path.display())]
    Open {
        path: PathBuf,
        source: rusqlite::Error,
    },
    #[error("failed to migrate {}", path.display())]
    Migrate {
        path: PathBuf,
        source: rusqlite_migration::Error,
    },
    #[error("{} is not valid UTF-8", .0.display())]
    NonUtf8Path(PathBuf),
    #[error("face model {model} expects {expected}-d embeddings, got {actual}")]
    EmbeddingDim {
        model: i64,
        expected: usize,
        actual: usize,
    },
    #[error("people {0} and {1} belong to different face models")]
    ModelMismatch(i64, i64),
    #[error(transparent)]
    Sqlite(#[from] rusqlite::Error),
}

/// Creates `path` and its missing parents with mode 0700; existing directories keep their mode.
pub(crate) fn create_private_dir(path: &Path) -> io::Result<()> {
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(path)
}

pub(crate) fn open(path: &Path, migrations: &Migrations) -> Result<Connection> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        create_private_dir(parent).map_err(|source| Error::CreateDir {
            path: parent.to_owned(),
            source,
        })?;
    }
    let deadline = Instant::now() + BUSY_TIMEOUT;
    loop {
        match open_and_migrate(path, migrations) {
            // switching a new file to WAL returns BUSY at once, bypassing the busy handler
            Err(Error::Open {
                source: rusqlite::Error::SqliteFailure(e, _),
                ..
            }) if e.code == ErrorCode::DatabaseBusy && Instant::now() < deadline => {
                thread::sleep(BUSY_RETRY);
            }
            result => return result,
        }
    }
}

fn open_and_migrate(path: &Path, migrations: &Migrations) -> Result<Connection> {
    let open_err = |source| Error::Open {
        path: path.to_owned(),
        source,
    };
    let mut conn = Connection::open(path).map_err(open_err)?;
    configure(&conn).map_err(open_err)?;
    // a deferred transaction that reads first can't start writing after another connection commits
    conn.set_transaction_behavior(TransactionBehavior::Immediate);
    if let Err(source) = migrations.to_latest(&mut conn) {
        // another connection can migrate between the version check and the migration transaction
        if migrations.pending_migrations(&conn).ok() != Some(0) {
            return Err(Error::Migrate {
                path: path.to_owned(),
                source,
            });
        }
    }
    Ok(conn)
}

/// Milliseconds since the Unix epoch, the unit of `set_at` columns.
pub(crate) fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

pub(crate) fn open_read_only(path: &Path) -> Result<Connection> {
    let open_err = |source| Error::Open {
        path: path.to_owned(),
        source,
    };
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .map_err(open_err)?;
    conn.busy_timeout(BUSY_TIMEOUT).map_err(open_err)?;
    Ok(conn)
}

fn configure(conn: &Connection) -> rusqlite::Result<()> {
    conn.busy_timeout(BUSY_TIMEOUT)?;
    conn.pragma_update_and_check(None, "journal_mode", "WAL", |row| row.get::<_, String>(0))?;
    conn.pragma_update(None, "synchronous", "NORMAL")?;
    conn.pragma_update(None, "foreign_keys", true)?;
    Ok(())
}

pub(crate) fn path_str(path: &Path) -> Result<&str> {
    path.to_str()
        .ok_or_else(|| Error::NonUtf8Path(path.to_owned()))
}

#[cfg(test)]
pub(crate) fn sha256_hex(s: &str) -> String {
    use sha2::Digest;
    use std::fmt::Write;
    sha2::Sha256::digest(s.as_bytes())
        .iter()
        .fold(String::with_capacity(64), |mut out, b| {
            let _ = write!(out, "{b:02x}");
            out
        })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::Path;
    use std::sync::{Barrier, mpsc};
    use std::thread;
    use std::time::Duration;

    use crate::catalog::runs::{self, RunStats};
    use crate::faces;
    use crate::geo::fetch::{Coverage, Limits, fetch_with};
    use crate::lock::IndexLock;

    fn mode(path: &Path) -> u32 {
        fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    #[test]
    fn missing_directories_are_created_private() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        crate::catalog::open(&root.join("share/vitrine/catalog.db")).unwrap();
        IndexLock::acquire(&root.join("lock/index.lock")).unwrap();
        faces::fetch::fetch_files("", &root.join("models"), &[]).unwrap();
        let geo = root.join("geo/geo.db");
        fetch_with("", &geo, Coverage::Cities, Limits::default(), 1).unwrap_err();
        for name in ["share", "share/vitrine", "lock", "models", "geo"] {
            assert_eq!(mode(&root.join(name)), 0o700, "{name}");
        }
    }

    #[test]
    fn existing_directories_keep_their_mode() {
        let dir = tempfile::tempdir().unwrap();
        let share = dir.path().join("share");
        fs::create_dir(&share).unwrap();
        fs::set_permissions(&share, fs::Permissions::from_mode(0o755)).unwrap();
        crate::catalog::open(&share.join("catalog.db")).unwrap();
        crate::catalog::open(&share.join("vitrine/catalog.db")).unwrap();
        assert_eq!(mode(&share), 0o755);
        assert_eq!(mode(&share.join("vitrine")), 0o700);
    }

    #[test]
    fn concurrent_opens_of_a_new_database_all_succeed() {
        for _ in 0..20 {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("catalog.db");
            let barrier = Barrier::new(4);
            thread::scope(|s| {
                let handles: Vec<_> = (0..4)
                    .map(|_| {
                        s.spawn(|| {
                            barrier.wait();
                            crate::catalog::open(&path)
                        })
                    })
                    .collect();
                for handle in handles {
                    handle.join().unwrap().unwrap();
                }
            });
        }
    }

    #[test]
    fn read_then_write_survives_a_concurrent_writer() {
        let (dir, mut a) = crate::catalog::temp();
        let b = crate::catalog::open(&dir.path().join("catalog.db")).unwrap();
        let (done, written) = mpsc::channel();
        thread::scope(|s| {
            let tx = a.transaction().unwrap();
            assert_eq!(runs::last(&tx).unwrap(), None);
            s.spawn(move || {
                runs::record(&b, &RunStats::default()).unwrap();
                _ = done.send(());
            });
            // times out when `tx` already holds the write lock
            _ = written.recv_timeout(Duration::from_millis(200));
            runs::record(&tx, &RunStats::default()).unwrap();
            tx.commit().unwrap();
        });
        let count: u64 = a
            .query_row("SELECT count(*) FROM index_runs", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 2);
    }
}
