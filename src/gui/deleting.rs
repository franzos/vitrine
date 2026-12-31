//! A delete running off the UI thread.

use std::collections::HashSet;
use std::io;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread;

use eframe::egui;

use crate::catalog::images::{Entry, Image, ImageId};
use crate::config::Delete;
use crate::delete::{self, Outcome};
use crate::index::walk::mtime_ns;

pub struct Deleting {
    targets: Vec<(ImageId, PathBuf)>,
    /// Ids picked for deletion that had no active row anymore.
    skipped: usize,
    /// Ids whose row is no longer the file that was shown.
    changed: usize,
    /// The outcome, and the count of files that no longer match their row.
    rx: Receiver<(Outcome, usize)>,
}

pub enum Finished {
    /// The ids whose file is gone.
    Done { gone: Vec<ImageId>, summary: String },
    /// The worker died; which files went is unknown until the next index run.
    Stopped,
}

impl Deleting {
    /// Requests a repaint of `ctx` when done. The thread isn't joined: a backend command may take its time, and its outcome is checked on disk.
    pub fn start(
        delete: Delete,
        images: Vec<Image>,
        skipped: usize,
        changed: usize,
        ctx: egui::Context,
    ) -> io::Result<Self> {
        let (tx, rx) = mpsc::channel();
        let targets = images.iter().map(|i| (i.id, i.path.clone())).collect();
        thread::Builder::new()
            .name("vitrine-delete".to_owned())
            .spawn(move || {
                let total = images.len();
                let paths: Vec<PathBuf> = images
                    .into_iter()
                    .filter(unchanged)
                    .map(|i| i.path)
                    .collect();
                let changed = total - paths.len();
                // the receiver is gone only when the app is
                _ = tx.send((delete::run(&delete, &paths), changed));
                ctx.request_repaint();
            })?;
        Ok(Self {
            targets,
            skipped,
            changed,
            rx,
        })
    }

    pub fn poll(&self) -> Option<Finished> {
        let (outcome, changed) = match self.rx.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => return Some(Finished::Stopped),
        };
        let paths: HashSet<&PathBuf> = outcome.gone.iter().collect();
        let gone: Vec<ImageId> = self
            .targets
            .iter()
            .filter(|(_, path)| paths.contains(path))
            .map(|(id, _)| *id)
            .collect();
        let summary = summary(gone.len(), self.skipped, self.changed + changed, &outcome);
        Some(Finished::Done { gone, summary })
    }
}

/// Whether `row` is still the file in `entry`; without a hash, size and mtime stand in for the content.
pub fn is_shown(row: &Image, entry: &Entry) -> bool {
    row.path == entry.path
        && row.sha256 == entry.sha256
        && (row.sha256.is_some() || (row.size, row.mtime_ns) == (entry.size, entry.mtime_ns))
}

/// A regular file with the size and mtime of its row, or no file at all.
fn unchanged(row: &Image) -> bool {
    match row.path.symlink_metadata() {
        Ok(meta) => meta.is_file() && meta.len() == row.size && mtime_ns(&meta) == row.mtime_ns,
        Err(e) => e.kind() == io::ErrorKind::NotFound,
    }
}

/// "N deleted", plus the skipped and the changed ones, and the failures with the first error when some files are still there.
#[must_use]
pub fn summary(gone: usize, skipped: usize, changed: usize, outcome: &Outcome) -> String {
    let mut text = format!("{gone} deleted");
    if skipped > 0 {
        text.push_str(&format!(", {skipped} skipped"));
    }
    if changed > 0 {
        text.push_str(&format!(", {changed} changed on disk (rescan first)"));
    }
    if outcome.failed.is_empty() {
        return text;
    }
    text.push_str(&format!(", {} failed", outcome.failed.len()));
    if let Some(error) = &outcome.error {
        text.push_str(&format!(": {error}"));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_shows_the_error_only_with_failures() {
        let outcome = |failed: usize, error: Option<&str>| Outcome {
            gone: Vec::new(),
            failed: vec![PathBuf::from("/p/a.jpg"); failed],
            error: error.map(str::to_owned),
        };
        assert_eq!(summary(3, 0, 0, &outcome(0, Some("noise"))), "3 deleted");
        assert_eq!(summary(3, 2, 0, &outcome(0, None)), "3 deleted, 2 skipped");
        assert_eq!(
            summary(1, 1, 3, &outcome(2, Some("refused"))),
            "1 deleted, 1 skipped, 3 changed on disk (rescan first), 2 failed: refused"
        );
        assert_eq!(summary(0, 0, 0, &outcome(1, None)), "0 deleted, 1 failed");
    }
}
