//! A delete running off the UI thread.

use std::collections::HashSet;
use std::io;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread;

use eframe::egui;

use crate::catalog::images::ImageId;
use crate::config::Delete;
use crate::delete::{self, Outcome};

pub struct Deleting {
    targets: Vec<(ImageId, PathBuf)>,
    /// Ids picked for deletion that had no active row anymore.
    skipped: usize,
    rx: Receiver<Outcome>,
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
        targets: Vec<(ImageId, PathBuf)>,
        skipped: usize,
        ctx: egui::Context,
    ) -> io::Result<Self> {
        let (tx, rx) = mpsc::channel();
        let paths: Vec<PathBuf> = targets.iter().map(|(_, p)| p.clone()).collect();
        thread::Builder::new()
            .name("vitrine-delete".to_owned())
            .spawn(move || {
                // the receiver is gone only when the app is
                _ = tx.send(delete::run(&delete, &paths));
                ctx.request_repaint();
            })?;
        Ok(Self {
            targets,
            skipped,
            rx,
        })
    }

    pub fn poll(&self) -> Option<Finished> {
        let outcome = match self.rx.try_recv() {
            Ok(outcome) => outcome,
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
        let summary = summary(gone.len(), self.skipped, &outcome);
        Some(Finished::Done { gone, summary })
    }
}

/// "N deleted", plus the skipped ids, and the failures with the first error when some files are still there.
#[must_use]
pub fn summary(gone: usize, skipped: usize, outcome: &Outcome) -> String {
    let mut text = format!("{gone} deleted");
    if skipped > 0 {
        text.push_str(&format!(", {skipped} skipped"));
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
        assert_eq!(summary(3, 0, &outcome(0, Some("noise"))), "3 deleted");
        assert_eq!(summary(3, 2, &outcome(0, None)), "3 deleted, 2 skipped");
        assert_eq!(
            summary(1, 1, &outcome(2, Some("refused"))),
            "1 deleted, 1 skipped, 2 failed: refused"
        );
        assert_eq!(summary(0, 0, &outcome(1, None)), "0 deleted, 1 failed");
    }
}
