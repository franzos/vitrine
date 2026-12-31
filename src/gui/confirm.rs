//! The dialog that asks before deleting images.

use eframe::egui::{self, Id, Modal};

use crate::catalog::images::Entry;
use crate::config::{Delete, DeleteMode};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Answer {
    Delete,
    Cancel,
}

pub struct Confirm {
    /// Captured when the dialog opens, so a selection change behind it doesn't change what goes.
    pub shown: Vec<Entry>,
    prompt: String,
    focused: bool,
}

impl Confirm {
    #[must_use]
    pub fn new(shown: Vec<Entry>, delete: &Delete) -> Self {
        let prompt = prompt(shown.len(), delete);
        Self {
            shown,
            prompt,
            focused: false,
        }
    }

    /// `None` until answered; Escape and a click outside cancel. Cancel has the focus, so Enter cancels too.
    pub fn show(&mut self, ctx: &egui::Context) -> Option<Answer> {
        let modal = Modal::new(Id::new("confirm_delete")).show(ctx, |ui| {
            ui.label(&self.prompt);
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                let cancel = ui.button("Cancel");
                if !std::mem::replace(&mut self.focused, true) {
                    cancel.request_focus();
                }
                if cancel.clicked() {
                    Some(Answer::Cancel)
                } else if ui.button("Delete").clicked() {
                    Some(Answer::Delete)
                } else {
                    None
                }
            })
            .inner
        });
        if modal.should_close() {
            return Some(Answer::Cancel);
        }
        modal.inner
    }
}

fn prompt(n: usize, delete: &Delete) -> String {
    let images = if n == 1 { "image" } else { "images" };
    match delete.mode {
        DeleteMode::Trash => format!("Move {n} {images} to trash?"),
        DeleteMode::Command => {
            let shown: Vec<&str> = delete.command.iter().take(2).map(String::as_str).collect();
            format!("Run `{}` on {n} {images}?", shown.join(" "))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_names_the_count_and_the_backend() {
        assert_eq!(prompt(1, &Delete::default()), "Move 1 image to trash?");
        assert_eq!(prompt(3, &Delete::default()), "Move 3 images to trash?");
        let shelf = Delete {
            mode: DeleteMode::Command,
            command: ["shelf", "retire", "photos", "--"]
                .map(str::to_owned)
                .to_vec(),
        };
        assert_eq!(prompt(2, &shelf), "Run `shelf retire` on 2 images?");
    }
}
