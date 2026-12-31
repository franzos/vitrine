use std::time::Duration;

use eframe::egui::{self, Id, Key, Modifiers, TextEdit};

use crate::geo::{GeoDb, Place};

pub const WIDTH: f32 = 320.0;
pub const FETCH_HINT: &str = "run `vitrine geo fetch` to edit locations";
/// Pause in typing before a search.
const DELAY: Duration = Duration::from_millis(200);

#[derive(Debug, Clone, PartialEq)]
pub enum Pick {
    Set(Place),
    Clear,
}

/// Search state of one picker; [`Self::reset`] it while its popup is closed.
#[derive(Default)]
pub struct PlacePicker {
    query: String,
    /// Query `results` belong to.
    searched: String,
    results: Vec<Place>,
    error: Option<String>,
    /// `InputState::time` of the last change to `query`.
    changed_at: f64,
    focused: bool,
}

impl PlacePicker {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Results while there's a query, `recent` otherwise; Enter searches at once and picks the first result.
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        id: Id,
        geo: &GeoDb,
        recent: &[Place],
        current: Option<&Place>,
        can_remove: bool,
    ) -> Option<Pick> {
        if let Some(place) = current {
            ui.label(format!("Now: {}", place.label()));
        }
        let caption = ui.label("Place");
        let response = ui
            .add(
                TextEdit::singleline(&mut self.query)
                    .id(id)
                    .desired_width(f32::INFINITY)
                    .hint_text("search by name"),
            )
            .labelled_by(caption.id);
        if !self.focused {
            response.request_focus();
            self.focused = true;
        }
        // consumed so the grid doesn't open the viewer on the same Enter
        let enter =
            response.lost_focus() && ui.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Enter));
        let now = ui.input(|i| i.time);
        if response.changed() {
            self.changed_at = now;
        }
        if self.searched != self.query {
            let wait = self.changed_at + DELAY.as_secs_f64() - now;
            if enter || wait <= 0.0 || self.query.trim().is_empty() {
                self.search(geo);
            } else {
                ui.ctx()
                    .request_repaint_after(Duration::from_secs_f64(wait));
            }
        }
        let mut pick = None;
        if enter {
            pick = self.results.first().cloned().map(Pick::Set);
            if pick.is_none() {
                response.request_focus();
            }
        }
        if let Some(error) = &self.error {
            ui.colored_label(ui.visuals().error_fg_color, error);
        }
        let (places, heading, empty) = if self.query.trim().is_empty() {
            (recent, "Recent", "No recent places")
        } else {
            (self.results.as_slice(), "Matches", "No matches")
        };
        let pending = self.searched != self.query;
        ui.weak(if places.is_empty() && !pending {
            empty
        } else {
            heading
        });
        for place in places {
            if ui.button(place.label()).clicked() {
                pick = Some(Pick::Set(place.clone()));
            }
        }
        ui.separator();
        if ui
            .add_enabled(can_remove, egui::Button::new("Remove location"))
            .clicked()
        {
            pick = Some(Pick::Clear);
        }
        ui.weak("Hides the EXIF location too");
        if pick.is_some() {
            ui.close();
        }
        pick
    }

    fn search(&mut self, geo: &GeoDb) {
        self.searched.clone_from(&self.query);
        match geo.search(&self.query) {
            Ok(results) => {
                self.results = results;
                self.error = None;
            }
            Err(e) => {
                self.results.clear();
                self.error = Some(e.to_string());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use egui_kittest::Harness;
    use egui_kittest::kittest::Queryable;

    use super::*;
    use crate::geo::fixtures::{build, city};

    const LISBON: &str = "Lisbon, Lisbon, Portugal";
    const PORTO: &str = "Porto, Porto, Portugal";

    struct State {
        dir: tempfile::TempDir,
        picker: PlacePicker,
        geo: GeoDb,
        recent: Vec<Place>,
        picked: Option<Pick>,
    }

    /// Frames are 50 ms apart; Porto is the only recent place.
    fn harness() -> Harness<'static, State> {
        let dir = tempfile::tempdir().unwrap();
        let cities = [
            city(1, "Lisbon", "Lisbon", "", 38.7, -9.1, "PT", "14", 500_000),
            city(2, "Porto", "Porto", "", 41.1, -8.6, "PT", "17", 200_000),
        ]
        .concat();
        let geo = build(dir.path(), &cities);
        let recent = geo.search("porto").unwrap();
        let state = State {
            dir,
            picker: PlacePicker::default(),
            geo,
            recent,
            picked: None,
        };
        let mut harness = Harness::builder().with_step_dt(0.05).build_ui_state(
            |ui, s: &mut State| {
                let id = Id::new("place");
                if let Some(pick) = s.picker.show(ui, id, &s.geo, &s.recent, None, false) {
                    s.picked = Some(pick);
                }
            },
            state,
        );
        harness.run_steps(2);
        harness
    }

    fn replace(harness: &mut Harness<'_, State>, query: &str) {
        harness.key_press_modifiers(Modifiers::COMMAND, Key::A);
        harness.get_by_label("Place").type_text(query);
    }

    fn shown(harness: &Harness<'_, State>, label: &str) -> bool {
        harness.query_by_label(label).is_some()
    }

    fn picked(harness: &Harness<'_, State>) -> Option<String> {
        match harness.state().picked.as_ref()? {
            Pick::Set(place) => Some(place.label()),
            Pick::Clear => None,
        }
    }

    #[test]
    fn search_waits_for_a_pause_in_typing() {
        let mut harness = harness();
        harness.get_by_label("Place").type_text("lis");
        harness.run_steps(1);
        assert!(!shown(&harness, LISBON), "searched while typing");
        assert!(!shown(&harness, "No matches"), "answered while typing");
        harness.run_steps(2);
        // the frames of a keystroke repaint anyway
        let wake = harness.output().viewport_output[&egui::ViewportId::ROOT].repaint_delay;
        assert!(wake <= DELAY, "next frame in {wake:?}");
        harness.get_by_label("Place").type_text("b");
        harness.run_steps(4);
        assert!(!shown(&harness, LISBON), "searched 150 ms after a change");
        harness.run_steps(2);
        assert!(shown(&harness, LISBON));

        harness.get_by_label("Place").type_text("x");
        harness.run_steps(1);
        assert!(shown(&harness, LISBON), "results gone while typing");
        assert!(!shown(&harness, "No matches"), "answered while typing");
        harness.run_steps(5);
        assert!(!shown(&harness, LISBON));
        assert!(shown(&harness, "No matches"));
    }

    #[test]
    fn an_empty_query_shows_recents_at_once() {
        let mut harness = harness();
        harness.get_by_label("Place").type_text("lis");
        harness.run_steps(6);
        assert!(shown(&harness, LISBON) && !shown(&harness, PORTO));
        harness.key_press_modifiers(Modifiers::COMMAND, Key::A);
        harness.key_press(Key::Backspace);
        harness.run_steps(1);
        assert!(shown(&harness, "Recent") && shown(&harness, PORTO));
        harness.get_by_label("Place").type_text("p");
        harness.run_steps(1);
        assert!(!shown(&harness, LISBON), "results of an older query");
    }

    #[test]
    fn enter_while_typing_picks_a_result_of_the_new_text() {
        let mut harness = harness();
        harness.get_by_label("Place").type_text("lis");
        harness.run_steps(6);
        assert!(shown(&harness, LISBON));
        replace(&mut harness, "porto");
        harness.key_press(Key::Enter);
        harness.run_steps(1);
        assert_eq!(picked(&harness).as_deref(), Some(PORTO));
    }

    #[test]
    fn enter_without_a_match_picks_nothing_and_keeps_the_field() {
        let mut harness = harness();
        harness.get_by_label("Place").type_text("lis");
        harness.run_steps(6);
        replace(&mut harness, "nowhere");
        harness.key_press(Key::Enter);
        harness.run_steps(2);
        assert_eq!(picked(&harness), None);
        assert!(shown(&harness, "No matches"));
        assert!(harness.get_by_label("Place").is_focused());
        replace(&mut harness, "porto");
        harness.key_press(Key::Enter);
        harness.run_steps(1);
        assert_eq!(picked(&harness).as_deref(), Some(PORTO));
    }

    #[test]
    fn enter_on_a_failing_search_picks_nothing() {
        let mut harness = harness();
        harness.get_by_label("Place").type_text("lis");
        harness.run_steps(6);
        assert!(shown(&harness, LISBON));
        rusqlite::Connection::open(harness.state().dir.path().join("geo.db"))
            .unwrap()
            .execute_batch("DROP TABLE places_fts")
            .unwrap();
        replace(&mut harness, "porto");
        harness.key_press(Key::Enter);
        harness.run_steps(2);
        assert_eq!(picked(&harness), None);
        assert!(!shown(&harness, LISBON));
        assert!(harness.query_by_label_contains("places_fts").is_some());
        assert!(harness.get_by_label("Place").is_focused());
    }
}
