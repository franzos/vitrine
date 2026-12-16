//! Which catalog rows the views show; every read-side query takes its rule from here.

/// Rows whose file is on disk, over `images i`.
pub const ACTIVE: &str = "i.status = 'active'";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum View {
    /// Active, not hidden.
    #[default]
    Library,
    /// Active and hidden.
    Hidden,
    /// Active, not hidden, with an index error.
    Defect,
}

impl View {
    /// The rows this view shows, over `images i`.
    #[must_use]
    pub fn sql(self) -> &'static str {
        match self {
            Self::Library => "i.status = 'active' AND i.hidden_at IS NULL",
            Self::Hidden => "i.status = 'active' AND i.hidden_at IS NOT NULL",
            Self::Defect => "i.status = 'active' AND i.error IS NOT NULL AND i.hidden_at IS NULL",
        }
    }

    /// Whether a row in this view has content `col`; `col` must not use the alias `i`.
    #[must_use]
    pub fn has_image(self, col: &str) -> String {
        format!(
            "EXISTS (SELECT 1 FROM images i WHERE i.sha256 = {col} AND {})",
            self.sql()
        )
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use rusqlite::Connection;

    use super::*;
    use crate::catalog::faces::tests::{face, image};
    use crate::catalog::faces::{self, AssignedBy, ModelId, NewFace, register_model};
    use crate::catalog::filter::{self, FaceCount, Filter, PlaceSel};
    use crate::catalog::images::{self, ImageId, Status};
    use crate::catalog::people::{self, PersonId};
    use crate::catalog::{edit, geo, temp};
    use crate::geo::Place;

    const VIEWS: [View; 3] = [View::Library, View::Hidden, View::Defect];

    struct Mixed {
        _dir: tempfile::TempDir,
        conn: Connection,
        ids: Vec<ImageId>,
        model: ModelId,
        person: PersonId,
    }

    /// Content `n` is `[n; 32]`, set by hand to place `n` in country `C{n}` at `10 * n`; `6` has a hidden and a visible copy, GPS and no location.
    /// Places 2 and 4 are used only by hidden content. Only `visible.jpg` and `hidden.jpg` are dated.
    fn mixed() -> Mixed {
        let (dir, mut conn) = temp();
        let rows = [
            ("/p/a/visible.jpg", 1, None, None),
            ("/p/a/hidden.jpg", 2, Some(5), None),
            ("/p/b/defect.jpg", 3, None, Some("thumbnail: bad")),
            ("/p/b/both.jpg", 4, Some(5), Some("thumbnail: bad")),
            ("/p/b/gone.jpg", 5, None, None),
            ("/p/c/shared.jpg", 6, None, None),
            ("/p/c/shared-hidden.jpg", 6, Some(5), None),
        ];
        let mut ids = Vec::new();
        for (path, n, hidden_at, error) in rows {
            let id = image(&conn, path, [n; 32]);
            let taken_at = matches!(n, 1 | 2).then_some("2024-05-01T10:00:00");
            conn.execute(
                "UPDATE images SET hidden_at = ?2, error = ?3, taken_at = ?4 WHERE id = ?1",
                rusqlite::params![id.0, hidden_at, error, taken_at],
            )
            .unwrap();
            ids.push(id);
        }
        images::set_status(&conn, ids[4], Status::Missing).unwrap();
        edit(&mut conn, |tx| {
            for n in 1..=5_u8 {
                let place = Place {
                    country_code: format!("C{n}"),
                    country: format!("Country {n}"),
                    coords: Some((f64::from(n), f64::from(n))),
                    ..geo::tests::place(i64::from(n), "X")
                };
                geo::set_manual(tx, &[n; 32], &place, 10 * i64::from(n))?;
            }
            geo::insert_scan(tx, &[6; 32], Some((6.0, 6.0)))
        });

        let model = register_model(&conn, "m", "d", 2).unwrap();
        let person = people::create(&conn, model).unwrap();
        let e = [0.5_f32, -0.5];
        let tx = conn.transaction().unwrap();
        for n in [1, 2, 4, 5, 6] {
            // the hidden-only face scores best, so a visible cover proves it's skipped
            let score = if n == 2 { 0.99 } else { 0.9 };
            let new = NewFace { score, ..face(&e) };
            for id in faces::insert_scan(&tx, &[n; 32], model, &[new]).unwrap() {
                faces::assign(&tx, id, person, AssignedBy::Manual).unwrap();
            }
        }
        tx.commit().unwrap();
        Mixed {
            _dir: dir,
            conn,
            ids,
            model,
            person,
        }
    }

    fn names(entries: &[images::Entry]) -> Vec<&str> {
        entries
            .iter()
            .map(|e| e.path.file_name().unwrap().to_str().unwrap())
            .collect()
    }

    #[test]
    fn entries_and_folder_counts_follow_the_view() {
        let m = mixed();
        let expected: [&[&str]; 3] = [
            &["visible.jpg", "defect.jpg", "shared.jpg"],
            &["hidden.jpg", "both.jpg", "shared-hidden.jpg"],
            &["defect.jpg"],
        ];
        for (view, want) in VIEWS.into_iter().zip(expected) {
            let under = images::entries_under(&m.conn, Path::new("/p"), view).unwrap();
            assert_eq!(names(&under), want, "{view:?}");
            let by_id = images::entries_by_id(&m.conn, &m.ids, view).unwrap();
            assert_eq!(by_id, under, "{view:?}");
            let filter = Filter {
                view,
                model: None,
                min_score: 0.0,
                min_face_size: 0,
                count: FaceCount::Any,
                people: Vec::new(),
                unknown: false,
                place: PlaceSel::default(),
                area: None,
            };
            let filtered = filter::entries(&m.conn, Path::new("/p"), &filter).unwrap();
            assert_eq!(filtered, under, "{view:?}");
            let mut pointed: Vec<_> = filter::points(&m.conn, Path::new("/p"), &filter)
                .unwrap()
                .into_iter()
                .map(|(id, _, _)| id)
                .collect();
            let mut listed: Vec<_> = under.iter().map(|e| e.id).collect();
            pointed.sort_unstable();
            listed.sort_unstable();
            assert_eq!(pointed, listed, "{view:?}");
        }

        let counts = |view| images::folder_counts_under(&m.conn, Path::new("/p"), view).unwrap();
        let folder = |dir: &str, n| (PathBuf::from(dir), n);
        let all = vec![folder("/p/a", 1), folder("/p/b", 1), folder("/p/c", 1)];
        assert_eq!(counts(View::Library), all);
        assert_eq!(counts(View::Hidden), all);
        assert_eq!(counts(View::Defect), [folder("/p/b", 1)]);
    }

    #[test]
    fn place_options_and_unlocated_follow_the_view() {
        let m = mixed();
        let countries = |view| -> Vec<String> {
            geo::countries(&m.conn, view)
                .unwrap()
                .into_iter()
                .map(|(code, _, _)| code)
                .collect()
        };
        assert_eq!(countries(View::Library), ["C1", "C3"]);
        assert_eq!(countries(View::Hidden), ["C2", "C4"]);
        assert_eq!(countries(View::Defect), ["C3"]);
        assert_eq!(geo::regions(&m.conn, "C2", View::Library).unwrap(), []);
        assert_eq!(geo::regions(&m.conn, "C2", View::Hidden).unwrap().len(), 1);
        assert_eq!(geo::cities(&m.conn, "C4", "14", View::Defect).unwrap(), []);

        let unlocated = |view| geo::unlocated(&m.conn, &m.ids, view).unwrap();
        assert_eq!(unlocated(View::Library), [[6; 32]]);
        assert_eq!(unlocated(View::Hidden), [[6; 32]]);
        assert!(unlocated(View::Defect).is_empty());

        let recent: Vec<_> = geo::recent(&m.conn, View::Library)
            .unwrap()
            .iter()
            .map(|p| p.geoname_id)
            .collect();
        assert_eq!(recent, [3, 1]);
    }

    #[test]
    fn event_items_follow_the_view() {
        let m = mixed();
        let items = |view| -> Vec<ImageId> {
            geo::event_items(&m.conn, view)
                .unwrap()
                .into_iter()
                .map(|item| item.id)
                .collect()
        };
        assert_eq!(items(View::Library), [m.ids[0]]);
        assert_eq!(items(View::Hidden), [m.ids[1]]);
        assert!(items(View::Defect).is_empty());
    }

    #[test]
    fn people_count_faces_with_a_library_image() {
        let m = mixed();
        let shown: Vec<_> = faces::of_person(&m.conn, m.person, View::Library)
            .unwrap()
            .into_iter()
            .map(|f| {
                m.conn
                    .query_row("SELECT sha256 FROM faces WHERE id = ?1", [f.0], |r| {
                        r.get::<_, [u8; 32]>(0)
                    })
                    .unwrap()
            })
            .collect();
        assert_eq!(shown, [[1; 32], [6; 32]]);
        let listed = people::list(&m.conn, m.model, View::Library).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].faces, 2);
        let cover = listed[0].cover.unwrap();
        assert_eq!(
            faces::of_person(&m.conn, m.person, View::Library).unwrap()[0],
            cover
        );
    }
}
