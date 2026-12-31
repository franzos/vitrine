use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::config::{Delete, DeleteMode};

/// Bytes of argv per command invocation, well under Linux's 128 KiB per-argument and 2 MiB total limits.
const ARGV_BUDGET: usize = 64 * 1024;

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    /// Paths no longer on disk.
    pub gone: Vec<PathBuf>,
    /// Paths still on disk, or whose existence could not be checked.
    pub failed: Vec<PathBuf>,
    /// First error reported by the backend.
    pub error: Option<String>,
}

/// Deletes `paths` through the configured backend, then sorts them by whether they are still on disk.
#[must_use]
pub fn run(cfg: &Delete, paths: &[PathBuf]) -> Outcome {
    let error = match cfg.mode {
        DeleteMode::Trash => move_to_trash(paths),
        DeleteMode::Command => run_command(&cfg.command, paths, ARGV_BUDGET),
    };
    let (gone, failed) = paths.iter().cloned().partition(|p| is_gone(p));
    Outcome {
        gone,
        failed,
        error,
    }
}

/// A dangling symlink is still on disk.
fn is_gone(path: &Path) -> bool {
    matches!(path.symlink_metadata(), Err(e) if e.kind() == std::io::ErrorKind::NotFound)
}

/// Tries every path; returns the first error of one still on disk.
fn move_to_trash(paths: &[PathBuf]) -> Option<String> {
    let mut first_error = None;
    for path in paths {
        if let Err(e) = trash::delete(path)
            && !is_gone(path)
        {
            first_error.get_or_insert(e.to_string());
        }
    }
    first_error
}

/// Runs `command` with `paths` appended, split into invocations of at most `budget` argv bytes; returns the first error.
pub(crate) fn run_command(command: &[String], paths: &[PathBuf], budget: usize) -> Option<String> {
    let Some((program, args)) = command.split_first() else {
        return Some("no delete command configured".to_owned());
    };
    let base: usize = command.iter().map(|a| a.len() + 1).sum();
    let mut first_error = None;
    for chunk in chunks(paths, budget.saturating_sub(base)) {
        if let Some(e) = invoke(program, args, chunk) {
            first_error.get_or_insert(e);
        }
    }
    first_error
}

fn invoke(program: &str, args: &[String], paths: &[PathBuf]) -> Option<String> {
    let output = Command::new(program)
        .args(args)
        .args(paths)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output();
    match output {
        Err(e) => Some(format!("cannot run {program}: {e}")),
        Ok(out) if out.status.success() => None,
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            Some(
                stderr
                    .lines()
                    .map(str::trim)
                    .find(|l| !l.is_empty())
                    .map_or_else(
                        || format!("{program} failed: {}", out.status),
                        str::to_owned,
                    ),
            )
        }
    }
}

/// Splits `paths` into runs whose argv bytes fit `budget`; a path larger than the budget gets its own run.
fn chunks(paths: &[PathBuf], budget: usize) -> Vec<&[PathBuf]> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut used = 0;
    for (i, path) in paths.iter().enumerate() {
        let len = arg_len(path);
        if i > start && used + len > budget {
            out.push(&paths[start..i]);
            start = i;
            used = 0;
        }
        used += len;
    }
    if start < paths.len() {
        out.push(&paths[start..]);
    }
    out
}

fn arg_len(path: &Path) -> usize {
    path.as_os_str().len() + 1
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    fn files(dir: &Path, n: usize) -> Vec<PathBuf> {
        (0..n)
            .map(|i| {
                let p = dir.join(format!("img-{i:03}.jpg"));
                fs::write(&p, b"x").unwrap();
                p
            })
            .collect()
    }

    fn command(argv: &[&str]) -> Delete {
        Delete {
            mode: DeleteMode::Command,
            command: argv.iter().map(|&s| s.to_owned()).collect(),
        }
    }

    #[test]
    fn rm_deletes_all() {
        let dir = tempfile::tempdir().unwrap();
        let paths = files(dir.path(), 3);
        let outcome = run(&command(&["rm", "--"]), &paths);
        assert_eq!(outcome.gone, paths);
        assert!(outcome.failed.is_empty());
        assert_eq!(outcome.error, None);
    }

    #[test]
    fn failing_command_keeps_files() {
        let dir = tempfile::tempdir().unwrap();
        let paths = files(dir.path(), 3);
        let outcome = run(&command(&["false"]), &paths);
        assert!(outcome.gone.is_empty());
        assert_eq!(outcome.failed, paths);
        assert!(outcome.error.is_some());
        assert!(paths.iter().all(|p| p.exists()));
    }

    #[test]
    fn missing_program_reported() {
        let dir = tempfile::tempdir().unwrap();
        let paths = files(dir.path(), 1);
        let outcome = run(&command(&["/nonexistent/vitrine-delete"]), &paths);
        assert_eq!(outcome.failed, paths);
        assert!(outcome.error.unwrap().starts_with("cannot run"));
    }

    #[test]
    fn partial_delete_splits_and_reports_stderr() {
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("del.sh");
        fs::write(
            &script,
            "#!/bin/sh\nfor p; do case \"${p##*/}\" in keep*) echo \"refused $p\" >&2; st=1;; *) rm -- \"$p\";; esac; done\nexit ${st:-0}\n",
        )
        .unwrap();
        let drop = files(dir.path(), 2);
        let keep = dir.path().join("keep.jpg");
        fs::write(&keep, b"x").unwrap();
        let paths = vec![drop[0].clone(), keep.clone(), drop[1].clone()];

        // running a just written script directly can fail with "Text file busy" while another test forks
        let outcome = run(&command(&["sh", script.to_str().unwrap()]), &paths);
        assert_eq!(outcome.gone, drop, "{:?}", outcome.error);
        assert_eq!(outcome.failed, std::slice::from_ref(&keep));
        assert_eq!(
            outcome.error.as_deref(),
            Some(format!("refused {}", keep.display()).as_str())
        );
        assert!(keep.exists());
    }

    #[test]
    fn command_runs_once_per_chunk() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("calls");
        let script = dir.path().join("count.sh");
        fs::write(
            &script,
            format!(
                "#!/bin/sh\necho \"$#\" >> '{}'\nrm -- \"$@\"\n",
                log.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
        let paths = files(dir.path(), 20);
        let argv = vec![script.to_str().unwrap().to_owned()];
        let per_path = arg_len(&paths[0]);
        let budget = argv[0].len() + 1 + 6 * per_path;

        assert_eq!(run_command(&argv, &paths, budget), None);
        let calls: Vec<usize> = fs::read_to_string(&log)
            .unwrap()
            .lines()
            .map(|l| l.parse().unwrap())
            .collect();
        assert_eq!(calls, [6, 6, 6, 2]);
        assert!(paths.iter().all(|p| !p.exists()));
    }

    #[test]
    #[ignore = "moves one scratch file into the real home trash, then removes it from there"]
    fn trash_moves_into_the_home_trash() {
        let home = PathBuf::from(std::env::var_os("HOME").unwrap());
        // the home trash takes only files from the home file system
        let dir = tempfile::Builder::new()
            .prefix("vitrine-trash-test-")
            .tempdir_in(&home)
            .unwrap();
        let name = format!("{}.jpg", dir.path().file_name().unwrap().to_str().unwrap());
        let file = dir.path().join(&name);
        fs::write(&file, b"x").unwrap();

        let outcome = run(&Delete::default(), std::slice::from_ref(&file));
        let trash = std::env::var_os("XDG_DATA_HOME")
            .map_or_else(|| home.join(".local/share"), PathBuf::from)
            .join("Trash");
        let trashed = trash.join("files").join(&name);
        let info = trash.join("info").join(format!("{name}.trashinfo"));
        let found = (trashed.exists(), info.exists());
        _ = fs::remove_file(&trashed);
        _ = fs::remove_file(&info);

        assert_eq!(
            outcome,
            Outcome {
                gone: vec![file],
                failed: Vec::new(),
                error: None,
            }
        );
        assert_eq!(found, (true, true), "{}", trashed.display());
    }

    #[test]
    #[ignore = "moves one file into the trash; needs XDG_DATA_HOME below the temp dir"]
    fn trash_goes_on_after_a_path_that_fails() {
        let data_home = PathBuf::from(std::env::var_os("XDG_DATA_HOME").unwrap_or_default());
        if !data_home.starts_with(std::env::temp_dir()) {
            eprintln!("skipping: XDG_DATA_HOME is not below the temp dir");
            return;
        }
        // on the file system of the home trash, so no other trash is used
        let dir = tempfile::tempdir_in(&data_home).unwrap();
        let bad = dir.path().join("no-folder/a.jpg");
        let good = files(dir.path(), 1).remove(0);

        let outcome = run(&Delete::default(), &[bad.clone(), good.clone()]);
        assert_eq!(outcome.gone, [bad, good.clone()]);
        assert!(outcome.failed.is_empty());
        assert_eq!(outcome.error, None);
        let trashed = data_home
            .join("Trash/files")
            .join(good.file_name().unwrap());
        assert!(trashed.exists(), "{}", trashed.display());
    }

    #[test]
    fn oversized_path_gets_own_chunk() {
        let paths: Vec<PathBuf> = ["a", "bbbbbbbbbb", "c"].iter().map(PathBuf::from).collect();
        let lens: Vec<usize> = chunks(&paths, 4).iter().map(|c| c.len()).collect();
        assert_eq!(lens, [1, 1, 1]);
        assert_eq!(chunks(&[], 4).len(), 0);
    }
}
