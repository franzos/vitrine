# vitrine

My photos land in a dated folder tree via [shelf](https://github.com/franzos/shelf), which moves and deduplicates them but doesn't help me look at them. vitrine is a local viewer over that tree: folders on the left, thumbnails in the middle, a single image on Enter. On top of that it filters by place ("everything from Lisbon", "what haven't I placed yet") and, optionally, by face ("photos with these two people").

vitrine never modifies image files, and deletes them only when you ask. It keeps a catalog database, a thumbnail cache and a place-name database, nothing else. Apart from `geo fetch` and `faces fetch`, it doesn't use the network.

![vitrine: folder tree, thumbnail grid and the people panel](assets/screenshot.jpg)

- Images: JPEG, PNG, WebP, GIF (first frame), TIFF, HEIC, AVIF, JXL, and RAW (DNG, Nikon, Sony, Panasonic, Olympus, Fujifilm) via the embedded preview.
- Videos get a thumbnail, a duration badge and their capture date; Enter in the viewer opens them in the configured player. This needs `ffmpeg` and `ffprobe` on `PATH`; without them, videos show as placeholders. Faces and locations don't apply to videos.

## Install

| Method | Command |
|--------|---------|
| Debian/Ubuntu | Download the [`.deb`](https://github.com/franzos/vitrine/releases) - `sudo apt install ./vitrine_*_amd64.deb` |
| Binary | Download [`vitrine-x86_64-unknown-linux-gnu.tar.gz`](https://github.com/franzos/vitrine/releases) and put `vitrine` on your `PATH` |
| Guix, Cargo | See [Building](#building) |

The release builds are Linux x86_64 only and need glibc 2.39 or newer (Ubuntu 24.04, Debian 13). The plain binary also needs libde265 and dav1d installed; the `.deb` pulls them in. For videos, install `ffmpeg`.

## Usage

```bash
vitrine                  # open the configured roots
vitrine ~/Pictures       # open one folder, configured or not
vitrine index            # index the configured roots, no GUI
vitrine index ~/Pictures # index one folder
vitrine index --retry-errors # also reread files that failed before
vitrine status           # paths, catalog counts, last run's counters
vitrine geo fetch        # download the GeoNames place names (see Locations below)
vitrine faces fetch      # download the face models (see the license note below)
vitrine faces recluster  # regroup faces from scratch, keeping manual edits
```

The GUI indexes in the background on start and on "Rescan". Files that couldn't be read are skipped until they change; "Rescan" and `vitrine index --retry-errors` try them again (failed videos only with `ffmpeg` installed). Only one indexer runs at a time; if `vitrine index` is busy in a terminal, the GUI waits for it.

| Key | Action |
| --- | --- |
| Enter, double-click | open the image |
| Enter, in the viewer | play a video in the configured player |
| Ctrl-click, Shift-click | add one image to the selection, or a range |
| Ctrl-A | select every image in the current set |
| Left, Right | step through the current (filtered) set |
| Escape | back to the grid |
| `0` / `1` | fit / 100% |
| `O` | open the current set in the external viewer |
| `H`, in the viewer | hide the image, or unhide it in the Hidden view |
| Delete | delete the selection, else the current image, after asking |
| Ctrl `+` / `-` / `0`, Ctrl-scroll | bigger / smaller / default thumbnails |

The viewer can also reveal the image in the file manager.

The slider at the bottom right sets the thumbnail size, from 96 to 384 px. The size and the window size are kept across restarts in `$XDG_DATA_HOME/vitrine/app.ron`.

### Hide, delete, defects

The filter bar starts with three views; the other filters apply inside each:

- **Library**: everything that isn't hidden.
- **Hidden**: images you hid. Hidden images don't show in the grid, the map, folder and place counts, events or people counts. A face still counts if another, visible copy of the same photo carries it.
- **Defect**: files the indexer couldn't read (hash, metadata or thumbnail failed). The info panel shows the error. A common case is macOS AppleDouble files (`._IMG_1234.jpg`, 4 KB of Finder metadata) that a copy picked up as photos.

Hide and Delete act on the selection, else the current image, from the toolbar, the tile's right-click menu or the viewer. Hide is a flag in the catalog: the file stays where it is, and Unhide brings it back. It survives moves, but not new content at the same path.

Delete always asks first. By default it moves the files to the trash (the freedesktop one, so the file manager can restore them); `[delete]` in the config can run a command instead. Afterwards vitrine checks each file on disk: the ones that are gone are marked missing, the rest stay and the status line says why ("2 deleted, 1 failed: ..."). A file that changed on disk since it was shown isn't deleted; rescan first.

Deleting also removes the photo's thumbnails, unless another copy of it is left. Its faces, names and location stay in the catalog, so a photo you restore from the trash still has them after the next index run.

Rerunning the index over an unchanged tree is quick. Moved files keep their thumbnails and faces. Files that disappear are marked missing, not deleted, so an unmounted disk doesn't wipe the names you gave people.

## Config

`~/.config/vitrine/config.toml`. Every key is optional; these are the defaults:

```toml
roots = []                  # absolute paths, ~ is expanded

[faces]
enabled = false
device = "cpu"              # the only device; inference runs on the CPU
cluster_threshold = 0.62    # max cosine distance for two faces to be neighbours
min_neighbours = 2          # neighbours a face needs to start a new person
merge_threshold = 0.25      # max cosine distance between two people's mean embeddings to merge them
min_score = 0.5             # min detection score
min_face_size = 40          # min shorter box side, in source pixels

[geo]
event_gap_hours = 6         # max gap between two capture times in one event

[viewer]
external = ["oculante"]     # image paths are appended
player = ["xdg-open"]       # the video path is appended

[delete]
mode = "trash"              # or "command"
command = []                # with mode = "command": image paths are appended
```

The catalog, the models and `geo.db` live in `$XDG_DATA_HOME/vitrine/`, thumbnails in `$XDG_CACHE_HOME/vitrine/thumbs.db`. The thumbnail cache is safe to delete; it's rebuilt on demand.

## Faces

Off by default. To turn it on:

1. `vitrine faces fetch`
2. Set `faces.enabled = true`.
3. `vitrine index` (or open the GUI).

Inference runs in-process on the CPU through [tract](https://github.com/sonos/tract), so there's no runtime library to install.

**License note:** the models are InsightFace's buffalo_l set. They aren't mine and aren't licensed for commercial use. From the [InsightFace README](https://github.com/deepinsight/insightface#license): "The training data containing the annotation (and the models trained with these data) are available for non-commercial research purposes only." So they're never bundled: `faces fetch` prints that note, downloads them and checks their hashes.

Faces are grouped into people automatically, much like [Immich](https://immich.app/) does it. In the people panel you can name, merge and ignore people, remove a face from a person, and mark a detection as "not a face". Manual edits always win; reclustering and later index runs never undo them.

Clustering isn't perfect. Small or blurry faces stay unassigned, and one person with different looks (hair, beard, glasses, twenty years apart) often comes out as several people. vitrine merges people whose faces are close enough (`merge_threshold`), but never two named people; the rest you merge by hand.

With faces on, the filter bar narrows the grid by face count (0, 1, 2, 3+), by people (images with everyone selected), or to unknown faces. Face and place filters combine.

## Locations

Most of my photos have no GPS. A sample of 1,500 from my library had coordinates on 98, nearly all from old iPhones; the Fujifilm, Sony and Pixel shots carry none. So locations are mostly set by hand, at city or town level, and vitrine tries to keep that to a few clicks per trip.

`vitrine geo fetch` downloads the place names from GeoNames and builds `geo.db`. `--coverage` picks how much goes in:

| Coverage | Places | Download | `geo.db` |
|---|---|---|---|
| `cities` (default) | every place with 1,000+ people, about 165,000 | 10 MB | 60 MB |
| `islands` | `cities` plus inhabited islands with 1,000+ people | 430 MB | 60 MB |
| `full` | every populated place and inhabited island, about 5 million | 420 MB | 1.1 GB |

Pick `islands` if you've been to places like the Maldives: GeoNames files many inhabited islands as islands rather than towns, so `cities` leaves them out. A rerun replaces `geo.db` only once the new one is complete; restart the GUI to pick it up.

Place data is from [GeoNames](https://www.geonames.org/), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `geo fetch` prints that attribution.

**From EXIF:** indexing reads each image's GPS position and resolves it to the nearest place. Positions read before the first `geo fetch` resolve on the next index run. There's no distance cap, so a photo taken at sea gets the nearest town, and one near a border can get the town across it.

**By hand:** in the viewer, "Info" (or `I`) opens a panel with the image's place and whether it came from EXIF or was set manually. "Change location..." searches by name, including alternate names ("Lisboa", "München" and "Munich" all work), lists recently used places and can remove the location. In the grid, "Set location" applies a place to the selection, or to the image under the cursor.

**Events:** after you set a place, vitrine finds the photos taken around the same time (no more than `event_gap_hours` apart, across all folders) and offers to apply the place to those that have none yet. Show event lets you check them first. Photos without an EXIF capture time fall back to a `YYYY-MM-DD` file name prefix, as shelf writes it, and group by day. Nothing changes without your confirmation, and photos that already have a place are left alone.

Manual always wins: an index run never replaces a place you set, and clearing a place keeps the EXIF position from coming back. Deleting `geo.db` loses the search, not your tags. Locations are never written back to the files.

The filter bar narrows the grid by country, region and city, or to images with no location. `vitrine status` shows how many images are located, from EXIF and by hand, and how many still wait for `geo.db`.

## Map

The country and city filters work when I know where I'm looking. The map answers the other question: where did I take photos at all. "Map" in the top bar swaps the grid for a world map of whatever the grid would show, so all filters apply.

A place set by hand wins over EXIF, so a photo you set to Porto shows in Porto. Images marked "no location", or with a manual place that has no coordinates, stay off the map. Nearby images are grouped into clusters with a count and a thumbnail.

- **Drag** pans, **scroll** zooms around the pointer, **double-click** zooms in.
- **Click a cluster** to filter the grid to its area. The filter bar shows it as "Area"; "Remove" or "Clear filters" drops it. Back on the map, the view stays where you left it, with the area outlined.
- **Show on map** in the viewer's info panel opens the map centred on that image.

The map works offline. The basemap is [Natural Earth](https://www.naturalearthdata.com/) 1:50m (land, lakes, borders and country names), compiled into the binary. That's enough from the whole world down to a region; zoom in further and the coastlines get coarse (1:50m puts central Lisbon in the Tagus). City names come from `geo.db`; without it, the map works, just without them.

## shelf

To index new photos after each `shelf run`, add this to the shelf profile:

```toml
[post_run]
command = ["vitrine", "index"]
```

vitrine doesn't read shelf's database; it walks the configured roots again.

Deleting a file behind shelf's back leaves a placement row for a file that's gone, and `shelf verify` reports it. `shelf retire` deletes the file, drops the row and keeps shelf from placing that photo again on the next run. To delete through it from vitrine:

```toml
[delete]
mode = "command"
command = ["shelf", "retire", "photos", "--"]
```

`photos` is the shelf profile. The source file is left alone.

## Building

Needs Rust 1.95+, libheif 1.23+ (1.23.7 or later recommended, for its security fixes) and libjpeg-turbo 3 (via pkg-config), and at runtime `ffmpeg`/`ffprobe` for videos. On Guix, the manifest provides all of it:

```bash
guix shell -m manifest.scm -- cargo build --release
guix shell -m manifest.scm -- cargo test
```

If your distro ships older libheif or libjpeg-turbo, `cargo build --release --features vendored` builds both from source and links them statically. That needs `cmake` and `nasm`, plus the libde265 and dav1d headers for HEIC and AVIF. The release packages are built this way.

For a menu entry, copy `assets/com.gofranz.vitrine.desktop` to `~/.local/share/applications/` and `assets/com.gofranz.vitrine.svg` to `~/.local/share/icons/hicolor/scalable/apps/`. The `.deb` installs both.

Guix's Rust 1.95 ships without rustfmt, clippy and rustdoc, so doctests are off and `cargo fmt` / `cargo clippy` need a separate toolchain.

## License

GPL-3.0-only. The image loader and the tiled GL renderer are adapted from [oculante](https://github.com/woelper/oculante) (MIT); see `NOTICE`. The basemap is made with [Natural Earth](https://www.naturalearthdata.com/) (public domain); `examples/pack_basemap.rs` builds `assets/basemap.vmap` from its 1:50m data.
