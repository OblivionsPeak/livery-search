# Livery Search

Visual search over your iRacing livery library. Type what you want in plain English —
*"matte black with no sponsors"*, *"Gulf scheme"*, *"neon green and purple"* — and get
ranked results out of the paints already on your machine.

Runs entirely locally. No account, no login, nothing leaves the box.

```
run.bat        ->  http://localhost:4770
```

## Why it works without metadata

Downloaded liveries carry no searchable information at all. They land on disk as
`car_<customer_id>.tga` — no title, no painter, no tags. There is nothing to text-match
against.

So search runs on **pixels** instead. Every livery is encoded with OpenCLIP
(`ViT-L-14`), queries are encoded into the same vector space, and results are ranked by
cosine similarity. Colour, pattern, and style all work. This also means "more like this"
is the same operation with an image vector instead of a text one.

Worth knowing: these files are UV-unwrapped templates, not photos of cars. CLIP reads
colour and pattern from them very well, and car-level semantics ("rear wing", "roof
number") much less well. Colour and style queries are where it shines.

## Layout

| Path | What it does |
|---|---|
| `liverysearch/scan.py` | Finds liveries in the iRacing paint folder |
| `liverysearch/embed.py` | CLIP encoding + WebP thumbnails + palette extraction |
| `liverysearch/index.py` | Search, similarity, duplicate detection |
| `liverysearch/crawl.py` | Trading Paints catalog crawler (opt-in) |
| `liverysearch/cars.py` | Paint-folder → car name / class mapping |
| `app.py` | Flask UI on port 4770 |

## Paint folder facts

Learned the hard way; both of these will silently wreck an index:

* **Team liveries are `car_team_<id>.tga`, not `team_<id>.tga`.** The unofficial Trading
  Paints docs imply otherwise. They're usually the majority of a library — on the
  machine this was built against, 475 of 737.
* **`car_*` is not a safe glob.** `car_spec_`, `car_num_`, and `car_decal_` all match it.
  Only `car_<digits>.tga` and `car_team_<digits>.tga` are full liveries.

## Indexing

```
reindex.bat              # incremental — only new/changed liveries
reindex.bat --force      # re-encode everything
```

Encoding runs at roughly 6.6 liveries/sec on an RTX 5070. Re-runs skip anything already
encoded at the same mtime, so adding a few paints takes seconds.

## Trading Paints crawler (opt-in)

Extends the index past what you personally own.

```
python -m liverysearch.crawl discover                      # car model id map
python -m liverysearch.crawl catalog --car bmwm4gt3 --pages 3
```

**Read before using.** Trading Paints has no official API, so this uses the endpoints
their showroom uses. Their `robots.txt` disallows `/js`, and the catalog JSON lives at
`/js/showroom.php` — crawling it goes against their stated crawler policy. Discovery
(`/showroom`) is on an allowed path.

It is therefore deliberately conservative: one request at a time, a 2-second floor
between requests, an identifying User-Agent, backoff on 429/5xx, and results cached to
disk so re-runs cost nothing. **Don't lower `--delay`.** If you want catalog breadth at
real scale, email Trading Paints for access rather than turning this up.

Endpoints are undocumented and may change without warning; crawler failures never
affect the local index.

## Environment

Shares `photo-culler`'s venv by default (torch 2.10 + cu128, open_clip 3.3) to avoid a
second 3GB torch install. `run.bat` prefers a local `venv\` if you create one with
`setup_windows.bat`.
