# Content

Status: design. Today all content is in git: two phrasing grammars, about
9 KB together. The rest of this note decides where content goes as it grows.

## The kinds of content

Every domain carries English, if only in its framings. Four kinds, very
different in size:

| Kind | Example | Size | Where |
|---|---|---|---|
| code | domains, framings, tasks | small | git |
| phrasing grammars | `ask.add`, `instruct.json` | kilobytes per domain | git |
| slot corpora | names, places, objects, units | kilobytes to megabytes | git if small, pinned external if not |
| real passages and tables | paragraphs to read, photographs as backdrops | gigabytes | pinned external |

## Grammars are the compression

A grammar is far smaller than the text it produces. Arithmetic's question
rules are a few kilobytes and give over a hundred question forms per task
before instructions and answer formats multiply them. Even a large pool
grown by a language model offline (50,000 phrasings at 80 bytes each) is
4 MB raw and around 1 MB compressed, which git handles without strain.

Phrasing must stay in git, whatever its size, because it is reviewed like
code ([scenes.md](scenes.md)) and review happens on diffs. Which means:

- **Grammars over lists.** A pool grown offline gets folded into rules
  where it can be, which keeps it small and keeps reviewers reading rules
  rather than thousands of near-duplicate lines.
- **One item per line, in a stable order.** So a diff shows what changed.
- **A size budget per domain.** A domain whose phrasing passes a couple of
  megabytes is a sign it should be a grammar.

## Pinned external content

Slot corpora come from maintained upstreams (Unicode CLDR, GeoNames,
Wikidata, census name lists, WordNet). Small extracts of them live in git
next to the script that made them. Larger extracts, and real passages, live
outside the repository:

- **Hosted as a Hugging Face dataset repo,** private while odtrta is.
  Praxis already depends on the Hub, so this adds no infrastructure, and the
  Hub versions files by commit and serves large ones from a CDN.
- **Pinned by revision and hash.** A domain names each file by repo,
  revision and SHA-256. The first use downloads it into a local cache and
  checks the hash; after that it's offline. The pin is part of the domain's
  version, so an id still rebuilds its document exactly.
- **Rebuildable from upstream.** The extraction script lives in git, so
  the hosted file is a cache of a computation, not a source of truth.
- **Licensed per file.** Documents built from external content carry its
  license (`Document.license`), and consumers can filter by it.

## Why not IPFS or BitTorrent

What they offer that matters here is content addressing: a file named by
its hash can't change under you. A SHA-256 pin gives that on any host.
What they add is operational: peers, pinning services, availability to
worry about, all for a few gigabytes that an ordinary host serves easily.
Because files are named by hash rather than by URL, moving hosts later is
a change of address, not of data.

Git LFS in this repository is out too: it bloats clones, has quotas on
GitHub, and LFS files wouldn't ship in the wheel anyway.

## Packaging

The wheel carries code, grammars and small extracts, and stays well under
PyPI's limits (a budget of about 10 MB in all). External content never
ships in the wheel; it's fetched on first use, so a domain that needs it
works offline once it has run once.

## Next

- A small fetch-and-verify module, written when the first domain needs
  external content (word problems with names and objects, or real
  passages for reading tasks; see [chat.md](chat.md)). Not before.

## To judge

- Whether phrasing grown by a language model is stored as grammar rules
  (compact, reviewable, more work to fold) or flat lists (simple, larger).
- The size budget per domain.
- The Hub organization and repo naming, and when the repo goes public.
