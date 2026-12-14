# Query pack: dexterous hands (robotics / embodied AI)

Tested on the 2025-01 … 2026-12 window (5,834 papers, 97.7 % mention a query term).

## Pitfalls found on real data

- **arXiv drops the stopword "in"**: `abs:"in-hand"` behaves like `abs:hand` and matches "on the other hand".
  Use full phrases such as `"in-hand manipulation"`. Avoid `"in-hand object"` / `"in-hand pose"` too (they
  turn into "hand object" / "hand pose" and pull in computer-vision papers).
- **OpenAlex `search=` is full-text search** → most hits are off-topic. The adapter now uses
  `title_and_abstract.search`. Without `RAE_OPENALEX_API_KEY` it pages with `page=` (≤ 10,000 hits per query;
  split long windows into quarters).
- **"multi-finger"** also matches GaN HEMT / MOSFET / HBT transistor and power-amplifier layouts; **"dexterity"** matches surgery/rehabilitation.
  The relevance rule below removes those.
- **Do not require a context word for unambiguous terms.** A strict `--context` check dropped real
  dexterous-hand papers whose abstract never says hand/finger/grasp (e.g. dexterous piano playing). Terms
  given with `--strong` admit a paper on their own; `--exclude` still applies.
- Off-topic papers are **marked excluded, never deleted** (also at ingest). Re-running
  `rae domain-relevance ... --apply` with a looser rule restores them without re-fetching;
  `--relink-all` clears every exclusion. `rae coverage` reports the excluded counts by reason.
- Journals with year-only dates are stored as `YYYY-01-01` (visible as a January spike).

## Commands

```bash
D="Dexterous Hands"
rae domain-add "$D"
rae domain-relevance "$D" \
  --any dexterous --any dexterity --any "multi-fingered" --any multifingered --any "multi-finger" \
  --any "in-hand manipulation" --any "in-hand reorientation" --any "in-hand rotation" \
  --any "robotic hand*" --any "robot hand*" --any "anthropomorphic hand*" --any "humanoid hand*" \
  --any "five-fingered" --any "Shadow Hand" --any "Allegro" --any "LEAP Hand" --any "prosthetic hand*" \
  --any "hand retargeting" \
  --context "hand*" --context "finger*" --context "grasp*" --context "manipulat*" --context gripper* \
  --strong dexterous --strong "in-hand manipulation" --strong "in-hand reorientation" \
  --strong "multi-fingered hand*" --strong "Allegro hand" --strong "LEAP Hand" --strong "Shadow Hand" \
  --exclude HEMT --exclude transistor* --exclude MOSFET* --exclude "power amplifier*" --exclude "gate layout" \
  --exclude HBT* --exclude DHBT* --exclude wellbore --exclude "hydraulic fracturing" \
  --dry-run   # then the same command with --apply

Q='all:dexterous OR all:dexterity OR all:"multi-fingered" OR all:multifingered OR all:"multi-finger" OR all:"in-hand manipulation" OR all:"in-hand reorientation" OR all:"in-hand rotation" OR all:"robotic hand" OR all:"robot hand" OR all:"robotic hands" OR all:"robot hands" OR all:"anthropomorphic hand" OR all:"humanoid hand" OR all:"five-fingered" OR all:"Shadow Hand" OR all:"Allegro hand" OR all:"LEAP hand" OR all:"prosthetic hand" OR all:"hand retargeting" OR all:"dexterous hand"'
# one window per month so each result set pages completely; rerun a month until fetched == source_total
rae ingest "$D" --source arxiv -q "$Q" --since 2026-01-01 --until 2026-01-31 --max-papers 10000

# conference / journal versions
rae ingest "$D" --source semantic_scholar --since 2025-01-01 --until 2026-12-31 --max-papers 30000 \
  --opt "fields_of_study=Computer Science,Engineering" \
  -q 'dexterous | dexterity | "multi-fingered" | "multifingered" | "in-hand manipulation" | "robotic hand" | "robot hand" | "anthropomorphic hand" | "humanoid hand" | "five-fingered" | "Shadow Hand" | "Allegro hand" | "LEAP hand" | "prosthetic hand"'
rae ingest "$D" --source openalex --since 2026-01-01 --until 2026-03-31 --max-papers 10000 \
  --opt "extra_filter=primary_topic.field.id:17|22" \
  -q 'dexterous OR dexterity OR "multi-fingered" OR "in-hand manipulation" OR "robotic hand" OR "robot hand" OR "anthropomorphic hand" OR "humanoid hand" OR "five-fingered" OR "prosthetic hand"'

rae coverage "$D"
```
