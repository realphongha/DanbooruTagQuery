# TODO: tags <=> natural language

**Status (2026-12-31): go, with the simple plan below.** The output is a draft that a person edits, so small
mistakes are fine. Everything after the simple plan is background: use its prompt (section 4), skip the rest.

## Simple plan: one script (~150 lines), then train

**Files to copy to the training box** (git-ignored, so `git pull` does not bring them):
`data/danbooru2025_mini150k_train.parquet` (35 MB) and `data/tag_to_id.json`.

**Tag notes and groups:** two files from
[booru-prompt-gallery](https://github.com/Mexes-GM/booru-prompt-gallery), the same ones the pilot used. The repo
is AGPL-3.0, so download them into `data/` (git-ignored) and do not commit them:

```bash
U=https://raw.githubusercontent.com/Mexes-GM/booru-prompt-gallery/dcf15a2ec2d2dd7408e41ab01367c52f500f8664/public
curl -fL -o data/natural-prompt-phrases.json $U/natural-prompt-phrases.json   # notes
curl -fL -o data/tags-core.json $U/tags-core.json                             # groups
```

**Gemma server** (what the pilot used; needs a llama.cpp recent enough for Gemma 4):

```bash
llama-server -m gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf --host 127.0.0.1 --port 18345 \
  -ngl 99 -c 16384 -np 4 --jinja      # model: unsloth/gemma-4-26B-A4B-it-qat-GGUF
```

Request settings: temperature 0.4, top_p 0.95, top_k 64, `response_format: {"type": "json_object"}`,
`chat_template_kwargs: {"enable_thinking": false}`, 4 requests at a time.

**Script `tools/build_nl_pairs.py`:**

1. [ ] Keep images with exactly one of `1girl`, `1boy`, `1other`, `no_humans`, no other count tag, and at most
       one character. Groups were wrong in 13 of 15 pilot texts.
2. [ ] Age filter (do not skip): drop `oppai_loli`, `onee-loli`, `onee-shota` at every rating. Drop `q`/`e` rows
       with `child`, `aged_down`, `baby`, `teenage`, `kindergarten_uniform`, any school tag (`*school*`,
       `*serafuku*`, `classroom`, `teacher_and_student`), or a character who is a minor in canon.
3. [ ] Pick a style (casual 35%, short 25%, medium 25%, long 15%) and that many random tags: 1-3, 3-7, 8-15,
       16-32. Always keep the count tag and the character. Skip `solo`. Skip a tag when a longer picked tag
       ends with it (`scarf` with `red_scarf`).
4. [ ] Ask Gemma with the system prompt, message format and starter examples in section 4. Build the group
       lines and `NOTES` with `describe()` below.
5. [ ] Drop the text if the JSON is broken or the word rule below hits. No checker model.
6. [ ] Append to `data/nl_pairs.jsonl` with the image id, so a stopped run can continue.
7. [ ] Write two training rows per text, in the format of section 8. The answer tags are the tags sent minus
       `unused`, plus `solo` and the skipped shorter tags.

```python
# word in the text -> it is fine only if a tag matches this
RULE = {
    r"\b(near|nearby|beside|next to)\b": r"near",
    r"\bby an? \w+": None,
    r"\b(holding|holds)\b": r"hold|smoking|cigarette",
    r"\b(sits|sitting)\b": r"sit",
    r"\b(stands|standing)\b": r"stand|tachi-e",
    r"\b(using|uses)\b": r"using",
    r"\b(both|all (four|three)|they (are|have))\b": None,
}

def bad(text, tags):
    tags = " | ".join(tags)
    return any(re.search(w, text, re.I) and not (ok and re.search(ok, tags)) for w, ok in RULE.items())
```

In the pilot this rule alone took one-person texts from 19/65 wrong to 6/52. Expect a bit worse on new texts:
the rule was written after reading those.

```python
NOTE = json.load(open("data/natural-prompt-phrases.json"))
CAT = json.load(open("data/tags-core.json"))
GROUPS = [("LOOKS", "appearance"), ("CLOTHES", "clothing"), ("ITEMS", "equipment"), ("FRAMING", "pose:camera"),
          ("POSE", "pose"), ("CREATURE", "creature"), ("PLACE", "scenery"), ("OTHER", "")]
BAD_NOTES = {"one eye closed", "jirai kei", "mahjong", ";("}     # notes that add facts; extend while reading

def describe(tags):
    """Picked tags (with spaces, without count and character tags) -> group lines + NOTES."""
    groups, notes = {}, []
    for t in tags:
        cat = CAT.get(t, "")
        groups.setdefault(next(g for g, prefix in GROUPS if cat.startswith(prefix)), []).append(t)
        n = NOTE.get(t, {"kind": "none", "text": ""})
        text = n["text"].replace("{pos}", "their")
        adds = re.search(r"holding|own hands", text) and "hold" not in t
        if n["kind"] not in ("none", "keep") and t not in BAD_NOTES and not adds and text not in (t, f"a {t}", f"an {t}"):
            notes.append(f"- {t}: {text}")
    lines = [f"{g}: {', '.join(groups[g])}" for g, _ in GROUPS if g in groups]
    return "\n".join(lines + (["NOTES:"] + notes if notes else []))
```

Tags without a category go to `OTHER`, which is fine. Many tags have no note because they are plain.

**NSFW: not tested yet.** The pilot used `G`-rated images only. In the first 100 texts, include some `q`/`e` rows
and look for:

- refusals or empty text
- softened wording, or tags silently moved to `unused`
- age words: use `woman`/`man` as `PERSON WORD` for these rows, and keep the age filter in step 2

If it refuses or softens, add 2-3 plain-worded examples first. If that is not enough, build the first 5,000 from
`g`/`s` rows only and treat NSFW as a later step.

**Run:**

- [ ] Make 100, including NSFW, and read them. Look for misread tags, notes that add facts (put those in
      `BAD_NOTES`), and the NSFW problems above.
- [ ] Make 5,000 (about 2.5 hours at the pilot's 33 texts per minute). That gives 10,000 training rows.
- [ ] Fully fine-tune Qwen3.5 0.8B for 2-3 epochs (section 8). Hold out 200 images for validation.
- [ ] Try it on ~20 requests typed by a person. Good enough to edit: ship it. Promising: make 20,000. Bad: use
      Gemma directly in the app.

Goal: one small model that does both directions:

- `tags -> text`: `1girl, solo, red_scarf, snowing` -> "Snow falls around a girl in a red scarf."
- `text -> tags`: "cute catgirl in the rain" -> `1girl, cat_ears, rain, ...`, using only our 11,424 tags.

Plan: Gemma 4 26B writes text for tag sets we already have, then Qwen3.5 0.8B is fully fine-tuned on the
pairs. Only a small pilot has been run (section 6).

# Background: the full plan

## Main idea: choose the tags first, then write

Code picks a **subset** of an image's tags and Gemma writes about that subset only. The subset is then the
correct answer for `text -> tags`, so nobody has to guess afterwards which tags the text mentions.

```
image tags -> pick a subset and a style (code) -> write (Gemma) -> check (Gemma + code) -> two training rows
```

The checker matters as much as the writer: a tag the text skipped, or a detail Gemma added, becomes a
wrong label.

## 1. Test set first

- [ ] Write 100-200 requests **by hand**, with the expected tags: casual, detailed, several characters, named
      characters, some NSFW. Never generate these with Gemma and never train on them.
- [ ] Set aside 100 val tag sets for `tags -> text`.
- [ ] Score the baselines: [BooruNL-0.8B](https://huggingface.co/cooperdk/BooruNL-0.8B),
      [DanbotNL-260M](https://huggingface.co/dartags/DanbotNL-2408-260M),
      [SlopPrompt 4B](https://huggingface.co/LoliRimuru/SlopPrompt) (`tags -> text` only), and Gemma 26B
      with a prompt and no training.

If prompted Gemma is already good and fast enough, stop here. Training only buys a smaller, faster model.

## 2. Pick the tags

Source: `data/danbooru2025_mini150k_train.parquet` (150,000 images, none in val, protects rare tags).
Measured on it: 22 / 38 / 67 tags per image (5th / 50th / 95th percentile), 75% of images have a character
tag from the vocab.

| Style | Share | Tags given | Sounds like |
|---|---|---|---|
| casual | 35% | 1-5 | "miku eating ramen at night" |
| short | 25% | 4-10 | one plain sentence |
| medium | 25% | 10-20 | 2-3 sentences |
| long | 15% | up to 40 | 4-8 sentences |

The shares are a starting guess. Casual is the largest because BooruNL trained only on rows with 10+ tags,
and its card blames that for incomplete answers to short prompts.

- [ ] Usually keep the count tag (`1girl`, `2girls`, `no_humans`), so "a girl" has a label to match.
- [ ] If a tag is picked, also put its parents in the **answer** (`cat_ears` -> `animal_ears`), using
      `merge_implications.json` from [TODO_POSTPROCESSING.md](TODO_POSTPROCESSING.md). Do not make Gemma
      write out the parents.
- [ ] Favour rare tags when picking, so the common ones do not fill the whole set.
- [ ] Drop tags that text cannot show naturally (review the list by hand).
- [ ] Limit images with 2+ characters to about 25%. Tags do not say who has the blue hair, so Gemma would guess.
- [ ] Age filter, before anything is sent to Gemma:
  - Drop `oppai_loli`, `onee-loli` and `onee-shota` rows at **every** rating. All three are in our vocab.
  - Drop `q` and `e` rows with `child`, `aged_down`, `baby`, `teenage`, `kindergarten_uniform` or a school
    tag (school tags: 5,414 of 82,360 `q`/`e` rows in the mini set, 7%, so this costs little).
  - Drop `q` and `e` rows with characters who are minors in canon. Tags do not catch these, so this needs a
    character list.

## 3. Prepare each request in code

Do in code whatever has one right answer. Gemma should only write.

- [ ] **Clean the names:** underscores to spaces, `kashima_(kancolle)` -> `Kashima (Kantai Collection)`. A
      `*_(cosplay)` tag is a costume, not the person: send it as `COSTUME`. Merge variants of one character
      (`rapi_(nikke)`, `rapi_(red_hood)_(nikke)`).
- [ ] **Send only the most specific tag:** `red scarf`, not `red scarf` + `scarf`, or the text says it twice.
      Code puts the parent back into the answer.
- [ ] **Do not send `solo`.** It gives forced text like "alone". Code adds it to the answer if the image has it.
- [ ] **Group the tags:** people, looks, clothes, pose, place, framing. Plain lists give jumpy text.
- [ ] **Choose the person word:** girl/boy, or woman/man for `q` and `e` rows. This also teaches that "a
      woman" can mean `1girl`.
- [ ] **Add the notes.** Sources, in order: the Danbooru wiki
      ([danbooru-wiki-2024](https://huggingface.co/datasets/isek-ai/danbooru-wiki-2024), not inspected yet),
      then the phrase dictionary in
      [booru-prompt-gallery](https://github.com/Mexes-GM/booru-prompt-gallery)
      (`public/natural-prompt-phrases.json`, 29,222 entries).
  - It covers 4,339 of our 8,030 general tags (54%, and 55% by use). Most gaps are plain ones such as
    `long_hair`, which need no note.
  - Do not trust it blindly, since some phrases add facts: `clothes_lift` -> "lifted up by {pos} own hands",
    `one_eye_closed` -> "winking", `jirai_kei` -> "in pink and black with ruffles".
  - It marks 89 of our tags as `none` (nothing a picture shows, such as `sexually_suggestive`). Good start for
    the drop list, but review it: `no_humans` is on it, and we want to keep that one.
  - The repo is AGPL-3.0. Decide whether that is fine before copying its data into ours. Using it to check
    our own notes avoids the question.
- [ ] Keep notes to one line, save as `data/tag_notes.json`, and hand-check the 200 most used.

## 4. Writer prompt (v1, tested in pilot 1)

Settings: thinking off for the first pilot. Google recommends temperature 1.0, top_p 0.95, top_k 64 for all
uses; the gallery uses 0.4 to stay close to the tags. Try both. With thinking off, the 26B can still emit an
empty thought block, so strip `<|channel>thought ... <channel|>` before reading the JSON.

### System prompt (the same for every request)

```text
You turn Danbooru tags into natural English. You have not seen the picture. The tags and notes are
everything you know about it.

Your text will teach a model which words match which tags. A detail you add teaches it something false, and
a tag you leave out teaches it to miss things. Being accurate matters more than being vivid.

# Facts
1. Say every tag. Reword freely, but keep the meaning exactly as strong: "very long hair" is not "long hair",
   and "holding a sword" is not "with a sword nearby".
2. Add nothing. If a reader could draw it and no tag says it, leave it out: colours, materials, clothes,
   objects, body features, expressions, places, time, weather, lighting, camera, art style.
3. Do not explain. No reasons, feelings, personality or story: not "to stay warm", not "shyly".
4. Do not invent how things relate. Tags "cat" and "window" do not say the cat is at the window. Name both
   and leave the link open: "a cat and a window".
5. Follow the note when a tag has one.
6. If a tag cannot be said without guessing, leave it out and list it under "unused".

# People
7. Use the word given in PERSON WORD. Never state or suggest an age.
8. If a character is named, use the name. Add nothing you know about them, even if you are sure: no hair
   colour, outfit, job or relationships.
9. COSTUME means the person is dressed as that character. They are not that character.
10. With several people, give a trait to someone only if the tags settle who has it. Otherwise say "one of
    them has long hair". Never give it to all of them.

# Writing
11. Write like a person, not a list. Put related details in one sentence, and vary how sentences start.
12. Say each thing once.
13. Use plain, direct words, also for adult content. No euphemisms, no metaphors, no exaggeration.
14. Do not write "the image shows", "possibly", "seems to", "captivating", "exudes", "adding a touch of" or
    "overall". Do not use underscores. Do not mention tags or notes.

# Styles
- casual: what someone types into an image search or generator. Fragments, lowercase and missing punctuation
  are fine. 2 to 15 words.
- short: one plain sentence, at most 30 words.
- medium: 2 or 3 sentences.
- long: 4 to 8 sentences. Who it is, then looks, clothes, pose and action, place, framing.
Stop when the tags are used up. Fewer words are better than filler.

# Output
JSON only, with nothing before or after it:
{"text": "...", "unused": []}
```

### User message (built by code)

Leave out empty lines. The examples come first, the real request last.

```text
STYLE: casual
VOICE: impatient, types on a phone
PERSON WORD: girl
PEOPLE: 1girl
CHARACTERS: Hatsune Miku
LOOKS: cat ears
POSE: holding umbrella
PLACE: rain
NOTES:
- cat ears: feline ears on a person, not a real cat
```

Expected: `{"text": "miku with cat ears holding an umbrella in the rain", "unused": []}`

### Starter examples

Send them as earlier user/assistant turns. Write 5-8 per style by hand and rotate 3 per request.

| Style | Tags | Text |
|---|---|---|
| casual | `1girl, cat_ears, rain` | catgirl in the rain |
| casual | `hatsune_miku, 1girl, eating, ramen, night` | miku eating ramen at night |
| short | `1boy, black_hair, glasses, reading, library` | A black-haired boy in glasses is reading in a library. |
| short | `no_humans, cat, window, rain` | There are no people here, just a cat, a window and rain. |
| medium | `1girl, very_long_hair, grey_hair, black_coat, red_scarf, looking_back, snowing` | A girl with very long grey hair looks back over her shoulder while snow falls. She is wearing a black coat and a red scarf. |
| medium | `2girls, blonde_hair, long_hair, holding_hands, beach, sunset` | Two girls hold hands on a beach at sunset. One of them is blonde, and one of them has long hair. |

Always include one **bad/good pair**. It shows rule 2 better than the rule does:

```text
TAGS: 1girl, red scarf, snowing
BAD:  A rosy-cheeked girl pulls her red scarf tight against the cold as soft snow blankets the city.
      (invented: rosy cheeks, pulling the scarf, feeling cold, snow on the ground, the city)
GOOD: Snow falls around a girl in a red scarf.
```

### Variety comes from code, not from the prompt

- [ ] Code picks `VOICE` from ~30 hand-written ones ("artist giving a brief", "not a native speaker", "asks as
      a question"). Voice may change wording, never facts.
- [ ] Shuffle the tags inside each group, and rotate the examples.
- [ ] The author of blind captions found that low variety made the trained model break when a request was
      reworded. Consider writing ~10% of rows with a second model.

## 5. Checker prompt (v1, tested in pilot 1)

A **separate** request with temperature 0. Do not say who wrote the text. Give it the same tags and notes.

```text
You check whether a TEXT says exactly what a list of TAGS says. Do not fix or judge the writing.

Step 1. For every tag, copy the shortest exact phrase from TEXT that says it, or null.
- A reworded phrase counts if the meaning is the same: "catgirl" says "cat ears"; "a girl" or "a woman" says
  "1girl"; a character's name says that character's tag.
- A weaker, stronger or merely related phrase is null: "long hair" does not say "very long hair".
Step 2. List every claim in TEXT that no tag or note supports, as exact phrases. Look for:
- added colours, clothes, objects, places, weather, lighting, expressions
- reasons, feelings, personality, age, backstory
- facts about a named character that are not in the tags
- a trait or action given to a certain person, or to everyone, when the tags do not say whose it is
- an invented link between things: "a cat at the window" from "cat" and "window"

Return JSON only: {"evidence": {"<tag>": "<exact phrase or null>"}, "extra": ["<exact phrase>"]}
```

Then in code:

- [ ] Reject invalid JSON, missing tags, and any evidence phrase that is not really in the text.
- [ ] Reject rows with a non-empty `extra`. Retry once with a new seed, then drop.
- [ ] A tag in `unused` or with null evidence leaves the answer, along with parents only it implied. More than
      one null (not counting `unused`): drop the row. Count `unused` per tag: a tag that is often unused needs
      a better note or belongs on the drop list.
- [ ] Reject underscores, banned phrases, wrong length for the style, age words, and near-duplicate texts.
- [ ] Log every reject reason per style. That tells you which rule to fix.

**Test the checker too:** take ~100 good rows, remove one tag's phrase or insert one false detail, and count
how many it catches. If it misses many, use a different model as the checker.

## 6. Pilot before the big run

- [ ] 200 rows, 50 per style. Read all of them. Fix the prompt, and repeat with **new** rows.
- [ ] Compare on the same 200 tag sets: thinking on/off, and temperature 1.0 vs 0.4. Look at added details,
      variety and rows per minute.
- [ ] Check refusals and softened wording on NSFW separately. If Gemma does this, try better examples before
      a LoRA.
- [ ] Freeze the prompt, give it a version, and save `prompt_version`, model, seed and image id in every row.
- [ ] Measure rows per minute here and estimate the full run from that.

Go on when a hand-read sample of 200 fresh rows has: 95%+ rows with no added detail, 95%+ of tags really
expressed, and casual rows that sound like something a person would type. The 95% is a suggested bar.

### Pilot 1 results (2026-12-31)

`G`-rated images only, Gemma 4 26B Q4 GGUF in llama.cpp, thinking off. 40 tag sets at temperature 0.4 and 1.0,
then 40 **new** sets at 0.4 with a stricter prompt. "Bad" means that Claude, reading the texts, found an added
or wrong fact. Nobody has checked those labels yet. Outputs are in `runs/nl_pilot/` (git-ignored).

| | Bad texts |
|---|---|
| Temperature 0.4 | 16 / 40 |
| Temperature 1.0 | about 21 / 40, with little extra variety |
| 0.4, stricter prompt, new sets | 16 / 40, so more rules did not help |
| Both 0.4 runs, several people | 13 / 15 |
| Both 0.4 runs, one person or none | 19 / 65 |

Checker: found 16/16 removed tags and 13/14 details planted by hand, but only **10 of the 32** real mistakes (a
shorter version that lists only added details). Planted errors were too easy to be a fair test.

A code rule that drops texts using "near", "by a", "holding", "sitting", "standing", "using" or "both" when no
tag says so: with the checker, one-person texts go from 19/65 bad to **4/46** bad, and 4 good texts are lost.
The rule was written after reading these same texts, so confirm it on new ones.

Speed with another job on the GPU: about 33 texts written per minute, so 20k is roughly 10 hours before retries
and checking.

Changes for pilot 2:

- [ ] Temperature 0.4, one person or none only. Add several people later, with a separate recipe.
- [ ] Add the code rule above to the checks in section 5.
- [ ] Merge overlapping tags in code before sending: `black hat` + `fur hat` became two hats, and `fedora` +
      `white headwear` too.
- [ ] Reject images with more named characters than people, and keep one tag per character variant.
- [ ] Fix notes that add facts: `mahjong` -> "a set of mahjong tiles" became "holding" them.
- [ ] Casual texts are accurate but stiff, and mostly ignore `VOICE`. Needs real hand-written examples.
- [ ] Not tested yet: NSFW, thinking on, a different model as checker.

## 7. Full run

- [ ] Local weights already cached: `nvidia/Gemma-4-26B-A4B-NVFP4` (for vLLM) and the unsloth QAT GGUF (for
      llama.cpp). The machine is shared: check free memory first and do not disturb other jobs.
- [ ] Script `tools/build_nl_pairs.py`: resumable, append-only JSONL, output in `data/nl_pairs/`.
- [ ] Put the system prompt first and unchanged in every request, so vLLM can reuse it (prefix caching).
- [ ] Build **20k** accepted rows, train, and score. Then grow to ~120k only if the score still rises.
      BooruNL used 124,252 pairs.
- [ ] Hand-read 100 random accepted rows from each batch.

## 8. Fine-tune Qwen3.5 0.8B

**The 0.8B never sees the writer prompt.** Those rules only shape the data (~650 tokens, Gemma only). Training
teaches the behaviour, so the small model needs just a direction word:

```text
tags: cute catgirl in the rain          -> 1girl cat_ears rain
casual: 1girl cat_ears rain             -> catgirl in the rain
short: / medium: / long:                -> same, longer text
```

- [ ] Each accepted row gives two examples, one per direction, in exactly this format. Use the same format in
      training and in the app. No system prompt, no thinking.
- [ ] Write answer tags in one fixed order (count, character, series, then the rest alphabetically), so the
      model is not punished for order.
- [ ] Keep the output short, since that is where the time goes (one step per token):
  - Separate tags with spaces, not commas. On 5,000 full tag sets the median is 102 tokens instead of 139.
  - Leave out parent tags (`animal_ears` when `cat_ears` is there) and let code add them back. About 9 of 39
    tags per image are implied by others.
- [ ] Split train/val by **image id**, so one image never appears in both.
- [ ] Full fine-tune, 2-3 epochs, loss on the answer only. Keep the checkpoint with the best val F1, not the
      lowest loss.
- [ ] At inference, allow only real tags (constrained decoding), or drop unknown ones as a first version.
- [ ] Free demo on [ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu): Gradio only, load the model on
      `cuda` at the top of the file, set a short `duration`, and stop at ~256 new tokens. `torch.compile` does
      not work there. Visitors get 2 min of GPU a day without an account and 5 min with a free one. Measure
      seconds per request before optimising anything.
- [ ] Optional: let the 15M tag generator add tags the user did not mention, then run `clean`.

## Scoring

| Direction | Measure |
|---|---|
| `text -> tags` | Precision, recall and F1 per request, split by style; share of invalid tags before constraining |
| `tags -> text` | Tags expressed, added details (checker plus a hand-read sample), blind A/B reading against the baselines |

Ship it only if it beats BooruNL and DanbotNL on the hand-written requests. Score on synthetic val rows is
only for debugging: it shows how well the model copies Gemma, not how well it handles people.

## If it does not work

| Problem | Try |
|---|---|
| Fails on real requests, fine on synthetic | Add real human prompts: [Niji 1M](https://huggingface.co/datasets/CaptionEmporium/midjourney-niji-1m-llavanext), keeping only tags the prompt supports |
| Accurate but stiff text | Better examples and voices, then regenerate |
| Not enough rows, or Gemma is too slow | Mix in [blind captions](https://huggingface.co/datasets/dartags/danbooru-2408-blind-captions) (6.3M rows, MIT, also written from tags only). Remove our val ids first |
| 0.8B is too small | Qwen3.5 2B on the same data |
| Gemma misses the meaning of tags | Better tag notes first, LoRA on the 26B last |

## Where the prompt rules come from

| Source | What we took | What we left |
|---|---|---|
| [booru-prompt-gallery](https://github.com/Mexes-GM/booru-prompt-gallery), rule-based drafter (`lib/prompt/natural/`) | Say each thing once, most specific tag only, "one of them", costume is not identity, woman/man on explicit posts, notes per tag | Guessing who owns a trait from character statistics: useful for image prompts, risky for labels |
| Same repo, its LLM prompt (`convert-prompt.ts`) | No personality words, no hedging, length follows the tags | "Dense with redundancy". Its own example adds "soft shadows" that no tag mentions |
| [Blind captions write-up](https://zenn.dev/platina/articles/66ac45608c836e) (Japanese) | Tag definitions in the request, every tag must appear, no metaphor or euphemism. Its samples turned `porkpie hat` + `black hat` into two hats and mixed in wiki lore, hence rules 8 and 12 | Whole wiki paragraphs as notes |
| [Multitier captions](https://huggingface.co/datasets/BootsofLagrangian/danbooru-multitier-captions-202606) | Tags labelled by type, cosplay named as a known failure | Captions made from the image |
| [SlopPrompt](https://huggingface.co/LoliRimuru/SlopPrompt) | Little: its prompts rely on fine-tuning | "Reconstruct and enhance the missing details" is the opposite of our goal |
| [Gemma 4 card](https://huggingface.co/google/gemma-4-26B-A4B-it) | System role, sampling values, empty thought block, Apache 2.0 | It gives no advice on examples or JSON |
