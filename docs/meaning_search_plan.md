# Plan for meaning search

Word search finds 5 of 10 tuning questions, but 0 of the 5 that use different words from the note. Meaning search tries to fix that. You approved this plan on 2026-12-31, with the decisions in part 5. `nomic-embed-text` is downloaded, and nothing has been scored.

## 1. Models

An embedding model turns text into a list of numbers (a vector). Texts with a similar meaning get similar numbers. I checked these pages on 2026-12-31. You chose `nomic-embed-text`.

| Model in Ollama | Download | Licence (official page) | Special text needed |
|---|---|---|---|
| `all-minilm` | 46 MB | [Apache 2.0](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | None |
| `nomic-embed-text` | 274 MB | [Apache 2.0](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) | `search_query: ` before a question, `search_document: ` before a note |
| `qwen3-embedding:0.6b` | 639 MB | [Apache 2.0](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) (the Ollama download has no licence file) | A one-sentence instruction before a question, nothing before a note |

I left out `embeddinggemma` because it has Google's own licence terms instead of a standard open one.

## 2. How it works

1. Ollama, on this computer, turns each note into a vector.
2. The vectors stay in memory and are gone when the program ends. The diary file doesn't change.
3. The question becomes a vector with the same model.
4. Code compares it with every note and returns the 5 closest, with dates and scores. This needs no new Python package.

## 3. A fair comparison

- Both searches get the same 60 fake notes and 10 tuning questions, and the same rule: a right note in the top 5.
- Model, special text and settings are fixed before scoring. We score once and don't adjust afterwards.
- We show "shares a word" and "different words" separately, and which questions only one search finds.
- Picking 5 notes at random would find about 1 of 10. With so few questions, a gap of 1 or 2 could be luck.
- Meaning search always returns 5 notes, even when the diary has no answer. Saying "I don't know" comes in a later step.

## 4. Steps

Each takes about 30 minutes to review and ends with the reviewer and your OK. Steps B and C also get the evaluator.

- **A. Get vectors:** code that asks Ollama for them, tested with made-up replies.
- **B. Search:** find the 5 closest notes, tested with tiny made-up vectors. If a note is too long for the model, the search stops and gives the note's date.
- **C. Score:** we score the tuning questions once and save the result beside word search.
- **D. Final check, only after you say the whole search design is finished:** score both searches once on the 30 held-back note questions. Until then, nobody runs them, whatever the score in step C.

## 5. Your decisions

| Decision | What you decided on 2026-12-31 |
|---|---|
| Which model? | `nomic-embed-text` only. |
| Save the vectors? | No. They stay in memory. |
| When do we go on to step D? | Only when you say the whole search design is finished. This replaces my suggestion to go on after finding 2 of the 5 "different words" questions. |

One rule from before still stands: keep meaning search only if it finds at least 5 more of the 30 held-back questions than word search.
