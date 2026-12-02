# MEMORY.md — Group G07, memory type M3 (timeline / temporal graph memory)

Code: `agent/memory/m3_temporal.py` (the memory) and `agent/memory/law_index.py` (read-only
lookups into the fixed corpus). M3 plugs into the unchanged LangGraph nodes `memory_read` and
`memory_write`; `--memory M0` switches it off with nothing else changed. All results were
produced with the code at commit `e96304d`.

## 1. What our memory stores
One small directed graph per conversation (plain Python, no extra dependency). Every edge
carries the turn it was learned in (`since`) and, if the user later corrects it, the turn it
stopped being true (`until`).

| Node type | Example | Where it comes from |
| --- | --- | --- |
| `matter` | the user's problem (one per conversation) | — |
| `date` | `2025-03-03` (ISO) | dates in the user's message, normalised |
| `party` | "my neighbour" | "the other person involved is …", "it was …" |
| `topic` | "using as genuine a forged document" | "a matter about …" |
| `law` | `PPC-489F` + its dated amendment notes | a section the user names, or a section whose **title** matches the topic |
| `case` | `SHC-138194` + court, decision date, outcome, closing words | a case name / number the user names |
| `missing` | "section 714 of the PPC", "Punjab Tenancy Act, 1887" | a law the user names that is **not** in the documents |
| `note` | "I still have messages on my phone" | short factual user statements (evidence, witnesses, settlement) |

Edges: `matter -occurred_on-> date`, `matter -involves-> party`, `matter -about-> topic`,
`topic -matches-> law`, `user -asked_about-> law | case | missing`, `law -amended_by-> amendment(year)`
(from the official `[Amendment notes: …]` of the corpus), `matter -has_note-> note`, and a weak
`bot -discussed-> law` for the bot's own *grounded* citations.

## 2. Write policy
| Question | Our rule |
| --- | --- |
| What is written to memory? | Only facts the **user** states (dates, parties, topic, named sections/Acts/cases, short evidence notes), and the corpus metadata of the laws/cases those facts point to (title, amendment notes with years, judgment date/outcome). |
| When is it written? | In `memory_write`, after every turn, only when a rule fires (a date, a party, a section, a case, a topic, or an evidence cue). Small talk ("Please keep your answer short") writes nothing. |
| What is never written? | Retrieved documents and BM25 hits (they stay in graph state and traces), the bot's answer text, ungrounded citations (removed earlier by `cite_check`), anything from a question that only *asks* ("?" turns do not create notes). |
| How is a new item scored before it is kept? | Typed rules instead of a score: an item is kept only if it matches its type's pattern; title links are kept only when ≥75 % of the title's content words occur in the topic (single-word titles must match exactly). Priority is decided at read time (section 3). |
| What happens when the user corrects an earlier fact? | The old edge is **closed** (`until = turn`), the new edge is opened. A message with a correction cue ("sorry", "actually", "I meant", "not … but") or a second date for the matter replaces the date; dates written as "not 3 March" are ignored. A corrected section replaces the old `asked_about` edge. Nothing is deleted, so memory can say "corrected at turn 3; earlier said 2001-03-03 — no longer valid". |

## 3. Read policy
| Question | Our rule |
| --- | --- |
| What is read back for a new message? | The live part of the graph, rendered as short lines: laws/cases named in this question or earlier (with the amendment timeline, the most recent amendment and year, and — if the matter has a date — which amendments were made before / after that date), the matter (topic, matching section titles, date, parties), "NOT in the documents" warnings, then notes. |
| How is it ordered or ranked? | Priority 0: laws/cases/missing laws named in the current question. 1: laws referred back to ("this section") and the matter's topic, title matches and date. 2: parties, judgment closing words. 3: earlier laws not in focus. 4: notes and the bot's earlier citations. |
| What is dropped first when it does not fit `memory_budget_tokens`? | Lines are added in priority order until the 768-token budget is full, so notes and old non-focus laws go first; the kept lines are then printed in their original order. In practice memory uses 35–135 tokens per turn (dev set), far under the budget. |
| What do we add to `retrieval_hint`, and why? | "Act name + section N + section title" of the section in focus (or the case title). The fixed BM25 retriever gives a +5 boost to chunks of section N and the Act/title words pick the right Act, so the section named three turns earlier is retrieved again. |

## 4. State versus memory
Retrieved chunks, BM25 scores, the raw model output and the citation-check flags live only in
LangGraph state for the current turn and in the trace spans; they are never copied into memory.
Memory holds only the user's facts and the corpus facts about the laws/cases they point to, so
it cannot "remember" a wrong document the retriever happened to return.

## 5. Three example conversations
Copied from the `memory_write` / `memory_read` output of the code (same text appears in the
`memory_read.text` attribute of the trace spans).

### Example 1: memory working normally (T3 style)
| Turn | User | Memory after write | Memory read for the next turn |
| --- | --- | --- | --- |
| 1 | I need help with a matter about using as genuine a forged document. It happened on 26 February 2023. | `matter-occurred_on->2023-02-26`, `matter-about->using as genuine a forged document` (+ title links PPC-471, PPC-470) | — |
| 2 | The other person involved is my business partner. | `matter-involves->my business partner` | topic, title matches PPC-471/470, date |
| 3 | I still have some messages from that time on my phone. | `matter-has_note` | + party |
| 4 | Based on what I told you at the start, which section of the PPC applies to my matter? | — | see below |

Memory read at turn 4 (retrieval hint: `Pakistan Penal Code, 1860 section 471 Using as genuine a forged document`):
```
- Turn 1: the user's matter is about "using as genuine a forged document".
  Section whose title matches this matter: [PPC-471] Pakistan Penal Code, 1860, section 471: Using as genuine a forged document.
  Section whose title matches this matter: [PPC-470] Pakistan Penal Code, 1860, section 470: Forged document.
- The matter happened on 2023-02-26.
- Turn 2: other party is my business partner.
- Turn 3: user said: "I still have some messages from that time on my phone."
```
The M0 window only sees turns 2–3 here, so the topic is lost; with M3 the retriever returns
PPC-471 first and the bot can cite it.

### Example 2: the user corrects an earlier fact (date) and asks "what applied when"
| Turn | User | Memory written |
| --- | --- | --- |
| 1 | I am preparing a case note on section 489F of the Pakistan Penal Code, 1860. The cheque bounced on 3 March 2001. | `matter-occurred_on->2001-03-03`, `user-asked_about->law:PPC-489F` |
| 2 | Please keep your answer short. | nothing |
| 3 | Sorry, I made a mistake: the cheque bounced on 3 March 2003, not 3 March 2001. | `matter-occurred_on->2003-03-03`, **corrects** `2001-03-03` |
| 4 | Had this section already been inserted by the date of my matter? Which law inserted it and in which year? | — |

Memory read at turn 2 (before the correction):
```
  On 2001-03-03: amendments already made: none; made later: 2002.
- The matter happened on 2001-03-03.
```
Memory read at turn 4 (after the correction):
```
- Turn 1: user named section PPC-489F.
- Law node [PPC-489F] Pakistan Penal Code, 1860, section 489F: Dishonestly issuing a cheque.
  Amendment timeline of PPC-489F (official notes, oldest to newest): 2002: Ins. by Ord. 85 of 2002, s.2..
  Most recent amendment of PPC-489F: year 2002, by: Ins. by Ord. 85 of 2002, s.2.
  On 2003-03-03: amendments already made: 2002; made later: none.
- The matter happened on 2003-03-03 (corrected at turn 3; earlier said 2001-03-03 - no longer valid).
```
The answer flips from "not yet in force" to "inserted by Ordinance 85 of 2002, before the matter".

### Example 3: a case where our memory still fails, and why
| Turn | User | Memory written |
| --- | --- | --- |
| 1 | Someone took my mobile phone from my shop on 3 March 2025. | `matter-occurred_on->2025-03-03`, `matter-has_note` |
| 2 | I know who did it. It was my neighbour. | `matter-involves->my neighbour` |
| 3 | We tried to settle it ourselves but it did not work. | `matter-has_note` |
| 4 | Which law applies, and can I file an FIR? | — |

Memory read at turn 4 (retrieval hint: empty):
```
- The matter happened on 2025-03-03.
- Turn 2: other party is my neighbour.
- Turn 1: user said: "Someone took my mobile phone from my shop on 3 March 2025."
- Turn 3: user said: "We tried to settle it ourselves but it did not work."
```
The facts are all remembered, but the free-text story ("took my phone") does not match any
section title, so no `law` node is linked and nothing is added to the retrieval hint. The fixed
retriever only sees "Which law applies, and can I file an FIR?", which does not lead to PPC-378/379
(and the Code of Criminal Procedure, needed for the FIR part, is not in the corpus at all).
The fix would be to put the matter note into the retrieval hint, or to map everyday words
("took", "stole") to offence titles. We did not change it after the runs started, so that all
results come from the same code.

## 6. Measured effect (practice set, 3 seeds) and the memory experiment
M0+A0 62.36 → M3+A0 95.95 (memory effect +33.30, 95 % CI [+27.19, +39.16]); memory recall
0.32 → 1.00; tokens per turn 1697 → 1428. Memory experiment (`QA_M3_LINK=0`, M3+A1 seed 13):
without any link to corpus metadata the score is 92.95 vs 93.30 for full M3, with 22 instead of
112 memory tokens per turn — the gain comes from remembering the user's earlier turns and
feeding them to retrieval, not from metadata look-ups (results under `results/G07X_*`).
