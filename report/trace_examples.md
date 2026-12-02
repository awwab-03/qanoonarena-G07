# Trace excerpts used in the report (dev set, seed 13, A0)

Taken from `traces/G07_M0+A0_dev_s13_*.jsonl` and `traces/G07_M3+A0_dev_s13_*.jsonl` (spans
memory_read / retrieve / generate / cite_check / memory_write).

## Success: DEV-T4-0061, turn 4 ("Has this section been amended? Which law made the most recent change, and in which year?")
Turn 1 named section 17 of the PPC; turns 2-3 were filler.

**M0+A0 (fails, E3):** memory_read = the last two raw turns only ("Please keep your answer short." /
"I also need the exact citation for my file." and the bot's replies); the section number is
gone from the query, retrieve returns five unrelated SHC judgments
(SHC-145906, SHC-135973, ...); the model abstains: "The documents do not contain information
regarding amendments to Section 17 ...".

**M3+A0 (correct):** memory_read (198 tokens):
```
- Turn 1: user named section PPC-17.
- Law node [PPC-17] Pakistan Penal Code, 1860, section 17: "Government".
  Amendment timeline of PPC-17 (official notes, oldest to newest): 1960: ...
  Most recent amendment of PPC-17: year 1960, by: ... Central Laws (Statute Reform) Ordinance, 1960 (21 of 1960) ...
```
retrieval_hint "Pakistan Penal Code, 1860 section 17 Government" → retrieve: PPC-17 first.
generate: "The most recent change was made by the Central Laws (Statute Reform) Ordinance, 1960 ..."
citations [PPC-17]; cite_check: action none.

## Failure: DEV-T2-0037, turn 1 ("In Abdul Naeem v. The State and another (Cr.Rev 101/2003) ... which provisions of law were considered?")
**M3+A0 (wrong, E4):** memory_read:
```
- Case named in this question: [SHC-113356] Abdul Naeem v. The State and another (Cr.Rev 101/2003),
  Sindh High Court, Circuit at Hyderabad, decided 2017-05-05. Outcome: dismissed. Provisions considered: none listed.
```
retrieve: SHC-113356 (5 chunks). generate: "No provisions of law were considered in the case."
(gold keyword 468). The corpus metadata for this judgment has an empty `cited_sections` list;
our memory rendered that as "none listed", and the model trusted memory over the judgment text.
Fix (not applied, code frozen for the runs): omit the field when it is empty.
Also visible in memory_write: the judgment's decision date was stored as the matter date
(`matter-occurred_on->2017-05-05`), a harmless but wrong edge.

## Training side effect (M3+A1, dev seed 13): 93.3 vs 96.1 for M3+A0
SFT data is built with the M0 prompt, where T3/T4 questions often lack the needed section in
DOCUMENTS/MEMORY but the target answer still names it. The adapter therefore learned to name a
section from its own weights. With M3 the right section is in memory, yet the trained model
sometimes overrides it:
- DEV-T3-0051 (gold PPC-65): "Section 161 of the Pakistan Penal Code ... (Punishment for abetting mutiny) applies." citation dropped by cite_check (ungrounded) → E5.
- DEV-T4-0074 (gold CPC-96, keyword 2023): answers about "section 139 of the Pakistan Penal Code" with the 1972 Law Reforms note → E4/E5.
- DEV-T3-0058 / DEV-T1-0002 (gold TPA-63): cites TPA-70; both sections share the title "Accession to mortgaged property" in the corpus, so the title link cannot separate them (ambiguous gold).
