# Paper draft

The full draft follows the [PaperOrchestra](https://github.com/google-research/paper-orchestra) pipeline (outline → literature → section writing → review/refine), run by hand by a coding agent. The ICLR 2025 style files come from that repository's template.

| File | Stage | Contents |
|---|---|---|
| `inputs/idea.md` | input | Method, contributions, scope rules |
| `inputs/experimental_log.md` | input | Every number the paper may use, with its source |
| `outline.json` | 1. outline | Figure plan, literature plan, section plan |
| `references.bib` | 2. literature | Citations; a subset was looked up online, the rest still need a check |
| `main.tex`, `figures/` | 3. writing | The paper |
| `README.md` (this file) | 4. review | Review worklog below |

**Build:** `tectonic main.tex`, or `latexmk -pdf main.tex`, or upload the folder to Overleaf.

**Rule:** every number in `main.tex` must appear in `inputs/experimental_log.md`. If you change a result, change both.

## Review worklog (round 1)

| Reviewer point | Action |
|---|---|
| Table 1 bolded anchored-PPO rescue, which only ties the start | Removed the bold |
| Plain PPO's lower death rate was left unexplained | Explained it as fewer rescue attempts (§5.5) |
| T49.1 probability range misquoted (4.6e-11) | Corrected to 3.3e-11 – 7.1e-9 |
| Wide tables overflow the 5.5in text block | Wrapped them in `\resizebox` |
| Novelty of anchored PPO vs DQfD/DAPG | Related work frames it as DAPG-style; the contribution is the diagnosis and the cooperative-specific findings |
| The PaperOrchestra refinement prompt says "never state a limitation" | Not followed: the course rubric grades limitations, so §6 lists seven |

## Open items for the team
- [ ] Author order (`\author`)
- [ ] AI-use disclosure: list the exact tools each member used
- [ ] `transfer_anchor` control: if it lands, add a row to Table 3 and drop limitation (v)
- [ ] "Waits in fire" case-study figure (replay `lower-kit-after.jsonl`)
- [ ] Check the page count after the first compile (ICLR limit: 10 pages of main text)
