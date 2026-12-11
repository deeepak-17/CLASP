# Venue evaluation — P2 (Thu Nov 19)

Two candidate Q1 journals for the CLASP paper. Figures checked on Nov 20, 2026;
sources disagree on some numbers, so the ones marked *verify* must be confirmed
on the journal's own page and on Scimago before the Nov 27 decision.

| | Empirical Software Engineering (EMSE) | Journal of Systems and Software (JSS) |
|---|---|---|
| Publisher | Springer | Elsevier |
| Rank | **Scimago 2024: Q1, Computer Science / Software, SJR 0.895** (SJR 2025 0.920, Q1). Springer journal page: **JIF 3.6 (2024)**, 5-year JIF 4.2 (2024). Some Springer collection pages already show JIF 3.4 (2025). Correction: the earlier "IF 4.2" was the 5-year figure. | **Scimago 2024: SJR 0.975, Q1 in Hardware & Architecture.** Its quartile in the Software category is not confirmed yet (*verify* on the Scimago page). ScienceDirect pages disagree on the IF: 3.8 with CiteScore 10.1 (journal home) vs 4.1 with CiteScore 9.4 (Insights page); these are probably different JCR years. |
| Time to first decision | **median 24 days** (Springer journal page). The submission guidelines say the decision is "in most cases" made in under three months. | not found: neither the search results nor the ScienceDirect snippets give a review time. The earlier "about 7.5 months" came from aggregators and is unconfirmed; check the ScienceDirect Insights page in a browser. |
| Deadline | none (rolling journal). Springer lists topical collections such as "Advancing Software Engineering with Large Language Models" and "AI Foundation Models and Software Engineering"; their deadlines are not confirmed (the pages need a login). | none (rolling journal). Special issues open after Nov 25 on ScienceDirect: SE for Trustworthy Systems and Advanced Applications (SEAA 2026 link), **10 Dec 2026**; AI, Automation and Sustainability in Software Testing (AST 2026 selected papers), **15 Dec 2026**; Reliable and Trustworthy Automated Software Engineering, **31 May 2027**. None is a close fit for federated fine-tuning; the 31 May 2027 one is the nearest. |
| Scope fit | Empirical studies of SE: strong fit for a measured comparison of federated fine-tuning methods for code models, if the paper is framed as an empirical study | Systems and software engineering, broad: fits a system-plus-evaluation paper (CLASP architecture plus results) |
| Length / format | not confirmed: Springer's submission-guidelines page redirects automated clients to a login, so page limits must be read in a browser. LaTeX template available. | not confirmed: ScienceDirect's guide for authors returns 403 to automated clients. LaTeX (elsarticle) available. |
| Open science | **Optional but encouraged** (EMSE open-science pages): authors may opt in to a short extra review by the Open Science Board, which can award a badge; the replication package is due 2 weeks after final acceptance; an insufficient package does not block acceptance. | Encourages sharing open-science material (protocols, anonymized data, scripts, source code, tools); material that cannot be disclosed (e.g. under NDA) must be acknowledged in a short statement; accepted papers whose authors opt in go to the JSS Open Science Board. *Seen only as quoted by an aggregator, not on the official guide: verify.* |

## Verdict for the Nov 20 sync

1. **EMSE as primary** if the paper leads with the controlled experiments
   (aggregation, privacy, rank, clustering) and statistics. It is fast to first
   decision and our evaluation design already reads as an empirical study.
2. **JSS as the alternate**, if we lead with the system (CLASP architecture,
   provenance, promotion gate) and use the experiments as its evaluation.

Either way the deciding question for Nov 27 is framing: empirical study (EMSE)
or system paper (JSS).

## Nov 20 sync: team feedback and open questions

*(To fill in from the sync; not recorded here yet.)*

- Feedback on EMSE vs JSS:
- Framing preference (empirical study vs system paper):
- Unresolved questions:

## Verification status (Wed Nov 25)

Checked through search-engine snapshots of the official pages, because Springer
(login redirect), ScienceDirect (403) and Scimago (403) block direct automated
fetches. Still to open in a browser before Fri Nov 27: JSS's Software-category
quartile, JSS review time, and both journals' length limits.

### Re-check on Fri Nov 27 (web search; official pages still block automated access)

| Open item | What was found | Status |
|---|---|---|
| JSS quartile in Software | Third-party listings (journalsinsights, researchbite) give Q1 in Software, but on 2023 data; the Scimago 2024 row could not be read. | **Unverified.** Open the Scimago page in a browser. |
| JSS review time | No official figure found (ScienceDirect Insights not readable). Third-party only: scirev, one reviewer report, first round 10.9 weeks; LetPub "about 7.5 months" average review, method not shown; Editage, median time to *publication* 8 months (2022). These measure different things. | **Unverified.** Do not quote a number without the Insights page. |
| JSS impact factor 3.8 vs 4.1 | Not resolved; the two ScienceDirect pages are probably showing different JCR years. | **Unverified.** Record the JCR year next to the figure you use. |
| Manuscript length, both journals | No authoritative limit found for either. The EMSE FAQ says to always use the official Springer submission-instruction page, not the Overleaf template. | **Not publicly confirmed.** Read in a browser. |
| Open-science policy | Found for both; see the table row above. | EMSE: verified on the journal's own open-science pages. JSS: aggregator only. |
| EMSE topical-collection deadlines | Not re-checked (Springer login). | **Unverified.** |

## Sources

- Springer, Empirical Software Engineering journal page: https://link.springer.com/journal/10664
- Journal Metrics, Journal of Systems and Software: https://www.journalmetrics.org/journal/journal-of-systems-and-software
- LetPub, Journal of Systems and Software: https://www.letpub.com/journal-selector/journal/5213
- BioxBio, Journal of Systems and Software: https://www.bioxbio.com/journal/J-SYST-SOFTWARE
- Scimago, Empirical Software Engineering: https://www.scimagojr.com/journalsearch.php?q=18650&tip=sid
- Scimago, Journal of Systems and Software: https://www.scimagojr.com/journalsearch.php?q=19309&tip=sid
- ScienceDirect, JSS home (special issues, IF 3.8 / CiteScore 10.1): https://www.sciencedirect.com/journal/journal-of-systems-and-software
- ScienceDirect, JSS Insights (IF 4.1 / CiteScore 9.4): https://www.sciencedirect.com/journal/journal-of-systems-and-software/about/insights
- Springer, EMSE submission guidelines: https://link.springer.com/journal/10664/submission-guidelines
- EMSE FAQ (official journal site): https://emsejournal.github.io/faq
- EMSE open-science papers / initiative: https://emsejournal.github.io/open_science_papers
- journalsinsights, Software category (JSS quartile, 2023 data): https://journalsinsights.com/sjr/category/software/750
- SciRev, JSS reviewer reports: https://scirev.org/reviews/journal-of-systems-and-software/
- Editage, JSS (time to publication): https://editage.com/journal/journal-of-systems-and-software
- X-MOL, JSS (quotes the guide's open-science text): https://www.x-mol.com/8paper/1201710389964640256?r_list
