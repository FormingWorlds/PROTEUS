# Resume with an accretion module

Read this before you change resume, `restore_accretion_state` or the state files of an accretion module.

With an accretion module selected, resume refuses a last row that records accreted rock (`M_accreted_rock > 0`) but no `n_impacts_applied`, and, when the run directory holds the resolved `impact_timeline.csv`, a counter below the number of impacts at or before the resume time, or above it unless every surplus impact is one of the next impacts after the resume time and lies in the init stage (`t <= 1 yr`) (`restore_accretion_state` in `src/proteus/accretion/wrapper.py`).

With the Aragog interior, PROTEUS searches backwards until it finds a usable snapshot pair. At each row it visits, it skips the row if the impact count or cumulative rock mass increases, even if the pair is complete. The interior snapshot predates the re-melt. PROTEUS replays the skipped impacts from the last usable earlier pair. Replay requires accretion and at least `init_loops + 2` rows through that pair.
