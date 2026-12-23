# `proteus.interior_struct.slide`

This module moves the grid of the interior between two structure solves, with `interior_struct.zalmoxis.slide_between_updates = true`.
[The interior grid between two structure updates](../../Explanations/structure_slide.md) explains the rule and its limits.
The pressure rule follows Zhang & Rogers (2022)[^cite-zhangrogers2022] and the prediction of the state at the end of the step follows Piperno & Farhat (2000)[^cite-pipernofarhat2000].

::: proteus.interior_struct.slide
    options:
      show_source: true
      show_root_heading: false
      show_root_toc_entry: false
      members_order: source
      filters:
        - "!^_"

[^cite-zhangrogers2022]: J. Zhang, L. A. Rogers, *[Thermal Evolution and Magnetic History of Rocky Planets](https://doi.org/10.3847/1538-4357/ac8e65)*, The Astrophysical Journal, 938, 131, 2022. [SciX](https://scixplorer.org/abs/2022ApJ...938..131Z/abstract).
[^cite-pipernofarhat2000]: S. Piperno, C. Farhat, *[Design of Efficient Partitioned Procedures for the Transient Solution of Aeroelastic Problems](https://doi.org/10.1080/12506559.2000.10511480)*, Revue Européenne des Éléments Finis, 9, 655-680, 2000.
