# `proteus.star.photosphere`

Use these functions to get the spectrum of a star at 1 au at any age of its evolution track, to bring it to the distance of the planet, and to write it to a file. The grid of PHOENIX spectra gives the change of the star with age, as in Claire et al. (2012)[^cite-claire2012] for the Sun.

For how this part works, see [The light of the star](../../Explanations/star_light.md). [Stellar spectrum files](../output.md#stellar-spectrum-files) gives the format of the files.

::: proteus.star.photosphere
    options:
      show_source: true
      show_root_heading: true

::: proteus.star.phoenix
    options:
      show_source: true
      show_root_heading: true

::: proteus.star.wrapper
    options:
      show_source: true
      show_root_heading: true
      members:
        - init_star
        - get_new_spectrum
        - scale_spectrum_to_toa
        - write_spectrum

[^cite-claire2012]: M. W. Claire, J. Sheets, M. Cohen, I. Ribas, V. S. Meadows, D. C. Catling, *[The evolution of solar flux from 0.1 nm to 160 μm: Quantitative estimates for planetary studies](https://doi.org/10.1088/0004-637x/757/1/95)*, The Astrophysical Journal, 757, 95, 2012. [SciX](https://scixplorer.org/abs/2012ApJ...757...95C/abstract).
