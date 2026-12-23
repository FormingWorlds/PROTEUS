# `proteus.star.photosphere`

The spectrum of a star at 1 au at any age of its evolution track, the grid of PHOENIX spectra that it uses, and the functions that bring the spectrum to the planet.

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
