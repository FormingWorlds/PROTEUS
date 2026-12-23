# `proteus.star.photosphere`

Use these functions to get the spectrum of a star at 1 au at any age of its evolution track, to bring it to the distance of the planet, and to write it to a file. The grid of PHOENIX spectra gives the change of the star with age.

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
