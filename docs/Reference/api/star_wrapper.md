# `proteus.star.wrapper`

Use these functions to set up the star of a run, to get its spectrum at 1 au at an age, to bring it to the distance of the planet, and to write it to a file. The spectra of a star with an evolution track come from [`mors.StarLight`](https://proteus-framework.org/MORS/Reference/api/photosphere.html).

For how this part works, see [The light of the star](../../Explanations/star_light.md). [Stellar spectrum files](../output.md#stellar-spectrum-files) gives the format of the files.

::: proteus.star.wrapper
    options:
      show_source: true
      show_root_heading: true
      members:
        - init_star
        - get_new_spectrum
        - scale_spectrum_to_toa
        - write_spectrum

::: proteus.star.phoenix
    options:
      show_source: true
      show_root_heading: true
