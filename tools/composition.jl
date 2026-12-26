"""Read gas mole fractions by species and level, from low to high pressure."""
function gas_profiles(ds)
    x = ds["x_gas"][:, :]
    if haskey(ds.attrib, "JANUS_version") || haskey(ds, "z")
        if !haskey(ds.attrib, "composition_order")
            return reverse(x, dims=2)
        end
        ds.attrib["composition_order"] == "pressure" ||
            throw(ArgumentError("Unknown JANUS composition_order"))
    end
    return x
end
