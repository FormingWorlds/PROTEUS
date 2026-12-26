"""Read gas mole fractions by species and level, from low to high pressure."""
function gas_profiles(ds; close_on_error=false)
    try
        x = ds["x_gas"][:, :]
        haskey(ds.attrib, "AGNI_version") && return x
        if !haskey(ds.attrib, "JANUS_version")
            haskey(ds, "z") || return x
            if haskey(ds.attrib, "description") && isequal(ds.attrib["description"], "AGNI atmosphere data")
                return x
            end
        end
        haskey(ds.attrib, "composition_order") || return reverse(x, dims=2)
        order = ds.attrib["composition_order"]
        isequal(order, "pressure") ||
            throw(ArgumentError("Unknown JANUS composition_order $(repr(order)) in $(NCDatasets.path(ds))"))
        return x
    catch
        close_on_error && close(ds)
        rethrow()
    end
end
