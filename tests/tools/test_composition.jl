using NCDatasets, Test
include(joinpath(@__DIR__, "..", "..", "tools", "composition.jl"))

@testset "Gas profiles in pressure order" begin
    # Julia reads the species index first and the pressure level second.
    expected = [0.001 0.02 0.9; 0.999 0.98 0.1]
    mktempdir() do dir
        for kind in (:agni, :agni_z, :agni_description, :legacy, :janus_r, :pressure, :invalid)
            NCDataset(joinpath(dir, "$kind.nc"), "c") do ds
                defDim(ds, "level", 3)
                defDim(ds, "gas", 2)
                if kind in (:agni_z, :agni_description, :legacy, :pressure, :invalid)
                    defVar(ds, "z", Float64, ("level",))[:] = [1e5, 5e4, 0]
                end
                kind == :agni_z && (ds.attrib["AGNI_version"] = "1")
                kind == :agni_description && (ds.attrib["description"] = "AGNI atmosphere data")
                kind == :janus_r && (ds.attrib["JANUS_version"] = "1")
                if kind in (:pressure, :invalid)
                    ds.attrib["composition_order"] = string(kind)
                end
                x = defVar(ds, "x_gas", Float64, ("gas", "level"))
                x[:, :] = kind in (:legacy, :janus_r) ? reverse(expected, dims=2) : expected
                if kind == :invalid
                    @test_throws repr("invalid") gas_profiles(ds)
                    @test_throws joinpath(dir, "invalid.nc") gas_profiles(ds)
                else
                    @test gas_profiles(ds) == expected
                end
            end
        end

        ds = NCDataset(joinpath(dir, "invalid.nc"))
        try
            @test isopen(ds)
            @test_throws ArgumentError gas_profiles(ds; close_on_error=true)
            @test !isopen(ds)
        finally
            isopen(ds) && close(ds)
        end
    end
end
