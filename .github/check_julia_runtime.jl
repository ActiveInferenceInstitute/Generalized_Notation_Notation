# Run with the official Julia distribution and JULIA_LOAD_PATH=@stdlib
# before native execution or syntax checks. No model project is instantiated.
using Libdl, SHA, TOML
using LibCURL_jll, OpenSSL_jll, PCRE2_jll, Zlib_jll

const PROJECTS = (
    "src/gnn/execute/rxinfer",
    "src/gnn/execute/rxinfer/inference",
    "src/gnn/execute/activeinference_jl",
    "docs/rxinfer/multiagent_trajectory_planning",
)

function check_manifests()
    VERSION == v"1.13.5" || error("Expected Julia 1.13.5, found $VERSION")
    for project in PROJECTS
        path = joinpath(project, "Manifest.toml")
        source = read(joinpath(@__DIR__, "..", path), String)
        lock = TOML.parse(source)
        lock["julia_version"] == string(VERSION) || error("Julia version drift in $project")
        # RxInfer 6.4 no longer brings Pkg, LibCURL or PCRE2 into its
        # manifests. Still check all four loaded libraries below.
        for mod in (LibCURL_jll, OpenSSL_jll, PCRE2_jll, Zlib_jll)
            name = string(nameof(mod))
            required = mod in (OpenSSL_jll, Zlib_jll) || project == "src/gnn/execute/activeinference_jl"
            haskey(lock["deps"], name) == required || error("$name dependency drift in $project")
            required || continue
            entry = only(lock["deps"][name])
            entry["uuid"] == string(Base.PkgId(mod).uuid) || error("$name identity drift in $project")
            entry["version"] == string(pkgversion(mod)) || error("$name version drift in $project")
        end
        println(path, " sha256=", bytes2hex(sha256(source)))
    end
end

function pcre_version()
    # PCRE2_CONFIG_VERSION (11) returns the required byte count including NUL.
    size = ccall((:pcre2_config_8, libpcre2_8), Cint, (Cuint, Ptr{UInt8}), 11, C_NULL)
    0 < size <= 256 || error("Unexpected PCRE2 version size")
    data = Vector{UInt8}(undef, size)
    n = ccall((:pcre2_config_8, libpcre2_8), Cint, (Cuint, Ptr{UInt8}), 11, data)
    n == size && last(data) == 0 || error("Incomplete PCRE2 version")
    return first(split(String(data[1:end-1])))
end

function check_library(mod, library, actual, expected)
    name = nameof(mod)
    path = realpath(Libdl.dlpath(library))
    root = realpath(joinpath(Sys.BINDIR, ".."))
    startswith(path, joinpath(root, "")) || error("$name loaded outside the Julia distribution")
    VersionNumber(actual) == expected || error("$name expected $expected, loaded $actual")
    println(name, " ", pkgversion(mod), " loaded ", actual, " ", basename(path),
            " sha256=", bytes2hex(open(sha256, path)))
end

function check_libraries()
    curl = unsafe_string(ccall((:curl_version, libcurl), Cstring, ()))
    ssl = unsafe_string(ccall((:OpenSSL_version, libcrypto), Cstring, (Cint,), 0))
    zlib = unsafe_string(ccall((:zlibVersion, libz), Cstring, ()))
    check_library(LibCURL_jll, libcurl, chopprefix(first(split(curl)), "libcurl/"), v"8.23.0")
    check_library(OpenSSL_jll, libcrypto, split(ssl)[2], v"3.5.10")
    # PCRE2_jll 10.49.1+0 reports upstream PCRE2 10.49 through its C API.
    check_library(PCRE2_jll, libpcre2_8, pcre_version(), v"10.49")
    check_library(Zlib_jll, libz, zlib, v"1.4.0")
end

println("Julia ", VERSION, " ", Sys.KERNEL, " ", Sys.ARCH)
check_manifests()
check_libraries()
