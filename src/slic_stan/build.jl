# File locks cover both Julia Tasks and cooperating processes, using Julia's
# Pidfile protocol so external builders can share it. Do not expire a live
# compiler's lock on a timeout: a slow build must never acquire a competitor.
# A holder killed before release (SIGKILL, OOM) cannot remove its file, so a
# waiter reclaims a lock only when its holder is gone from this host and
# stopped refreshing it (`_holder_alive`). Pidfile's own `stale_age` removal is
# check-then-remove: concurrent waiters delete each other's fresh locks and all
# enter. Reclaim therefore re-checks the file under a separate short guard.
# `dead_age`: seconds without an mtime refresh (holders refresh every sixth of
# it) before a reclaim; `poll`: seconds between a waiter's checks.
# `unwritable`, when given, runs instead of `f` once the lock file cannot be
# created because this process may not write its directory (`_unwritable`). A
# lock file that exists still reads as taken there, so a live holder is waited
# for first, as by any waiter; only a dead one is not reclaimed.
# `notice`: seconds after which a waiter reports once what it waits for.
#
# An interrupt (Ctrl-C) may end the wait or `f`, but not the steps that take or
# release a lock. Pidfile has no protection there: an interrupt right after it
# creates the file, or between stopping its refresh and removing it, leaves a
# lock no waiter may reclaim, since its holder lives and has it open. So SIGINT
# is deferred outside the wait and `f`; Julia raises it once the lock is
# released. (It forces one through if about four arrive within a second.)
function _with_build_lock(f, path; dead_age=60, poll=10, notice=60, unwritable=nothing)
    disable_sigint() do
        lock = try
            mkpath(dirname(path))
            _acquire_build_lock(path, dead_age, poll, notice)
        catch err
            (unwritable !== nothing && _unwritable(err)) || rethrow()
            nothing
        end
        lock === nothing && return reenable_sigint(unwritable)
        try
            reenable_sigint(f)
        finally
            close(lock)
        end
    end
end

# The caller defers SIGINT; only the wait itself can be interrupted.
function _acquire_build_lock(path, dead_age, poll, notice)
    started, reported = time(), false
    while true
        lock = Pidfile.trymkpidlock(path; refresh=dead_age / 6)
        lock === false || return lock
        _reclaim_dead_build_lock(path, dead_age) && continue
        if !reported && time() - started >= notice
            reported = _report_build_lock_wait(path, time() - started)
        end
        reenable_sigint(() -> _wait_build_lock_change(path, poll))
    end
end

# Whether the wait was reported; not if the lock was released meanwhile.
function _report_build_lock_wait(path, waited)
    record, _ = @something _read_build_lock(path) return false
    holder = isempty(record) ? "unknown: the lock file is empty" : record
    @info "StanBlocks has waited $(round(Int, waited)) s for a build lock. Its holder (process id and \
        host) may still be compiling. If it runs no build, stop that process or delete the lock file." path holder
    true
end

function _wait_build_lock_change(path, poll)
    try
        watch_file(path, poll)
    catch err
        err isa Base.IOError || rethrow()
        # A release between the attempt and the watch: retry immediately. Any
        # other watch failure (no inotify watch left) falls back to polling.
        ispath(path) && sleep(poll)
    end
    nothing
end

# Whether `err` says this process may not create a file where it tried: a
# read-only mount or store path, or a directory another user owns.
_unwritable(err) = err isa Base.IOError && err.code in (Base.UV_EROFS, Base.UV_EACCES, Base.UV_EPERM)

_process_exists(pid) = ccall(:uv_kill, Cint, (Cint, Cint), pid, 0) != Base.UV_ESRCH

# Whether a lock's holder may still be alive. Every holder, stdlib Pidfile and
# older StanBlocks included, keeps its lock file open for writing until it
# releases. On Linux the kernel's open count therefore decides, whatever pid
# namespace the holder or this waiter runs in: a sandboxed holder records its
# namespace-local pid, which names an unrelated live process here (pid 2 is
# `kthreadd` on a host), and a host holder's pid is invisible from a sandbox.
# Elsewhere, or where the filesystem grants no leases, the recorded pid decides.
function _holder_alive(path, pid)
    writer = _open_for_write_elsewhere(path)
    writer === nothing ? _process_exists(pid) : writer
end

# Linux fcntl constants, identical on every architecture Julia supports.
const _F_SETSIG = Cint(10)
const _F_SETLEASE = Cint(1024)
const _F_RDLCK = Cint(0)
const _F_UNLCK = Cint(2)
const _SIGURG = Cint(23)

# Linux: whether any file description has `path` open for writing, or `nothing`
# when that cannot be measured. The kernel grants a read lease only on a file
# nobody has open for writing; it is released at once. Readers do not count, so
# a waiter reading the record never looks like a holder. A lease break signals
# the lease holder, by default with SIGIO, which terminates Julia: SIGURG is
# ignored by default, so a writer racing this probe only waits for its release.
function _open_for_write_elsewhere(path)
    Sys.islinux() || return nothing
    file = try
        Base.Filesystem.open(path, Base.Filesystem.JL_O_RDONLY | Base.Filesystem.JL_O_NONBLOCK)
    catch err
        err isa Base.IOError || rethrow()
        return nothing
    end
    try
        ccall(:fcntl, Cint, (Cint, Cint, Cint...), file.handle, _F_SETSIG, _SIGURG) == 0 || return nothing
        if ccall(:fcntl, Cint, (Cint, Cint, Cint...), file.handle, _F_SETLEASE, _F_RDLCK) != 0
            return Libc.errno() == Libc.EAGAIN ? true : nothing
        end
        ccall(:fcntl, Cint, (Cint, Cint, Cint...), file.handle, _F_SETLEASE, _F_UNLCK)
        false
    finally
        close(file)
    end
end

# The record of a lock file and the seconds since its last refresh, or
# `nothing` if there is no such file.
function _read_build_lock(path)
    # Read through libuv, as stdlib Pidfile does: on Windows it opens with
    # delete sharing, so this read cannot block a reclaimer's rename. An
    # IOStream `open` there denies it, failing that rename with EBUSY.
    try
        file = Base.Filesystem.open(path, Base.Filesystem.JL_O_RDONLY)
        try
            (read(file, String), time() - mtime(file))
        finally
            close(file)
        end
    catch err
        err isa Base.IOError && err.code == Base.UV_ENOENT && return nothing
        rethrow()
    end
end

# The record of a lock whose holder died on this host, or `nothing`. A remote
# host, a live holder, or a foreign format leaves the lock to its holder.
function _dead_build_lock_record(path, dead_age)
    record, age = @something _read_build_lock(path) return nothing
    age > dead_age || return nothing
    # Pidfile writes "<pid> <host>" right after creating the file; an empty
    # file's holder died in between unless it still has the file open.
    isempty(record) && return _open_for_write_elsewhere(path) === true ? nothing : record
    m = match(r"^([0-9]+) (.+)$"s, record)
    m === nothing && return nothing
    pid = tryparse(Cint, m[1])
    (pid === nothing || pid == 0 || m[2] != gethostname() || _holder_alive(path, pid)) && return nothing
    record
end

function _reclaim_dead_build_lock(path, dead_age)
    _dead_build_lock_record(path, dead_age) === nothing && return false
    # Another waiter may have reclaimed the file meanwhile and a live process
    # re-created it, so decide again while holding the guard. The guard is held
    # only for that check; Pidfile clears one left by a dead reclaimer.
    guard = Pidfile.trymkpidlock(path * ".reclaim"; stale_age=dead_age)
    guard === false && return false
    try
        record = _dead_build_lock_record(path, dead_age)
        record === nothing && return false
        _remove_build_lock(path) || return false
        @warn "StanBlocks reclaimed a build lock whose holder no longer exists" path record
        true
    finally
        close(guard)
    end
end

# Whether the lock file is gone. Only a non-cooperating process can remove it
# under the guard; its absence is then already the outcome a reclaim needs.
function _remove_build_lock(path)
    # Windows reserves a deleted name while any handle is open; move it aside.
    if Sys.iswindows()
        aside = string(path, '.', getpid(), '.', time_ns(), ".deleted")
        try
            _retry_windows_rename(path, aside, Base.UV_EBUSY)
        catch err
            err isa Base.IOError || rethrow()
            err.code == Base.UV_ENOENT && return true
            # A reader without delete sharing (an older StanBlocks, a virus
            # scanner) still has the dead file open: leave it for a later round.
            err.code == Base.UV_EBUSY && return false
            rethrow()
        end
        path = aside
    end
    rm(path; force=true)
    true
end

"""
    StanBlocks.with_toolchain_lock(f, toolchain)

Run `f()` holding the build lock StanBlocks holds while it builds the shared
files of the BridgeStan source/build tree `toolchain` (`.stanblocks-build.pid`
in its `realpath`): `stanc`, BridgeStan's bridge object for the build flags,
and Stan Math's TBB, SUNDIALS and MPI libraries. StanBlocks then compiles each
model under that model's own lock, so distinct models compile concurrently.
External builders sharing that tree, such as a replay of emitted Stan source
through `BridgeStan.compile_model`, may build those shared files and use it to
exclude StanBlocks' toolchain builds and each other. The lock is never expired
while its holder runs; a lock left by a process that died on this host is
reclaimed. An interrupt (Ctrl-C) ends `f` or the wait for the lock, and leaves
no lock behind. A wait of over a minute is reported once, with the lock file
and its holder.

A tree StanBlocks may not write (a read-only mount or store path, another
user's install) cannot hold this lock, and nothing StanBlocks runs builds its
shared files. StanBlocks then waits while a live holder holds the lock and
compiles models against the tree as it stands once make reports the shared
files current for the call's `make_args`; otherwise it raises naming those that
are not, to be built where the tree is writable. `with_toolchain_lock` itself
still needs a writable tree.
"""
with_toolchain_lock(f, toolchain) = _with_build_lock(f, _toolchain_lock_path(realpath(toolchain)))
_toolchain_lock_path(home) = joinpath(home, ".stanblocks-build.pid")

function _bridgestan_build_home()
    # BridgeStan may install its default source distribution on first use. The
    # installer lock has a stable location even before that distribution exists.
    # Where that location is not writable nothing can be installed there, so
    # only `$BRIDGESTAN` or an installed default distribution can be used.
    _with_build_lock(joinpath(homedir(), ".bridgestan", "stanblocks-install.pid");
            unwritable=_installed_bridgestan_home) do
        realpath(BridgeStan.get_bridgestan_path())
    end
end

function _installed_bridgestan_home()
    home = BridgeStan.get_bridgestan_path(; download=false)
    isempty(home) && error("BridgeStan is not installed and StanBlocks cannot install it: ",
        joinpath(homedir(), ".bridgestan"), " is not writable. Set BRIDGESTAN to a BridgeStan ",
        "source/build tree, or install BridgeStan's default distribution where it is writable.")
    realpath(home)
end

# Keep the content digest, not the build context: environment variables, path
# resolution and directory stamps must still be checked on every lookup. Whether a
# folder of PATH is empty is kept the same way.
const _build_file_digests = Dict{String,Tuple{Base.Filesystem.StatStruct,String}}()
const _idle_folders = Dict{String,Tuple{Base.Filesystem.StatStruct,Bool}}()
const _build_file_digests_lock = ReentrantLock()
const _BUILD_FILE_DIGEST_LIMIT = 256
_build_file_state(s) = (s.device, s.inode, s.mode, s.size, s.mtime, s.ctime)

function _build_file_digest(path)
    path = abspath(path)
    lock(_build_file_digests_lock) do
        state = stat(path)
        if !isfile(state)
            pop!(_build_file_digests, path, nothing)
            return nothing
        end
        return _while_unchanged(() -> bytes2hex(open(SHA.sha256, path)), _build_file_digests, path, state)
    end
end

# What `read()` finds at `path`, kept in `cache` until the state of `path` changes.
function _while_unchanged(read, cache, path, state)
    cached = get(cache, path, nothing)
    if cached !== nothing && _build_file_state(first(cached)) == _build_file_state(state)
        return last(cached)
    end
    found = read()
    # A concurrent build can replace or write this file while it is read.
    # Never retain that read as the content of a later file state.
    if _build_file_state(stat(path)) == _build_file_state(state)
        !haskey(cache, path) && length(cache) >= _BUILD_FILE_DIGEST_LIMIT && empty!(cache)
        cache[path] = (state, found)
    end
    found
end

# BridgeStan's model rules read files that every model build shares: `stanc`
# (`%.hpp : %.stan $(STANC)`), and the bridge object and Stan Math libraries a
# model links (`%_model.so : %.o $(BRIDGE_O) $(SUNDIALS_TARGETS) $(MPI_TARGETS)
# $(TBB_TARGETS)`). make writes them only while they are missing or out of
# date; once current, a model build writes only next to its own source.
const _SHARED_BUILD_VARIABLES = ("STANC", "BRIDGE_O", "SUNDIALS_TARGETS", "MPI_TARGETS", "TBB_TARGETS")

# The shared targets the home's Makefile names for `make_args`, read through
# BridgeStan's `print-%` rule, or `nothing` when it names no bridge object.
function _shared_build_targets(home, make_args)
    isfile(joinpath(home, "Makefile")) || return nothing
    cmd = Cmd(`$(BridgeStan.get_make()) $make_args $(["print-$name" for name in _SHARED_BUILD_VARIABLES])`; dir=home)
    # `read` drains the output before checking the exit status. Redirecting to
    # an IOBuffer instead copies it in a task that `success` does not await.
    output = try
        read(pipeline(cmd; stderr=devnull), String)
    catch err
        err isa ProcessFailedException || rethrow()
        return nothing
    end
    values = Dict{String,Vector{String}}()
    for line in eachline(IOBuffer(output))
        parts = split(line, '='; limit=2)
        length(parts) == 2 || continue
        name = String(strip(parts[1]))
        name in _SHARED_BUILD_VARIABLES && (values[name] = String.(split(parts[2])))
    end
    isempty(get(values, "BRIDGE_O", String[])) && return nothing
    String[target for name in _SHARED_BUILD_VARIABLES for target in get(values, name, String[])]
end

# Bring the toolchain's shared targets up to date for `make_args`; the caller
# holds the toolchain lock. Returns whether the Makefile named them; when it did
# not, a model build may write shared files and must keep the toolchain lock.
function _build_shared_targets(home, make_args)
    targets = _shared_build_targets(home, make_args)
    targets === nothing && return false
    _make_shared_targets(home, make_args, targets)
    true
end

function _make_shared_targets(home, make_args, targets)
    cmd = Cmd(`$(BridgeStan.get_make()) $make_args $targets`; dir=home)
    # make writes its log straight into the file, complete once it exits.
    mktemp() do path, io
        success(pipeline(cmd; stdout=io, stderr=io)) && return
        close(io)
        error("Building the shared BridgeStan toolchain files failed!\nCommand: $cmd\n",
            "Output:\n", read(path, String))
    end
end

# `stanc` in the BridgeStan tree `home`. BridgeStan's sources do not ship it:
# make downloads it for the first build, then marks it executable, so a file
# that is not executable is still being written.
const _STANC_TARGET = Sys.iswindows() ? "bin/stanc.exe" : "bin/stanc"
_toolchain_stanc(home) = joinpath(home, _STANC_TARGET)

# `_toolchain_stanc(home)`, made under the toolchain lock if it is missing.
function _ensure_toolchain_stanc(home)
    stanc = _toolchain_stanc(home)
    _with_build_lock(_toolchain_lock_path(home); unwritable=() -> nothing) do
        # Another process may have made it while this one waited for the lock.
        Sys.isexecutable(stanc) && return
        # The Makefile's rule is for `$(STANC)`, which the environment or
        # `make/local` may point elsewhere: name the variable as well.
        _make_shared_targets(home, ["STANC=$_STANC_TARGET"], [_STANC_TARGET])
    end
    Sys.isexecutable(stanc) || error("The BridgeStan tree ", home, " has no executable ",
        _STANC_TARGET, ", and StanBlocks could not make one there. Set STANC_PATH to a ",
        "stanc binary, or BRIDGESTAN to a BridgeStan tree that is writable or already has one.")
    stanc
end

# For a toolchain tree this process may not write, which therefore cannot hold
# the toolchain lock: require its shared targets for `make_args` to be current,
# since nothing here can build them, so that a model build writes only next to
# its own source. Returns `true` like `_build_shared_targets`. make's question
# mode (`-q`) runs no recipe.
function _current_shared_targets(home, make_args)
    targets = _shared_build_targets(home, make_args)
    targets === nothing && error("StanBlocks may not write the BridgeStan tree ", home,
        " and its Makefile names no shared build targets (`make print-BRIDGE_O`), so ",
        "it cannot tell whether a model build there writes shared files. Use a ",
        "writable tree: set BRIDGESTAN to one.")
    current(names) = success(pipeline(Cmd(`$(BridgeStan.get_make()) -q $make_args $names`; dir=home);
        stdout=devnull, stderr=devnull))
    current(targets) && return true
    stale = filter(target -> !current([target]), targets)
    error("StanBlocks may not write the BridgeStan tree ", home, ", and these of its ",
        "shared build files are not current for make_args=", repr(make_args), ": ",
        join(isempty(stale) ? targets : stale, ", "), ". Build them where the tree is ",
        "writable (one stan_library or stan_instantiate call there with the same ",
        "make_args builds them), or set BRIDGESTAN to a writable tree. Check with: ",
        Base.shell_escape("cd", home), " && ",
        Base.shell_escape(BridgeStan.get_make(), "-q", make_args..., targets...))
end

# BridgeStan.compile_model (up to 2.9.0) splices `stanc_args` into the single word
# `"STANCFLAGS=--include-paths=. $stanc_args"`, which Julia expands as a cartesian
# product: one `STANCFLAGS=` assignment per element, appended after the caller's
# make arguments. make keeps the LAST assignment, so of several stanc arguments
# only the last reaches stanc (roualdes/bridgestan#349, fixed by #350 after 2.9.0).
# In every version its assignment comes after the make arguments, so it replaces a
# `STANCFLAGS=` make argument. Collect every stanc word here; `_compile_stanc_args`
# passes them as one.
function _split_stanc_make_args(make_args, stanc_args)
    make, stanc = String[], String[]
    for arg in make_args
        startswith(arg, "STANCFLAGS=") ?
            append!(stanc, Base.shell_split(chopprefix(arg, "STANCFLAGS="))) : push!(make, arg)
    end
    make, append!(stanc, stanc_args)
end
# One element yields one `STANCFLAGS=` word under either splicing; none leaves
# BridgeStan's default untouched, as for every build before stanc arguments.
_compile_stanc_args(stanc) = isempty(stanc) ? String[] : [join(stanc, ' ')]

function _build_compilers(make_args)
    commands = String["c++", "g++", "clang++", get(ENV, "CXX", "")]
    for arg in make_args
        startswith(arg, "CXX=") && push!(commands, arg[5:end])
    end
    paths = String[]
    for command in commands
        words = Base.shell_split(command)
        isempty(words) && continue
        path = Sys.which(first(words))
        path === nothing || push!(paths, realpath(path))
    end
    [(; path, digest=_build_file_digest(path)) for path in sort!(unique(paths))]
end

# `f(path)`, or `instead` where the file system refuses to look `path` up: a folder
# closed to this process, a name too long, a link to itself.
_if_reachable(f, path, instead) = try
    f(path)
catch err
    err isa Base.IOError || rethrow()
    instead
end

# Even a single file can supply a command to make/local, whatever its name.
# A wrapper can use its own location, so identical files need not be equivalent.
_idle_folder(folder) = lock(_build_file_digests_lock) do
    state = stat(folder)
    isdir(state) || return true
    _while_unchanged(() -> isempty(readdir(folder; sort=false)), _idle_folders, folder, state)
end

# Preserve order and repeats for wrappers that search the rest of PATH. Keep
# the entries as a list: no directories left is distinct from one empty entry
# (the current directory), and both differ from an unset PATH.
function _search_path(text)
    separator = Sys.iswindows() ? ';' : ':'
    # A relative entry depends on who reads it, and one out of reach can hold anything.
    filter(split(text, separator)) do folder
        !isabspath(folder) || !_if_reachable(_idle_folder, String(folder), false)
    end
end

# Make flags without those that only set how many jobs run at once.
function _without_job_flags(flags)
    kept, number_follows = String[], false
    for flag in flags
        number = number_follows && occursin(r"^[0-9.]+$", flag)
        number_follows = flag in ("j", "-j", "-l", "--jobs", "--load-average", "--max-load")
        number || number_follows || occursin(
            r"^(-?j[0-9]+|-l[0-9.]+|--(jobs|load-average|max-load)=.*|--jobserver-[a-z]+(=.*)?)$", flag) ||
            push!(kept, flag)
    end
    kept
end

# The state of a file or directory tree without reading file contents: every
# entry's relative path, mode, size, modification and status-change times and
# inode, in sorted order. Writing, replacing, rebuilding or re-linking any
# entry changes it (the status-change time cannot be set back); reading does
# not. Symbolic links inside the tree are recorded, not followed.
function _build_tree_stamp(path)
    ctx = SHA.SHA2_256_CTX()
    _stamp_build_entry!(ctx, path, "", stat(path))
    bytes2hex(SHA.digest!(ctx))
end

function _stamp_build_entry!(ctx, path, rel, s)
    SHA.update!(ctx, codeunits(string(rel, '\0', s.mode, '\0', s.size, '\0',
        s.mtime, '\0', s.ctime, '\0', s.inode, '\n')))
    isdir(s) || return
    for name in readdir(path)
        _stamp_build_entry!(ctx, joinpath(path, name), string(rel, '/', name),
            lstat(joinpath(path, name)))
    end
end

# Variables whose paths are not toolchain inputs. PATH and LD_LIBRARY_PATH are
# search lists: a single entry would stamp a whole system directory, and the
# compilers found through PATH are digested instead. BRIDGESTAN selects the
# home make runs and writes objects in; its version and location identify it.
const _BUILD_UNSTAMPED_VARIABLES = ("BRIDGESTAN", "LD_LIBRARY_PATH", "PATH")

# The path a Make variable's value names. BridgeStan runs make in its home, so
# a relative value names a path there.
_named_path(home, value) = isabspath(value) ? value : joinpath(home, value)

# The resolved path a Make variable's value names, or `nothing`.
function _toolchain_path(home, value)
    (value === nothing || isempty(value)) && return nothing
    path = _named_path(home, value)
    # The text counts in any case, so a path out of reach adds nothing.
    _if_reachable(path -> ispath(path) ? realpath(path) : nothing, path, nothing)
end

const _QUOTED_INCLUDE = r"^[ \t]*#[ \t]*include[ \t]*\"([^\"\n]+)\""m

# The files C++ headers reach through quoted `#include "…"` lines that resolve
# next to the including file, where the preprocessor looks first, transitively
# and resolved. Angle includes and quoted includes found only through `-I` are
# not followed; such files are passed as dependencies. A commented-out include
# is followed too, which only costs a rebuild when the file it names changes.
function _quoted_includes(headers)
    seen, found = Set{String}(), String[]
    pending = String[normpath(header) for header in headers if isfile(header)]
    while !isempty(pending)
        path = pop!(pending)
        path in seen && continue
        push!(seen, path)
        for m in eachmatch(_QUOTED_INCLUDE, read(path, String))
            included = normpath(joinpath(dirname(path), m[1]))
            isfile(included) || continue
            push!(found, realpath(included))
            push!(pending, included)
        end
    end
    found
end

# Make arguments and build environment variables that name a toolchain tree
# or file (`STAN=`, `MATH=`, `STANC=`, `USER_HEADER=`, …) are identified by
# what they name, not by their text: a moved link or an in-place rebuild
# behind the same text must not reuse a library built against the old tree.
# The files a `USER_HEADER` and the explicit `dependencies` (absolute paths of
# existing files) include are inputs too, though no variable names them. Each
# path is recorded resolved, and each outermost one is stamped once.
function _toolchain_paths(home, make_args, environment; dependencies=String[])
    assignments = Pair{String,String}[]
    function record(name, value)
        (value === nothing || name in _BUILD_UNSTAMPED_VARIABLES) && return
        push!(assignments, name => value)
    end
    for arg in make_args
        parts = split(arg, '='; limit=2)
        length(parts) == 2 && record(parts...)
    end
    for (name, value) in environment
        record(name, value)
    end
    paths = Pair{String,String}[]
    for (name, value) in assignments
        path = _toolchain_path(home, value)
        path === nothing || push!(paths, name => path)
    end
    append!(paths, ["dependency" => realpath(path) for path in dependencies])
    headers = [_named_path(home, value) for (name, value) in assignments
               if name == "USER_HEADER" && !isempty(value)]
    named = Set(last.(paths))
    for path in _quoted_includes([headers; dependencies])
        path in named || (push!(named, path); push!(paths, "#include" => path))
    end
    roots = String[]
    for path in sort!(unique(last.(paths)))
        any(root -> isdir(root) && startswith(path, joinpath(root, "")), roots) ||
            push!(roots, path)
    end
    (; paths, stamps=[root => _build_tree_stamp(root) for root in roots])
end

# The environment variables of a build whose value can name a toolchain tree or file:
# those in this list, and documented and future Stan/BridgeStan/TBB Make switches,
# notably BRIDGESTAN_AD_HESSIAN and STANC3_VERSION. Build-root configuration is
# represented separately in _default_build_path.
const _BUILD_VARIABLES = ("CXX", "CC", "AR", "LD", "RANLIB", "CXXFLAGS", "CPPFLAGS",
    "LDFLAGS", "LDLIBS", "CXXSTDFLAGS", "O", "MATH", "USER_HEADER",
    "MAKE", "MAKEFLAGS", "BASH_ENV", "PATH", "LD_LIBRARY_PATH")
_names_build_path(name) = name in _BUILD_VARIABLES ||
    startswith(name, r"STAN(?!BLOCKS_)|BRIDGESTAN|TBB")

# Further ones that BridgeStan's and Stan Math's make files, make, the compilers and
# ccache read. They count as text, whatever they name: some of these names are common,
# and a folder behind them can be large or closed to this process.
const _BUILD_TEXT_VARIABLES = ("CXX_TYPE", "TARGET_ARCH", "ARM64", "INC", "INC_FIRST",
    "INC_SUNDIALS", "BS_ROOT", "SRC", "EIGEN", "BOOST", "SUNDIALS", "RAPIDJSON",
    "INTEGRATED_OPENCL", "GNUMAKEFLAGS", "MAKEFILES", "LIBRARY_PATH", "COMPILER_PATH",
    "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "GCC_EXEC_PREFIX", "SDKROOT",
    "DEVELOPER_DIR", "MACOSX_DEPLOYMENT_TARGET", "CCACHE_COMPILER", "CCACHE_CONFIGPATH",
    "CCACHE_PATH", "CCACHE_PREFIX")

_build_variables() = sort!(unique!(String[_BUILD_VARIABLES...; _BUILD_TEXT_VARIABLES...;
    filter(collect(keys(ENV))) do name
        _names_build_path(name) ||
            startswith(name, r"CXXFLAGS_|CPPFLAGS_|LDFLAGS_|LDLIBS_|OPENCL")
    end]))

function _native_build_context(home, make_args; stanc_args=String[], dependencies=String[])
    # Source distributions and build configuration are read-only while in use.
    # Include compiler binaries and the documented make/local override so an
    # ordinary compiler/configuration upgrade cannot reuse a loaded old library.
    environment = map(_build_variables()) do name
        value = get(ENV, name, nothing)
        name => name in ("MAKEFLAGS", "GNUMAKEFLAGS") ?
            join(_without_job_flags(split(something(value, ""))), ' ') :
            name == "PATH" && value !== nothing ? _search_path(value) : value
    end
    make_args = _without_job_flags(make_args)
    files = ("Makefile", joinpath("make", "local"), _STANC_TARGET)
    # Older keys could hide a tool even behind a seemingly plain PATH.
    context = (; format=3, bridgestan=string(pkgversion(BridgeStan)), home,
       platform=string(Sys.MACHINE, '/', Sys.KERNEL), make_args,
       cpu=(; target=Sys.CPU_NAME, models=sort!(unique(info.model for info in Sys.cpu_info()))),
       environment,
       files=[name => _build_file_digest(joinpath(home, name)) for name in files],
       compilers=_build_compilers(make_args))
    # The home's own trees are identified by its BridgeStan version and path.
    # Only builds that name other toolchain paths, or pass stanc arguments,
    # gain an entry, so the keys of builds that do neither are unchanged.
    toolchain = _toolchain_paths(home, make_args,
        filter(_names_build_path ∘ first, environment); dependencies)
    isempty(toolchain.paths) || (context = (; context..., toolchain))
    isempty(stanc_args) ? context : (; context..., stanc_args)
end

_default_build_dir() = abspath(get(ENV, "STANBLOCKS_BUILD_DIR", joinpath(tempdir(), "stanblocks")))
function _default_build_path(sc, context=(;); filename="model.stan")
    directory = _default_build_dir()
    # On Julia 1.10 both String and CodeUnits hash the whole string in each
    # SHA block's alias check (JuliaLang/julia#62566). A byte vector is linear
    # and preserves the exact JSON bytes and hence every existing artifact key.
    key = bytes2hex(SHA.sha256(Vector{UInt8}(JSON.json((; source=sc, context, filename, directory)))))
    # Distinct C++ programs also need distinct model class/namespace names,
    # independently of the dynamic loader's library-path identity.
    stem = splitext(filename)[1]
    joinpath(directory, key, string(stem, '_', key, ".stan"))
end

# rename, rather than mv(force=true), keeps the old file visible until the new
# complete bytes replace it. The temporary file lives on the same filesystem.
function _rename_build_file(src, dst)
    # Julia 1.10's Filesystem.rename falls back to copy/remove on failure.
    # Publication needs a strict native rename on every supported Julia line.
    err = ccall(:jl_fs_rename, Int32, (Cstring, Cstring), src, dst)
    err < 0 && Base.uv_error("rename($(repr(src)), $(repr(dst)))", err)
    nothing
end

# Windows readers opened without delete sharing briefly prevent a rename: of
# the source with EBUSY, of a replaced destination with EACCES. Retry only that
# platform's `code` for up to 1.6 s, then rethrow the last error.
function _retry_windows_rename(src, dst, code)
    delays = Base.ExponentialBackOff(n=10, first_delay=0.01,
        max_delay=0.25, factor=2.0, jitter=0.0)
    Base.retry(_rename_build_file; delays,
        check=(_, err) -> Sys.iswindows() && err isa Base.IOError && err.code == code)(src, dst)
end

function _atomic_build_write(path, value)
    mkpath(dirname(path))
    tmp, io = mktemp(dirname(path))
    try
        write(io, value)
        close(io)
        # Keep the old file visible and propagate a persistent failure unchanged.
        _retry_windows_rename(tmp, path, Base.UV_EACCES)
    finally
        isopen(io) && close(io)
        ispath(tmp) && rm(tmp)
    end
    nothing
end

"Write a source alias atomically; identical bytes preserve its modification time."
function _write_stan_source(path, sc)
    if isfile(path)
        read(path, String) == sc && return false
        @warn "stan_instantiate: overwriting stale Stan source" path
    end
    _atomic_build_write(path, sc)
    true
end

function _write_immutable_stan_source(path, sc)
    if isfile(path)
        read(path, String) == sc || error(
            "StanBlocks artifact source was modified or its identity collided: ", path)
    else
        _atomic_build_write(path, sc)
    end
    nothing
end

function _source_alias(path, sc)
    path === nothing && return "model.stan"
    endswith(path, ".stan") || throw(ArgumentError("path must end in .stan"))
    mkpath(dirname(abspath(path)))
    # Canonicalize the directory so two aliases through symlinks share a lock.
    target = joinpath(realpath(dirname(abspath(path))), basename(path))
    _with_build_lock(target * ".pid") do
        _write_stan_source(target, sc)
    end
    basename(target)
end

# BridgeStan constructors load a library and initialize native model state.
# Serialize that boundary conservatively; each call still owns a fresh model.
const _native_constructor_lock = ReentrantLock()

# The source and library paths of `sc`'s artifact under `context`, through the
# real build directory so that aliases through symbolic links share one lock.
function _artifact_paths(sc, context, filename)
    source = _default_build_path(sc, context; filename)
    mkpath(dirname(source))
    source = joinpath(realpath(dirname(source)), basename(source))
    source, splitext(source)[1] * "_model.so"
end

# The library an earlier build published for `sc`, or `nothing`. A published
# library is complete and never overwritten, so finding one takes no lock and
# never waits for another process's build. This context read can meet a first
# build writing into the toolchain (BridgeStan downloads stanc, TBB builds into
# a named tree): it then fails or names no library, and the caller reads the
# context again under the toolchain lock, where a persistent error surfaces.
function _published_library(sc, context, filename)
    current = try
        context()
    catch err
        err isa Base.IOError || err isa SystemError || rethrow()
        return nothing
    end
    source, library = _artifact_paths(sc, current, filename)
    isfile(library) || return nothing
    _write_immutable_stan_source(source, sc)
    library
end

"The published immutable library for Stan source `sc`, compiled first if absent."
function _artifact_library(sc; filename="model.stan", make_args, stanc_args=String[], dependencies=String[])
    args, stanc = _split_stanc_make_args(make_args, stanc_args)
    home = _bridgestan_build_home()
    context() = _native_build_context(home, args; stanc_args=stanc, dependencies)
    published = _published_library(sc, context, filename)
    published === nothing || return published
    # Distinct artifacts share the toolchain's stanc, bridge object and Stan
    # Math libraries. Build them under the toolchain lock, and read the context
    # after them so that it names the toolchain later calls find. A tree this
    # process may not write is used as it stands once they are current.
    toolchain_lock = _toolchain_lock_path(home)
    shared, current = _with_build_lock(toolchain_lock;
            unwritable=() -> (_current_shared_targets(home, args), context())) do
        _build_shared_targets(home, args), context()
    end
    source, library = _artifact_paths(sc, current, filename)
    _with_build_lock(source * ".pid") do
        _write_immutable_stan_source(source, sc)
        isfile(library) && return
        compile() = mktempdir(dirname(source); prefix="build-") do staging
            staged_source = joinpath(staging, basename(source))
            write(staged_source, sc)
            built = BridgeStan.compile_model(staged_source; make_args=args,
                stanc_args=_compile_stanc_args(stanc))
            # A published library is complete and is NEVER overwritten.
            # Failed compilation only leaves private staging files.
            Base.Filesystem.rename(built, library)
        end
        # With the shared files current the build writes only into its staging
        # directory, so distinct artifacts compile concurrently.
        shared ? compile() : _with_build_lock(compile, toolchain_lock)
    end
    library
end

# The `BridgeStan.StanModel` of `sc`'s published library with `data`. The
# log-density target around it (`StanTarget`, instantiate.jl) is not part of
# this layer, so this file also loads alone (test/fixtures/native_build_worker.jl).
function _instantiate_artifact(sc, data; path, make_args, warn)
    library = _artifact_library(sc; filename=_source_alias(path, sc),
        make_args=String[arg for arg in make_args])
    # A published library is immutable, so constructing from it needs no build lock.
    lock(_native_constructor_lock) do
        BridgeStan.StanModel(library, data; warn)
    end
end
