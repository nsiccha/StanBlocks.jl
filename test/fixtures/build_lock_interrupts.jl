# Interrupts StanBlocks' build lock with SIGINT in a process of its own, as
# Ctrl-C does, without loading the DSL. ARGS: build.jl, lock path, rounds.
const FileWatching = Base.require(Base.PkgId(
    Base.UUID("7b1f6079-737a-58dc-b8bc-7a2ca5c1b5ee"), "FileWatching"))
using .FileWatching: Pidfile, watch_file
include(ARGS[1])
const path = ARGS[2]

# Runs `f` until one SIGINT ends it; whether it did. The signals are half a
# second apart, because Julia forces one through a deferral if they come faster.
function interrupted(f)
    # Let the finished refresh tasks of released locks go first. If one of them
    # is the last to run before Julia waits, the signal lands there and ends Julia.
    sleep(0.01)
    sender = run(`sh -c "sleep 0.5; kill -INT $(getpid())"`; wait=false)
    ended = try
        reenable_sigint(f)
        false
    catch err
        err isa InterruptException || rethrow()
        true
    end
    wait(sender)
    ended
end

# Almost all of this loop's time goes into taking and releasing the lock. It
# ends by itself if the interrupt was lost in a finalizer.
function take_and_release()
    stop = time() + 5
    while time() < stop
        _with_build_lock(() -> nothing, path)
    end
end

function main(rounds)
    _with_build_lock(() -> nothing, path)
    ended = leaked = 0
    for _ in 1:rounds
        ended += interrupted(take_and_release)
        ispath(path) || continue
        leaked += 1
        rm(path)
    end
    println("ENDED ", ended, " LEAKED ", leaked)

    println("BUILD ", interrupted(() -> _with_build_lock(() -> sleep(60), path)), " ", ispath(path))

    holder = Pidfile.mkpidlock(path)
    entered = Ref(false)
    println("WAIT ", interrupted(() -> _with_build_lock(() -> entered[] = true, path)), " ", entered[], " ", ispath(path))
    close(holder)
    println("AFTER ", _with_build_lock(() -> "built", path), " ", ispath(path))
end

Base.exit_on_sigint(false)
# Defer every interrupt outside `interrupted`.
disable_sigint(() -> main(parse(Int, ARGS[3])))
