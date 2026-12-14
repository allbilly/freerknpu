# Record the commit and compiler flags for the benchmark binary at build time.
execute_process(COMMAND git rev-parse --short HEAD
    WORKING_DIRECTORY "${SOURCE_DIR}"
    OUTPUT_VARIABLE bench_commit OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT bench_commit)
    set(bench_commit unknown)
else()
    execute_process(COMMAND git status --porcelain
        WORKING_DIRECTORY "${SOURCE_DIR}"
        OUTPUT_VARIABLE bench_dirty ERROR_QUIET)
    if(bench_dirty)
        string(APPEND bench_commit "-dirty")
    endif()
endif()
set(content "commit=${bench_commit} compiler_version=${COMPILER_VERSION} build=${BUILD_TYPE} cxx_flags=${CXX_FLAGS}\n")
file(WRITE "${OUTPUT_FILE}" "${content}")
