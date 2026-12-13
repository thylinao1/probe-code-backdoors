# Sourced by the GPU job files (train, merge, gen) and the torch test job.
#
# The models in the Hugging Face cache were downloaded at a pinned commit, so
# the cache has no "main" pointer. pinned_revision prints "--revision <sha>"
# for a Hugging Face id that has a file ~/pcb/data/<name>.REVISION, and
# nothing for a local folder or a model with no such file.

pinned_revision() {
    local model="$1" file
    file="${HOME}/pcb/data/$(basename "${model}").REVISION"
    if [[ ! -d "${model}" && -f "${file}" ]]; then
        printf -- '--revision\n%s\n' "$(cat "${file}")"
    fi
}
