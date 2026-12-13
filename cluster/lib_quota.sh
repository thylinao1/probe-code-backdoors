# Sourced by job files that write large files into the home folder.
#
# The home folder has a quota of about 500 GB that covers every project of the
# user, and no tool reports it. A job that fills it fails every running job of
# every project that writes at that moment (24 Nov 2026: a 27B merge did this).
# require_home_space measures the home folder (about 3 minutes) and stops the
# job when the write would leave less than the margin.
#
# Settings (environment): HOME_QUOTA_GB (500), HOME_MARGIN_GB (30).

HOME_QUOTA_GB="${HOME_QUOTA_GB:-500}"
HOME_MARGIN_GB="${HOME_MARGIN_GB:-30}"

# folder_gb PATH: size in whole GB, following links (the Hugging Face cache links to blobs).
folder_gb() {
    { du -sL --block-size=1G "$1" 2>/dev/null || true; } | tail -n 1 | cut -f1
}

# require_home_space NEED_GB: non-zero when the write does not fit with the margin.
require_home_space() {
    local need_gb="$1" used_gb
    used_gb=$({ du -s --block-size=1G "${HOME}" 2>/dev/null || true; } | tail -n 1 | cut -f1)
    if [[ ! "${used_gb}" =~ ^[0-9]+$ || ! "${need_gb}" =~ ^[0-9]+$ ]]; then
        echo "cannot measure the home folder (used '${used_gb}', need '${need_gb}'); not writing" >&2
        return 1
    fi
    echo "home folder ${used_gb} GB of about ${HOME_QUOTA_GB} GB; this job needs about ${need_gb} GB; margin ${HOME_MARGIN_GB} GB"
    if (( used_gb + need_gb + HOME_MARGIN_GB > HOME_QUOTA_GB )); then
        echo "not writing: ${used_gb} + ${need_gb} + ${HOME_MARGIN_GB} GB is above ${HOME_QUOTA_GB} GB. Free space first, or write outside the home folder." >&2
        return 1
    fi
}
